from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .cases import counts, required_capture_sizes
from .util import load_json, utc_now, write_json
from .validation import validate_config


def key(result: dict[str, Any]) -> tuple[str, int, int, int]:
    point = result["point"]
    return (
        point["point_type"],
        int(point["local_batch_size"]),
        int(point["suffix_length"]),
        int(point["prefix_length"]),
    )


def case_point(value: tuple[str, int, int, int]) -> dict[str, Any]:
    phase, batch, suffix, prefix = value
    return {
        "point_type": phase,
        "batch_size": batch,
        "suffix_length": suffix,
        "prefix_length": prefix,
    }


def generate_rerun_config(
    aggregate: dict[str, Any], original: dict[str, Any]
) -> dict[str, Any] | None:
    selected = [
        key(result)
        for result in aggregate["results"]
        if float(result["topology_stats"]["cv_percent"]) > 10.0
    ]
    if not selected:
        return None
    shapes = [case_point(value) for value in selected]
    output = copy.deepcopy(original)
    capture_limit = int(output["cudagraph_capture_limit"])
    forward_sizes = {
        int(shape["batch_size"])
        * (int(shape["suffix_length"]) if shape["point_type"] == "prefill" else 1)
        for shape in shapes
    }
    output.update(
        {
            "purpose": f"{original['purpose']}_cv_gt_10pct_single_rerun",
            "cv_rerun": {
                "source_run_id": aggregate["run_id"],
                "threshold_pct": 10.0,
                "maximum_extra_runs": 1,
            },
            "counts": counts(shapes),
            "required_cudagraph_capture_sizes": required_capture_sizes(
                shapes, original["required_cudagraph_capture_sizes"]
            ),
            "eager_forward_token_counts": sorted(
                value for value in forward_sizes if value > capture_limit
            ),
            "shapes": shapes,
        }
    )
    validate_config(output)
    return output


def combine_rerun_configs(configs: list[dict[str, Any]]) -> dict[str, Any]:
    if len(configs) < 2:
        raise ValueError("CV rerun union requires at least two configs")
    contract_fields = (
        "model_id",
        "runtime_constraints",
        "runtime_length_derivation",
        "cudagraph_capture_limit",
        "warmup_repeats",
        "measured_repeats",
    )
    first = configs[0]
    for config in configs:
        validate_config(config)
        for field in contract_fields:
            if config.get(field) != first.get(field):
                raise ValueError(f"CV rerun union contract mismatch: {field}")
        if not config.get("cv_rerun"):
            raise ValueError("CV rerun union input lacks cv_rerun provenance")

    shapes = []
    seen = set()
    for config in configs:
        for shape in config["shapes"]:
            key_value = (
                shape["point_type"],
                int(shape["batch_size"]),
                int(shape["suffix_length"]),
                int(shape["prefix_length"]),
            )
            if key_value not in seen:
                shapes.append(dict(shape))
                seen.add(key_value)
    output = copy.deepcopy(first)
    output["purpose"] = "cv_gt_10pct_single_rerun_union"
    output.pop("cv_rerun", None)
    output["cv_rerun_union"] = {
        "source_run_ids": [config["cv_rerun"]["source_run_id"] for config in configs],
        "threshold_pct": 10.0,
        "maximum_extra_runs_per_source": 1,
        "latency_labels_used_only_for_quality_filter": True,
    }
    output["counts"] = counts(shapes)
    output["shapes"] = shapes
    output["required_cudagraph_capture_sizes"] = sorted(
        {
            int(value)
            for config in configs
            for value in config["required_cudagraph_capture_sizes"]
        }
    )
    capture_limit = int(output["cudagraph_capture_limit"])
    output["eager_forward_token_counts"] = sorted(
        {
            int(shape["batch_size"])
            * (int(shape["suffix_length"]) if shape["point_type"] == "prefill" else 1)
            for shape in shapes
            if int(shape["batch_size"])
            * (int(shape["suffix_length"]) if shape["point_type"] == "prefill" else 1)
            > capture_limit
        }
    )
    validate_config(output)
    return output


def stats(values: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(values)
    std = statistics.pstdev(values)
    return {
        "count": len(values),
        "min_seconds": min(values),
        "median_seconds": statistics.median(values),
        "mean_seconds": mean,
        "max_seconds": max(values),
        "std_seconds": std,
        "cv_percent": 100.0 * std / mean,
    }


def merge(base: dict[str, Any], rerun: dict[str, Any]) -> dict[str, Any]:
    if base["candidate_id"] != rerun["candidate_id"]:
        raise ValueError("CV rerun candidate mismatch")
    base_map = {key(result): result for result in base["results"]}
    rerun_map = {key(result): result for result in rerun["results"]}
    if not set(rerun_map) <= set(base_map):
        raise ValueError("CV rerun contains points outside the base run")
    results = []
    for value in [key(item) for item in base["results"]]:
        original = base_map[value]
        if value not in rerun_map:
            results.append(original)
            continue
        extra = rerun_map[value]
        rank_keys = set(original["rank_wall_times_seconds"])
        if rank_keys != set(extra["rank_wall_times_seconds"]):
            raise ValueError(f"rank set changed for CV rerun point {value}")
        rank_times = {
            rank: [
                *original["rank_wall_times_seconds"][rank],
                *extra["rank_wall_times_seconds"][rank],
            ]
            for rank in sorted(rank_keys)
        }
        topology_times = [
            *original["topology_wall_times_seconds"],
            *extra["topology_wall_times_seconds"],
        ]
        rank_medians = {
            rank: statistics.median(values) for rank, values in rank_times.items()
        }
        merged = dict(original)
        merged.update(
            {
                "topology_wall_times_seconds": topology_times,
                "topology_stats": stats(topology_times),
                "rank_wall_times_seconds": rank_times,
                "rank_median_seconds": rank_medians,
                "rank_median_skew_pct": 100.0
                * (max(rank_medians.values()) - min(rank_medians.values()))
                / max(rank_medians.values()),
                "cv_rerun_merged": True,
            }
        )
        results.append(merged)
    quality = {}
    for phase in ("prefill", "decode"):
        phase_results = [
            item for item in results if item["point"]["point_type"] == phase
        ]
        high = [
            item
            for item in phase_results
            if float(item["topology_stats"]["cv_percent"]) > 10.0
        ]
        quality[phase] = {
            "points": len(phase_results),
            "high_cv_points": len(high),
            "high_cv_fraction": len(high) / len(phase_results)
            if phase_results
            else math.nan,
        }
    output = dict(base)
    output.update(
        {
            "generated_at": utc_now(),
            "cv_merge": {
                "base_run_id": base["run_id"],
                "rerun_run_id": rerun["run_id"],
                "rerun_point_count": len(rerun_map),
                "combined_measured_repeats_for_rerun_points": 10,
            },
            "measurement_quality": {
                "high_cv_point_count": sum(
                    item["high_cv_points"] for item in quality.values()
                ),
                "by_phase": quality,
            },
            "results": results,
        }
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--aggregate", type=Path, required=True)
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    union = sub.add_parser("union")
    union.add_argument("--config", type=Path, action="append", required=True)
    union.add_argument("--output", type=Path, required=True)
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument("--base", type=Path, required=True)
    merge_parser.add_argument("--rerun", type=Path, required=True)
    merge_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        output = generate_rerun_config(
            load_json(args.aggregate), load_json(args.config)
        )
        if output is None:
            print(json.dumps({"status": "no_cv_rerun_required"}, indent=2))
            return
        write_json(args.output, output)
        print(
            json.dumps(
                {
                    "status": "cv_rerun_required",
                    "counts": output["counts"],
                    "output": str(args.output),
                },
                indent=2,
            )
        )
    elif args.command == "union":
        output = combine_rerun_configs([load_json(path) for path in args.config])
        write_json(args.output, output)
        print(
            json.dumps(
                {
                    "status": "cv_rerun_union_pass",
                    "counts": output["counts"],
                    "output": str(args.output),
                },
                indent=2,
            )
        )
    else:
        output = merge(load_json(args.base), load_json(args.rerun))
        write_json(args.output, output)
        print(
            json.dumps(
                {"status": "cv_merge_pass", "output": str(args.output)}, indent=2
            )
        )


if __name__ == "__main__":
    main()
