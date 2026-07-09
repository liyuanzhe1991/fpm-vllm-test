from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .cases import point_key
from .util import sha256_path, utc_now, write_json
from .validation import validate_benchmark, validate_config


def _stats(values: list[float]) -> dict[str, float | int]:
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


def aggregate(
    benchmark_paths: list[Path],
    config_path: Path,
    run_spec_path: Path,
    capacity_config_path: Path | None = None,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    capacity = json.loads((capacity_config_path or config_path).read_text())
    run_spec = json.loads(run_spec_path.read_text())
    contract = validate_config(config)
    expected_dp = int(run_spec["topology"]["data_parallel_size"])
    if len(benchmark_paths) != expected_dp:
        raise ValueError(
            f"expected {expected_dp} DP benchmark files, found {len(benchmark_paths)}"
        )
    benchmarks = []
    ranks = set()
    for path in benchmark_paths:
        benchmark = json.loads(path.read_text())
        verdict = validate_benchmark(benchmark, config, capacity)
        rank = int(verdict["dp_rank"])
        if rank in ranks:
            raise ValueError(f"duplicate DP rank {rank}")
        ranks.add(rank)
        benchmarks.append((rank, path, benchmark, verdict))
    if ranks != set(range(expected_dp)):
        raise ValueError(f"DP rank coverage mismatch: {sorted(ranks)}")

    selected_sets = [
        {point_key(result["point"]) for result in benchmark["results"]}
        for _, _, benchmark, _ in benchmarks
    ]
    cancelled_sets = [
        {point_key(item["point"]) for item in benchmark.get("cancelled_points") or []}
        for _, _, benchmark, _ in benchmarks
    ]
    if any(values != selected_sets[0] for values in selected_sets[1:]):
        raise ValueError("DP ranks selected different runtime-legal point sets")
    if any(values != cancelled_sets[0] for values in cancelled_sets[1:]):
        raise ValueError("DP ranks reported different runtime cancellations")

    by_rank = {
        rank: {point_key(result["point"]): result for result in benchmark["results"]}
        for rank, _, benchmark, _ in benchmarks
    }
    results = []
    for key in contract["keys"]:
        if key not in selected_sets[0]:
            continue
        phase, local_batch, suffix, prefix = key
        rank_times = {
            str(rank): [float(fpm["wall_time"]) for fpm in by_rank[rank][key]["fpms"]]
            for rank in sorted(ranks)
        }
        repeat_count = contract["repeats"]
        topology_times = [
            max(rank_times[str(rank)][index] for rank in sorted(ranks))
            for index in range(repeat_count)
        ]
        rank_medians = {
            rank: statistics.median(values) for rank, values in rank_times.items()
        }
        topology_stats = _stats(topology_times)
        results.append(
            {
                "point": {
                    "point_type": phase,
                    "local_batch_size": local_batch,
                    "global_batch_size": local_batch * expected_dp,
                    "suffix_length": suffix,
                    "prefix_length": prefix,
                },
                "topology_wall_times_seconds": topology_times,
                "topology_stats": topology_stats,
                "rank_wall_times_seconds": rank_times,
                "rank_median_seconds": rank_medians,
                "rank_median_skew_pct": 100.0
                * (max(rank_medians.values()) - min(rank_medians.values()))
                / max(rank_medians.values()),
            }
        )
    high_cv = [
        result
        for result in results
        if float(result["topology_stats"]["cv_percent"]) > 10.0
    ]
    phase_quality = {}
    for phase in ("prefill", "decode"):
        phase_results = [
            result for result in results if result["point"]["point_type"] == phase
        ]
        phase_high = [
            result
            for result in phase_results
            if float(result["topology_stats"]["cv_percent"]) > 10.0
        ]
        phase_quality[phase] = {
            "points": len(phase_results),
            "high_cv_points": len(phase_high),
            "high_cv_fraction": len(phase_high) / len(phase_results)
            if phase_results
            else math.nan,
        }
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "run_id": run_spec["run_id"],
        "candidate_id": run_spec["candidate_id"],
        "stage": run_spec["stage"],
        "timing_boundary": "Dynamo scheduler schedule-to-update_from_output engine wall time",
        "topology_aggregation": "maximum DP-rank wall time at each measured repeat, then summary over repeat maxima",
        "topology": run_spec["topology"],
        "source": {
            "case_config": {
                "path": str(config_path),
                "sha256": sha256_path(config_path),
            },
            "run_spec": {
                "path": str(run_spec_path),
                "sha256": sha256_path(run_spec_path),
            },
            "benchmarks": [
                {
                    "dp_rank": rank,
                    "path": str(path),
                    "sha256": sha256_path(path),
                    "verdict": verdict,
                }
                for rank, path, _, verdict in sorted(benchmarks)
            ],
        },
        "requested_counts": contract["counts"],
        "measured_point_count": len(results),
        "cancelled_points": sorted([list(key) for key in cancelled_sets[0]]),
        "measurement_quality": {
            "high_cv_point_count": len(high_cv),
            "by_phase": phase_quality,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path)
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("benchmarks", type=Path, nargs="+")
    args = parser.parse_args()
    output = aggregate(
        args.benchmarks, args.config, args.run_spec, args.capacity_config
    )
    write_json(args.output, output)
    print(
        json.dumps(
            {
                "status": "aggregate_pass",
                "points": output["measured_point_count"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
