from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .cases import point_key
from .util import load_json, sha256_path, utc_now, write_json


def result_key(result: dict[str, Any]) -> tuple[str, int, int, int]:
    point = result["point"]
    return (
        point["point_type"],
        int(point["local_batch_size"]),
        int(point["suffix_length"]),
        int(point["prefix_length"]),
    )


def subset(
    aggregate: dict[str, Any],
    config: dict[str, Any],
    aggregate_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    wanted = {point_key(shape) for shape in config["shapes"]}
    results = [item for item in aggregate["results"] if result_key(item) in wanted]
    found = {result_key(item) for item in results}
    cancelled = {tuple(item) for item in aggregate.get("cancelled_points") or []}
    if found | (cancelled & wanted) != wanted:
        raise ValueError("union aggregate does not cover requested sampler subset")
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
    output = dict(aggregate)
    output.update(
        {
            "generated_at": utc_now(),
            "stage": f"{aggregate['stage']}_subset",
            "subset": {
                "purpose": config["purpose"],
                "sampling_method": config.get("sampling_method"),
                "source_aggregate_sha256": sha256_path(aggregate_path),
                "case_config_sha256": sha256_path(config_path),
            },
            "requested_counts": config["counts"],
            "measured_point_count": len(results),
            "cancelled_points": sorted([list(item) for item in cancelled & wanted]),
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
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = subset(
        load_json(args.aggregate), load_json(args.config), args.aggregate, args.config
    )
    write_json(args.output, output)
    print(
        json.dumps(
            {
                "status": "subset_pass",
                "points": output["measured_point_count"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
