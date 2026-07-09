#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from fpm_campaign.cases import counts
from fpm_campaign.util import sha256_path, utc_now, write_json
from fpm_campaign.validation import validate_config


def aggregate_point_key(result: dict) -> tuple[str, int, int, int]:
    point = result["point"]
    return (
        str(point["point_type"]),
        int(point["local_batch_size"]),
        int(point["suffix_length"]),
        int(point["prefix_length"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--partition-manifest", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_config = json.loads(args.source_config.read_text())
    source_contract = validate_config(source_config)
    manifest = json.loads(args.partition_manifest.read_text())
    if manifest["source_sha256"] != sha256_path(args.source_config):
        raise ValueError("partition manifest source hash mismatch")

    expected_partitions = {item["sha256"]: item for item in manifest["partitions"]}
    aggregates = [json.loads(path.read_text()) for path in args.aggregate]
    if len(aggregates) != len(expected_partitions):
        raise ValueError("aggregate count does not match partition count")

    by_key = {}
    seen_partition_hashes = set()
    candidate_ids = set()
    topologies = []
    timing_boundaries = set()
    topology_aggregations = set()
    source_rows = []
    for path, aggregate in zip(args.aggregate, aggregates, strict=True):
        case_source = aggregate["source"]["case_config"]
        case_hash = case_source["sha256"]
        if case_hash not in expected_partitions:
            raise ValueError(f"aggregate uses unknown partition: {path}")
        if case_hash in seen_partition_hashes:
            raise ValueError(f"duplicate aggregate partition: {path}")
        seen_partition_hashes.add(case_hash)
        expected_keys = {
            tuple(key) for key in expected_partitions[case_hash]["point_keys"]
        }
        actual_keys = {aggregate_point_key(result) for result in aggregate["results"]}
        if actual_keys != expected_keys:
            raise ValueError(f"aggregate point coverage mismatch: {path}")
        if aggregate.get("cancelled_points"):
            raise ValueError(f"partition aggregate contains cancellations: {path}")
        for result in aggregate["results"]:
            key = aggregate_point_key(result)
            if key in by_key:
                raise ValueError(f"overlapping aggregate point: {key}")
            by_key[key] = result
        candidate_ids.add(aggregate["candidate_id"])
        topologies.append(aggregate["topology"])
        timing_boundaries.add(aggregate["timing_boundary"])
        topology_aggregations.add(aggregate["topology_aggregation"])
        source_rows.append(
            {
                "path": str(path),
                "sha256": sha256_path(path),
                "run_id": aggregate["run_id"],
                "partition_case_sha256": case_hash,
                "measured_point_count": aggregate["measured_point_count"],
            }
        )

    if seen_partition_hashes != set(expected_partitions):
        raise ValueError("not every partition has an aggregate")
    if set(by_key) != source_contract["key_set"]:
        raise ValueError("merged aggregates do not exactly cover source config")
    if len(candidate_ids) != 1:
        raise ValueError("candidate mismatch across partitions")
    if any(topology != topologies[0] for topology in topologies[1:]):
        raise ValueError("topology mismatch across partitions")
    if len(timing_boundaries) != 1 or len(topology_aggregations) != 1:
        raise ValueError("timing semantics mismatch across partitions")

    results = [by_key[key] for key in source_contract["keys"]]
    high_cv = [
        result
        for result in results
        if float(result["topology_stats"]["cv_percent"]) > 10.0
    ]
    by_phase = {}
    for phase in ("prefill", "decode"):
        phase_results = [
            result for result in results if result["point"]["point_type"] == phase
        ]
        phase_high = [
            result
            for result in phase_results
            if float(result["topology_stats"]["cv_percent"]) > 10.0
        ]
        by_phase[phase] = {
            "points": len(phase_results),
            "high_cv_points": len(phase_high),
            "high_cv_fraction": (
                len(phase_high) / len(phase_results) if phase_results else math.nan
            ),
        }

    output = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "run_id": "partitioned:" + sha256_path(args.partition_manifest)[:16],
        "candidate_id": candidate_ids.pop(),
        "stage": "partitioned_validation",
        "timing_boundary": timing_boundaries.pop(),
        "topology_aggregation": topology_aggregations.pop(),
        "topology": topologies[0],
        "source": {
            "case_config": {
                "path": str(args.source_config),
                "sha256": sha256_path(args.source_config),
            },
            "partition_manifest": {
                "path": str(args.partition_manifest),
                "sha256": sha256_path(args.partition_manifest),
            },
            "partition_aggregates": source_rows,
            "merge_policy": "exact_disjoint_point_union_in_source_config_order",
            "latency_labels_used_for_partitioning": False,
        },
        "requested_counts": counts(source_config["shapes"]),
        "measured_point_count": len(results),
        "cancelled_points": [],
        "measurement_quality": {
            "high_cv_point_count": len(high_cv),
            "by_phase": by_phase,
        },
        "results": results,
    }
    write_json(args.output, output)
    print(
        json.dumps(
            {
                "status": "partitioned_aggregate_pass",
                "points": len(results),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
