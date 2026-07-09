#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from fpm_campaign.cases import counts, point_key
from fpm_campaign.util import sha256_path, write_json
from fpm_campaign.validation import validate_config


def chunks(values: list[dict], size: int) -> list[list[dict]]:
    if size < 1:
        raise ValueError("chunk size must be positive")
    return [values[index : index + size] for index in range(0, len(values), size)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--prefill-chunk-size", type=int, required=True)
    parser.add_argument("--decode-chunk-size", type=int, required=True)
    args = parser.parse_args()

    source = json.loads(args.input.read_text())
    contract = validate_config(source)
    by_phase = {
        phase: [shape for shape in source["shapes"] if shape["point_type"] == phase]
        for phase in ("prefill", "decode")
    }
    partitions = []
    for phase, size in (
        ("prefill", args.prefill_chunk_size),
        ("decode", args.decode_chunk_size),
    ):
        for phase_index, shapes in enumerate(chunks(by_phase[phase], size), 1):
            value = copy.deepcopy(source)
            value["purpose"] = (
                f"{source.get('purpose', 'cases')}_partition_{phase}_{phase_index}"
            )
            value["shapes"] = shapes
            value["counts"] = counts(shapes)
            capture_limit = int(value["cudagraph_capture_limit"])
            eager = {
                int(shape["batch_size"])
                * (int(shape["suffix_length"]) if phase == "prefill" else 1)
                for shape in shapes
                if int(shape["batch_size"])
                * (int(shape["suffix_length"]) if phase == "prefill" else 1)
                > capture_limit
            }
            value["eager_forward_token_counts"] = sorted(eager)
            value["partition"] = {
                "source_path": str(args.input),
                "source_sha256": sha256_path(args.input),
                "phase": phase,
                "phase_partition_index": phase_index,
                "point_count": len(shapes),
                "selection_policy": "phase_then_original_order_contiguous",
                "latency_labels_used": False,
            }
            validate_config(value)
            filename = f"{args.prefix}-{phase}-{phase_index:02d}.json"
            path = args.output_dir / filename
            write_json(path, value)
            partitions.append(
                {
                    "path": str(path),
                    "sha256": sha256_path(path),
                    "phase": phase,
                    "point_count": len(shapes),
                    "point_keys": [list(point_key(shape)) for shape in shapes],
                }
            )

    partition_keys = [tuple(key) for item in partitions for key in item["point_keys"]]
    if partition_keys != contract["keys"]:
        # Phase-separated files intentionally move all decode points after all
        # prefill points, which already matches the campaign case ordering.
        if set(partition_keys) != contract["key_set"]:
            raise ValueError("partitions do not exactly cover source points")
        if len(partition_keys) != len(set(partition_keys)):
            raise ValueError("partition point overlap detected")
    manifest = {
        "schema_version": 1,
        "source_path": str(args.input),
        "source_sha256": sha256_path(args.input),
        "source_point_count": len(contract["keys"]),
        "prefill_chunk_size": args.prefill_chunk_size,
        "decode_chunk_size": args.decode_chunk_size,
        "latency_labels_used": False,
        "partitions": partitions,
    }
    manifest_path = args.output_dir / f"{args.prefix}-manifest.json"
    write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "status": "case_partition_pass",
                "partition_count": len(partitions),
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
