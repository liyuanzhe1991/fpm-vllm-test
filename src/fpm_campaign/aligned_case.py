from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .cases import counts, point_key
from .util import load_json, sha256_path, write_json
from .validation import validate_config


def _order_key(shape: dict[str, Any]) -> str:
    payload = json.dumps(point_key(shape), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def build(full_path: Path, sampler_union_path: Path) -> dict[str, Any]:
    full = load_json(full_path)
    sampler = load_json(sampler_union_path)
    for name in (
        "model_id",
        "runtime_constraints",
        "warmup_repeats",
        "measured_repeats",
    ):
        if full.get(name) != sampler.get(name):
            raise ValueError(f"aligned source mismatch for {name}")
    full_allow_filter = bool(full.get("allow_runtime_capacity_filter", True))
    sampler_allow_filter = bool(sampler.get("allow_runtime_capacity_filter", True))
    if full_allow_filter != sampler_allow_filter:
        raise ValueError("aligned source mismatch for allow_runtime_capacity_filter")
    by_key: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    for shape in [*(full.get("shapes") or []), *(sampler.get("shapes") or [])]:
        by_key.setdefault(point_key(shape), shape)
    shapes = sorted(by_key.values(), key=_order_key)
    output = {
        "schema_version": 1,
        "model_id": full["model_id"],
        "purpose": "aligned_full_plus_sampler_union_48_same_initialization",
        "sampling_method": "coordinate_hash_interleaved_aligned_validation",
        "validation_data_access": {
            "coordinate_grid": "frozen_config_only",
            "latency_labels": "none",
            "prior_model_latency": "none",
        },
        "source_design": {
            "full": {"path": str(full_path), "sha256": sha256_path(full_path)},
            "sampler_union": {
                "path": str(sampler_union_path),
                "sha256": sha256_path(sampler_union_path),
            },
            "ordering": "sha256_of_point_coordinate_only",
        },
        "runtime_constraints": full["runtime_constraints"],
        "warmup_repeats": full["warmup_repeats"],
        "measured_repeats": full["measured_repeats"],
        "allow_runtime_capacity_filter": full_allow_filter,
        "required_cudagraph_capture_sizes": sorted(
            {
                *map(int, full["required_cudagraph_capture_sizes"]),
                *map(int, sampler["required_cudagraph_capture_sizes"]),
            }
        ),
        "counts": counts(shapes),
        "shapes": shapes,
    }
    validate_config(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--sampler-union", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = build(args.full, args.sampler_union)
    write_json(args.output, output)
    print(
        json.dumps(
            {
                "status": "aligned_case_pass",
                "counts": output["counts"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
