from __future__ import annotations

import argparse
import copy
from pathlib import Path

from .util import CAMPAIGN_ROOT, load_json, sha256_path, write_json
from .validation import validate_config


def build(input_path: Path, output_path: Path) -> dict:
    value = copy.deepcopy(load_json(input_path))
    value["allow_runtime_capacity_filter"] = True
    source = dict(value.get("source") or {})
    source.update(
        {
            "role": "capacity_discovery_probe",
            "capacity_discovery_filtering_enabled": True,
            "formal_collection_filtering_enabled": False,
            "derived_from_path": str(input_path),
            "derived_from_sha256": sha256_path(input_path),
            "scheduler_modified": False,
        }
    )
    value["source"] = source
    validate_config(value)
    write_json(output_path, value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = build(args.input.resolve(), args.output.resolve())
    print(
        f"capacity discovery case={args.output} points={value['counts']['total']} "
        "allow_runtime_capacity_filter=true"
    )


if __name__ == "__main__":
    main()
