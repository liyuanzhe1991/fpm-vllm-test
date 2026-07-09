#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from fpm_campaign.cases import point_key
from fpm_campaign.util import sha256_path, write_json
from fpm_campaign.validation import validate_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--suffix-length", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    source = json.loads(args.input.read_text())
    validate_config(source)
    point = {
        "point_type": "prefill",
        "batch_size": args.batch_size,
        "suffix_length": args.suffix_length,
        "prefix_length": 0,
    }
    if point_key(point) not in {point_key(shape) for shape in source["shapes"]}:
        raise ValueError("prewarm point must be part of the formal case set")

    output = copy.deepcopy(source)
    output["purpose"] = f"{source.get('purpose', 'cases')}_engine_prewarm"
    output["engine_prewarm_shapes"] = [point]
    output["engine_prewarm_repeats"] = args.repeats
    output["engine_prewarm_experiment"] = {
        "source_path": str(args.input),
        "source_sha256": sha256_path(args.input),
        "selection_policy": "explicit_maximum_moe_workspace_shape_before_formal_sweep",
        "latency_labels_used": False,
        "prewarm_included_in_results": False,
        "prewarm_included_in_case_sweep_timing": False,
    }
    validate_config(output)
    write_json(args.output, output)
    print(
        json.dumps(
            {
                "status": "engine_prewarm_config_pass",
                "output": str(args.output),
                "formal_point_count": len(output["shapes"]),
                "prewarm_point": point,
                "prewarm_repeats": args.repeats,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
