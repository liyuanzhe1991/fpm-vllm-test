#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.prewarm import with_prefill_staged_prewarm  # noqa: E402
from fpm_campaign.util import load_json, sha256_path, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--successful-probe", type=Path, required=True)
    parser.add_argument("--eligible-domain", type=Path, required=True)
    parser.add_argument("--failure-evidence", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = load_json(args.case)
    probe = load_json(args.successful_probe)
    eligible = load_json(args.eligible_domain)
    value = with_prefill_staged_prewarm(
        case,
        prewarm_shapes=probe["shapes"],
        eligible_shapes=eligible["shapes"],
        evidence={
            "successful_probe_path": str(args.successful_probe),
            "successful_probe_sha256": sha256_path(args.successful_probe),
            "failure_evidence": args.failure_evidence,
            "retry_policy": "same_formal_points_with_probe_order_prewarm",
        },
    )
    write_json(args.output, value)
    print(
        json.dumps(
            {
                "status": "ready",
                "output": str(args.output),
                "prewarm_shapes": value["engine_prewarm_shapes"],
                "formal_point_count": value["counts"]["total"],
                "latency_labels_used": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
