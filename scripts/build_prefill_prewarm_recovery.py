#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.prewarm import with_prefill_boundary_prewarm  # noqa: E402
from fpm_campaign.util import load_json, sha256_path, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--eligible-full", type=Path, required=True)
    parser.add_argument("--failure-evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    input_path = args.input.resolve()
    eligible_path = args.eligible_full.resolve()
    evidence = None
    if args.failure_evidence:
        failure_path = args.failure_evidence.resolve()
        failure = load_json(failure_path)
        if failure.get("classification") != "deterministic_capacity_failure":
            raise SystemExit("prewarm recovery requires deterministic capacity failure")
        evidence = {
            "recovery_trigger": "prior_formal_sweep_runtime_oom",
            "failure_evidence_path": str(failure_path),
            "failure_evidence_sha256": sha256_path(failure_path),
            "failure_root_cause": failure.get("root_cause"),
        }
    value = with_prefill_boundary_prewarm(
        load_json(input_path),
        eligible_shapes=load_json(eligible_path)["shapes"],
        evidence=evidence,
    )
    value["purpose"] = f"{value['purpose']}_engine_prewarm_recovery"
    write_json(args.output.resolve(), value)
    print(
        f"prefill prewarm recovery={args.output} "
        f"shape={value['engine_prewarm_shapes'][0]}"
    )


if __name__ == "__main__":
    main()
