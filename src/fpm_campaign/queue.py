from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


def generate(root: Path) -> dict[str, Any]:
    matrix_path = root / "manifests/matrix.json"
    matrix = load_json(matrix_path)
    candidates = matrix["candidates"]
    candidate_ids = {item["candidate_id"] for item in candidates}
    runtime_capacity_gates = {}
    gate_sources = {}
    for gate_path in sorted((root / "manifests/runtime_capacity_gates").glob("*.json")):
        gate = load_json(gate_path)
        if gate.get("status") != "blocked_before_fpm_measurement":
            raise ValueError(f"unsupported runtime capacity gate status: {gate_path}")
        for candidate_id in gate["blocked_candidate_ids"]:
            if candidate_id not in candidate_ids:
                raise ValueError(
                    f"runtime gate names unknown candidate: {candidate_id}"
                )
            if candidate_id in runtime_capacity_gates:
                raise ValueError(f"duplicate runtime capacity gate: {candidate_id}")
            runtime_capacity_gates[candidate_id] = gate
            gate_sources[candidate_id] = gate_path
    mode_order = {"tp": 0, "tep": 1, "dep": 2, "pp": 3}
    axis_order = {
        "baseline": 0,
        "prefill_attention": 1,
        "decode_attention": 2,
        "moe": 3,
        "tp_communication": 4,
        "ep_communication": 5,
    }
    # Lower world sizes establish basic load/support first when they are
    # statically feasible. A statically blocked lower scale does not prevent a
    # larger feasible scale from receiving its own runtime probe.
    ordered = sorted(
        candidates,
        key=lambda item: (
            item["world_size"],
            axis_order[item["backend_variant"]["axis"]],
            mode_order[item["mode"]],
            item["backend_variant"]["id"],
            item["candidate_id"],
        ),
    )
    entries = []
    for index, item in enumerate(ordered):
        blocked = item["static_assessment"]["status"] == "blocked"
        runtime_gate = runtime_capacity_gates.get(item["candidate_id"])
        status = (
            "cancelled_static"
            if blocked
            else (
                "cancelled_runtime_capacity"
                if runtime_gate is not None
                else "pending_runtime_gates"
            )
        )
        reason = item["static_assessment"]["blocking_reasons"]
        if runtime_gate is not None and not blocked:
            gate_path = gate_sources[item["candidate_id"]]
            reason = [
                runtime_gate["propagation_rule"]["reason"],
                f"evidence={gate_path.relative_to(root)}",
            ]
        entries.append(
            {
                "order": index + 1,
                "candidate_id": item["candidate_id"],
                "model_id": item["model_id"],
                "world_size": item["world_size"],
                "mode": item["mode"],
                "backend_variant": item["backend_variant"],
                "stage": "probe",
                "case_config": f"config/cases/{item['model_id']}/probe_10.json",
                "status": status,
                "reason": reason,
                "infra_retry_limit": 1,
                "deterministic_failure_retry": False,
            }
        )
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "matrix_sha256": sha256_path(matrix_path),
        "runtime_capacity_gate_sha256": {
            str(path.relative_to(root)): sha256_path(path)
            for path in sorted(set(gate_sources.values()))
        },
        "ordering": "W4 before W8 before W16; baseline before one-axis backend variants; TP, TEP, DEP, then PP",
        "promotion_rule": "advance by world size after the previous feasible scale passes; a statically blocked lower scale is recorded but does not block the next feasible scale",
        "entries": entries,
        "counts": {
            "total": len(entries),
            "pending_runtime_gates": sum(
                item["status"] == "pending_runtime_gates" for item in entries
            ),
            "cancelled_static": sum(
                item["status"] == "cancelled_static" for item in entries
            ),
            "cancelled_runtime_capacity": sum(
                item["status"] == "cancelled_runtime_capacity" for item in entries
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "manifests/execution_queue.json"
    value = generate(args.root)
    write_json(output, value)
    print(json.dumps(value["counts"], indent=2))


if __name__ == "__main__":
    main()
