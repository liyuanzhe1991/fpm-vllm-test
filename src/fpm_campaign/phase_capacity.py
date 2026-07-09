from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .capacity_repair import phase_point, point_key, repair_phase, shape_from_point
from .phase_cases import phase_case
from .prewarm import select_prefill_boundary_prewarm
from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json
from .validation import validate_config


def _benchmark_artifacts(path: Path) -> list[Path]:
    output = []
    for candidate in sorted(path.glob("benchmark*.json")):
        value = load_json(candidate)
        if value.get("schema_version") == 2 and value.get("capacity_scan"):
            output.append(candidate)
    if not output:
        raise ValueError(f"no benchmark artifacts under {path}")
    return output


def build(
    *,
    root: Path,
    candidate_id: str,
    probe_attempt: str,
    phase: str,
    full_path: Path,
    sparse_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"unsupported phase: {phase}")
    probe_stage = "probe"
    run_dir = root / "runs" / candidate_id / probe_stage / probe_attempt
    run_spec_path = run_dir / "control/run-spec.json"
    artifacts = _benchmark_artifacts(run_dir / "raw/artifacts")
    full = load_json(full_path)
    sparse = load_json(sparse_path)
    run_spec = load_json(run_spec_path)
    full_contract = validate_config(full)
    sparse_contract = validate_config(sparse)
    if full_contract["active_phases"] != [phase]:
        raise ValueError(f"capacity domain is not {phase}-only")
    if sparse_contract["active_phases"] != [phase]:
        raise ValueError(f"sparse design is not {phase}-only")
    if run_spec["candidate_id"] != candidate_id or run_spec["stage"] != probe_stage:
        raise ValueError(f"{phase} probe run-spec scope mismatch")

    all_keys = full_contract["keys"]
    all_key_set = set(all_keys)
    cancelled_union = set()
    scans = []
    for artifact in artifacts:
        benchmark = load_json(artifact)
        if benchmark.get("status") != "passed":
            raise ValueError(f"benchmark is not passed: {artifact}")
        scan = benchmark["capacity_scan"]
        if int(scan["requested_point_count"]) != len(all_keys):
            raise ValueError(f"capacity scan did not cover {phase} AIC domain")
        cancelled = {
            point_key(item["point"]) for item in scan.get("cancelled_points") or []
        }
        if not cancelled <= all_key_set:
            raise ValueError(f"capacity scan contains points outside {phase} domain")
        cancelled_union.update(cancelled)
        scans.append(
            {
                "artifact_path": str(artifact.relative_to(root)),
                "artifact_sha256": sha256_path(artifact),
                "dp_rank": int((benchmark.get("config") or {}).get("dp_rank", -1)),
                "available_physical_blocks": int(scan["available_physical_blocks"]),
                "eligible_point_count": int(scan["eligible_point_count"]),
                "cancelled_point_count": int(scan["cancelled_point_count"]),
            }
        )

    eligible_keys = all_key_set - cancelled_union
    all_points = [phase_point(key) for key in all_keys]
    eligible_points = {phase_point(key) for key in eligible_keys}
    selection_manifest = load_json(root / "manifests/sampling_design.json")
    model_id = run_spec["model"]["model_id"]
    model_config = load_json(root / f"config/models/{model_id}.json")
    source_model_id = model_config.get("aic_case_source_model_id", model_id)
    phase_design = selection_manifest["models"][source_model_id]["phase_designs"][phase]
    repair = repair_phase(
        phase=phase,
        all_points=all_points,
        eligible_points=eligible_points,
        phase_design=phase_design,
    )
    repaired_keys = {
        point_key(shape_from_point(phase, tuple(point)))
        for point in repair["repaired_points"]
    }
    repaired_shapes = [
        shape_from_point(phase, tuple(point)) for point in repair["repaired_points"]
    ]
    eligible_shapes = [
        shape_from_point(phase, phase_point(key))
        for key in all_keys
        if key in eligible_keys
    ]
    heldout_shapes = [
        shape_from_point(phase, phase_point(key))
        for key in all_keys
        if key in eligible_keys and key not in repaired_keys
    ]
    source = {
        "method": f"{phase}_capacity_intersection_then_role_preserving_anchor_halton_maximin_backfill",
        "latency_labels_used": False,
        "latency_fields_read_by_algorithm": [],
        "candidate_id": candidate_id,
        "probe_run_id": run_spec["run_id"],
        "probe_stage": probe_stage,
        "probe_attempt": probe_attempt,
        "full_candidate_path": str(full_path.relative_to(root)),
        "full_candidate_sha256": sha256_path(full_path),
        "sparse_design_path": str(sparse_path.relative_to(root)),
        "sparse_design_sha256": sha256_path(sparse_path),
        "run_spec_path": str(run_spec_path.relative_to(root)),
        "run_spec_sha256": sha256_path(run_spec_path),
        "capacity_scans": scans,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    prewarm_shapes = (
        [select_prefill_boundary_prewarm(eligible_shapes)] if phase == "prefill" else []
    )
    formal_source = dict(source)
    if prewarm_shapes:
        formal_source["engine_prewarm"] = {
            "method": "max_fresh_tokens_then_max_batch_aic_boundary",
            "latency_labels_used": False,
            "included_in_formal_results": False,
            "included_in_case_sweep_timing": False,
            "repeats": 1,
            "shape": prewarm_shapes[0],
        }
    outputs = {}
    for name, shapes, allow_filter in (
        ("sparse", repaired_shapes, False),
        ("heldout", heldout_shapes, False),
        ("eligible_full", eligible_shapes, False),
    ):
        value = phase_case(
            full,
            phase=phase,
            shapes=shapes,
            envelope_shapes=eligible_shapes,
            purpose=f"{candidate_id}_{phase}_only_capacity_{name}",
            source={**formal_source, "role": name},
            allow_runtime_capacity_filter=allow_filter,
            engine_prewarm_shapes=prewarm_shapes,
            engine_prewarm_repeats=1 if prewarm_shapes else 0,
        )
        path = output_dir / f"{phase}_capacity_{name}_{len(shapes)}.json"
        write_json(path, value)
        outputs[name] = {
            "path": str(path.relative_to(root)),
            "sha256": sha256_path(path),
        }

    result = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": "passed",
        "candidate_id": candidate_id,
        "phase": phase,
        "probe_stage": probe_stage,
        "probe_attempt": probe_attempt,
        "method": source["method"],
        "latency_labels_used": False,
        "capacity_policy": "eligible_on_every_observed_dp_rank",
        "counts": {
            "aic_candidate": len(all_keys),
            "capacity_eligible": len(eligible_keys),
            "capacity_cancelled": len(cancelled_union),
            "sparse_budget": len(repaired_shapes),
            "heldout": len(heldout_shapes),
        },
        "phase_result": repair,
        "sources": source,
        "artifacts": outputs,
    }
    write_json(output_dir / "capacity-repair.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--probe-attempt", required=True)
    parser.add_argument("--phase", choices=("prefill", "decode"), required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--sparse", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(
        root=args.root.resolve(),
        candidate_id=args.candidate,
        probe_attempt=args.probe_attempt,
        phase=args.phase,
        full_path=args.full.resolve(),
        sparse_path=args.sparse.resolve(),
        output_dir=args.output_dir.resolve(),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
