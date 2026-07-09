from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .capacity_repair import phase_point, point_key, repair_phase, shape_from_point
from .phase_cases import phase_case
from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json
from .validation import validate_config


def _length(shape: dict[str, Any], phase: str) -> int:
    return int(shape["suffix_length"] if phase == "prefill" else shape["prefix_length"])


def _workload(shape: dict[str, Any], phase: str) -> int:
    return int(shape["batch_size"]) * _length(shape, phase)


def build(
    *,
    root: Path,
    input_path: Path,
    output_dir: Path,
    max_workload: int,
    max_batch_size: int | None = None,
    max_length: int | None = None,
    evidence: str,
) -> dict[str, Any]:
    """Create a smaller AIC subdomain after a measured runtime OOM.

    The filter uses only coordinates and an observed capacity boundary.  It does
    not read latency labels.  The boundary probe takes the largest retained
    length for every retained batch size, covering both long-sequence/small-B
    and short-sequence/large-B regimes.
    """

    if max_workload < 1:
        raise ValueError("max_workload must be positive")
    value = load_json(input_path)
    contract = validate_config(value)
    if len(contract["active_phases"]) != 1:
        raise ValueError("workload subdomain requires a phase-isolated input")
    phase = contract["active_phases"][0]
    shapes = []
    rejected = []
    for shape in value["shapes"]:
        batch = int(shape["batch_size"])
        length = _length(shape, phase)
        keep = (
            _workload(shape, phase) <= max_workload
            and (max_batch_size is None or batch <= max_batch_size)
            and (max_length is None or length <= max_length)
        )
        (shapes if keep else rejected).append(shape)
    if not shapes:
        raise ValueError("workload subdomain removed every AIC point")

    by_batch: dict[int, dict[str, Any]] = {}
    for shape in shapes:
        batch = int(shape["batch_size"])
        previous = by_batch.get(batch)
        if previous is None or (
            _workload(shape, phase),
            _length(shape, phase),
        ) > (
            _workload(previous, phase),
            _length(previous, phase),
        ):
            by_batch[batch] = shape
    probe_shapes = [by_batch[batch] for batch in sorted(by_batch)]

    source = {
        "method": "coordinate_only_aic_workload_subdomain_boundary_scan",
        "latency_labels_used": False,
        "latency_fields_read_by_algorithm": [],
        "input_path": str(input_path.relative_to(root)),
        "input_sha256": sha256_path(input_path),
        "observed_failure_evidence": evidence,
        "filter": {
            "max_workload": max_workload,
            "max_batch_size": max_batch_size,
            "max_length": max_length,
            "workload_definition": ("B*ISL" if phase == "prefill" else "B*PastKV"),
        },
        "scheduler_modified": False,
    }
    domain = phase_case(
        value,
        phase=phase,
        shapes=shapes,
        purpose=f"{value['model_id']}_{phase}_oom_subdomain_{max_workload}",
        source={**source, "role": "capacity_domain"},
        allow_runtime_capacity_filter=True,
    )
    probe = phase_case(
        value,
        phase=phase,
        shapes=probe_shapes,
        envelope_shapes=shapes,
        purpose=(
            f"{value['model_id']}_{phase}_oom_subdomain_boundary_probe_{max_workload}"
        ),
        source={**source, "role": "per_batch_upper_boundary_probe"},
        allow_runtime_capacity_filter=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    domain_path = output_dir / f"{phase}_subdomain_full_{len(shapes)}.json"
    probe_path = (
        output_dir / f"{phase}_subdomain_boundary_probe_{len(probe_shapes)}.json"
    )
    write_json(domain_path, domain)
    write_json(probe_path, probe)
    result = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": "ready",
        "phase": phase,
        "latency_labels_used": False,
        "scheduler_modified": False,
        "counts": {
            "input_aic": len(value["shapes"]),
            "retained": len(shapes),
            "filtered": len(rejected),
            "boundary_probe": len(probe_shapes),
        },
        "filter": source["filter"],
        "artifacts": {
            "domain": {
                "path": str(domain_path.relative_to(root)),
                "sha256": sha256_path(domain_path),
            },
            "boundary_probe": {
                "path": str(probe_path.relative_to(root)),
                "sha256": sha256_path(probe_path),
            },
        },
        "evidence": evidence,
    }
    write_json(output_dir / "manifest.json", result)
    return result


def build_sampling_design(
    *,
    root: Path,
    full_path: Path,
    domain_path: Path,
    selection_path: Path,
    output_dir: Path,
    boundary_evidence: str,
) -> dict[str, Any]:
    """Repair the frozen AIC selection inside a measured workload subdomain.

    This is the formal follow-up to :func:`build`.  Points excluded by the
    measured capacity boundary are replaced with the existing role-preserving
    Anchor/Halton/Maximin algorithm.  Only coordinates and capacity membership
    are inputs; benchmark latency values are never read.
    """

    full = load_json(full_path)
    domain = load_json(domain_path)
    selection = load_json(selection_path)
    full_contract = validate_config(full)
    domain_contract = validate_config(domain)
    if len(full_contract["active_phases"]) != 1:
        raise ValueError("full workload domain must be phase isolated")
    if full_contract["active_phases"] != domain_contract["active_phases"]:
        raise ValueError("full and retained domains have different phases")
    phase = full_contract["active_phases"][0]
    if selection.get("latency_labels_used") is not False:
        raise ValueError("selection must explicitly exclude latency labels")
    phase_design = (selection.get("phases") or {}).get(phase)
    if not phase_design:
        raise ValueError(f"selection has no {phase} design")

    full_keys = [point_key(shape) for shape in full["shapes"]]
    domain_keys = [point_key(shape) for shape in domain["shapes"]]
    if len(full_keys) != len(set(full_keys)):
        raise ValueError("full workload domain contains duplicate points")
    if len(domain_keys) != len(set(domain_keys)):
        raise ValueError("retained workload domain contains duplicate points")
    if not set(domain_keys) <= set(full_keys):
        raise ValueError("retained workload domain is not a subset of the full domain")

    all_points = [phase_point(key) for key in full_keys]
    eligible_points = {phase_point(key) for key in domain_keys}
    phase_result = repair_phase(
        phase=phase,
        all_points=all_points,
        eligible_points=eligible_points,
        phase_design=phase_design,
    )
    sparse_shapes = [
        shape_from_point(phase, tuple(point))
        for point in phase_result["repaired_points"]
    ]
    sparse_keys = {point_key(shape) for shape in sparse_shapes}
    heldout_shapes = [
        shape_from_point(phase, phase_point(key))
        for key in domain_keys
        if key not in sparse_keys
    ]
    budget = len(sparse_shapes)
    if budget > len(domain_keys) // 2:
        raise ValueError(
            f"repaired budget {budget} exceeds half of retained domain "
            f"{len(domain_keys)}"
        )
    if len(heldout_shapes) < 32:
        raise ValueError("retained held-out set is smaller than the accuracy gate")

    prewarm_shapes: list[dict[str, int | str]] = []
    if phase == "prefill":
        # Allocate the largest known-safe dynamic workspace before measured
        # shapes.  This is an unmeasured Engine prewarm, not a training point.
        prewarm_shape = max(
            domain["shapes"],
            key=lambda shape: (
                _workload(shape, phase),
                int(shape["batch_size"]),
                _length(shape, phase),
            ),
        )
        prewarm_shapes = [
            shape_from_point(phase, phase_point(point_key(prewarm_shape)))
        ]

    source = {
        "method": (
            "measured_workload_subdomain_then_role_preserving_"
            "anchor_halton_maximin_backfill"
        ),
        "latency_labels_used": False,
        "latency_fields_read_by_algorithm": [],
        "full_domain_path": str(full_path.relative_to(root)),
        "full_domain_sha256": sha256_path(full_path),
        "retained_domain_path": str(domain_path.relative_to(root)),
        "retained_domain_sha256": sha256_path(domain_path),
        "selection_path": str(selection_path.relative_to(root)),
        "selection_sha256": sha256_path(selection_path),
        "measured_boundary_evidence": boundary_evidence,
        "scheduler_modified": False,
    }
    common = {
        "base": domain,
        "phase": phase,
        "envelope_shapes": domain["shapes"],
        "source": source,
        "allow_runtime_capacity_filter": False,
        "engine_prewarm_shapes": prewarm_shapes or None,
        "engine_prewarm_repeats": 1 if prewarm_shapes else 0,
    }
    sparse = phase_case(
        shapes=sparse_shapes,
        purpose=f"{domain['model_id']}_{phase}_subdomain_sparse_{budget}",
        **common,
    )
    heldout = phase_case(
        shapes=heldout_shapes,
        purpose=(
            f"{domain['model_id']}_{phase}_subdomain_heldout_{len(heldout_shapes)}"
        ),
        **common,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    sparse_path = output_dir / f"{phase}_subdomain_sparse_{budget}.json"
    heldout_path = output_dir / f"{phase}_subdomain_heldout_{len(heldout_shapes)}.json"
    write_json(sparse_path, sparse)
    write_json(heldout_path, heldout)
    result = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": "ready",
        "phase": phase,
        "latency_labels_used": False,
        "scheduler_modified": False,
        "method": source["method"],
        "counts": {
            "full_aic_phase": len(full_keys),
            "retained_subdomain": len(domain_keys),
            "filtered_by_capacity_boundary": len(full_keys) - len(domain_keys),
            "sparse_budget": budget,
            "heldout": len(heldout_shapes),
            "selected_points_replaced": phase_result["replacement_count"],
        },
        "phase_repair": phase_result,
        "engine_prewarm_shapes": prewarm_shapes,
        "sources": source,
        "artifacts": {
            "sparse": {
                "path": str(sparse_path.relative_to(root)),
                "sha256": sha256_path(sparse_path),
            },
            "heldout": {
                "path": str(heldout_path.relative_to(root)),
                "sha256": sha256_path(heldout_path),
            },
        },
    }
    write_json(output_dir / "sampling-manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-workload", type=int, required=True)
    parser.add_argument("--max-batch-size", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args()
    result = build(
        root=args.root.resolve(),
        input_path=args.input.resolve(),
        output_dir=args.output_dir.resolve(),
        max_workload=args.max_workload,
        max_batch_size=args.max_batch_size,
        max_length=args.max_length,
        evidence=args.evidence,
    )
    print(result)


if __name__ == "__main__":
    main()
