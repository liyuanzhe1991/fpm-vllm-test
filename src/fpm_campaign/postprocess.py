from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .capability import evaluate as evaluate_capability
from .subset import subset
from .timing_policy import decide as decide_timing
from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


def _locations(root: Path, spec: dict[str, Any]) -> tuple[Path, Path]:
    relative = Path(spec["candidate_id"]) / spec["stage"] / spec["attempt_id"]
    return root / "runs" / relative / "raw", root / "derived" / relative


def process(
    root: Path,
    run_spec_path: Path,
    aggregate_path: Path | None = None,
) -> dict[str, Any]:
    """Create deterministic derived products for a successful stage.

    The function never mutates raw evidence.  It requires the validated
    aggregate emitted by extraction and writes only below ``derived/``.
    """

    root = root.resolve()
    run_spec_path = run_spec_path.resolve()
    aggregate_path = None if aggregate_path is None else aggregate_path.resolve()
    spec = load_json(run_spec_path)
    raw_dir, derived_dir = _locations(root, spec)
    aggregate_path = aggregate_path or derived_dir / "aggregate.json"
    aggregate = load_json(aggregate_path)
    if aggregate.get("run_id") != spec["run_id"]:
        raise ValueError("aggregate/run-spec run_id mismatch")
    if aggregate.get("candidate_id") != spec["candidate_id"]:
        raise ValueError("aggregate/run-spec candidate mismatch")
    if not raw_dir.is_dir():
        raise ValueError(f"raw evidence directory is missing: {raw_dir}")
    derived_dir.mkdir(parents=True, exist_ok=True)

    products: dict[str, dict[str, Any]] = {}
    stage_status = "passed"
    if spec["stage"] == "probe":
        capability_path = derived_dir / "capability.json"
        capability = evaluate_capability(
            root,
            aggregate_path,
            raw_dir / "pod-logs",
            run_spec_path,
            raw_dir / "artifacts",
        )
        write_json(capability_path, capability)
        products["capability"] = {
            "path": str(capability_path.relative_to(root)),
            "sha256": sha256_path(capability_path),
            "status": capability["status"],
        }
        if capability["status"] != "passed":
            stage_status = "failed_capability_gate"

        timing_path = derived_dir / "timing-policy.json"
        timing = decide_timing(
            root,
            aggregate_path,
            raw_dir / "artifacts",
        )
        write_json(timing_path, timing)
        products["timing_policy"] = {
            "path": str(timing_path.relative_to(root)),
            "sha256": sha256_path(timing_path),
            "status": timing["status"],
            "selected_sparse_budget": timing["sparse"]["selected_budget"],
            "selected_validation_mode": timing["validation"]["selected_mode"],
        }
        if timing["status"] != "ready" and stage_status == "passed":
            stage_status = "blocked_timing_gate"

    case_config = load_json(raw_dir / "cases.json")
    if case_config.get("sampling_method") == "sampler_union":
        budget = int(case_config["per_method_budget"])
        subset_dir = derived_dir / "subsets"
        subset_dir.mkdir(parents=True, exist_ok=True)
        for method in case_config["member_methods"]:
            config_path = (
                root
                / f"config/cases/{spec['model']['model_id']}/{method}_{budget}.json"
            )
            output_path = subset_dir / f"{method}_{budget}.json"
            value = subset(
                aggregate,
                load_json(config_path),
                aggregate_path,
                config_path,
            )
            write_json(output_path, value)
            products[f"sampler_subset:{method}"] = {
                "path": str(output_path.relative_to(root)),
                "sha256": sha256_path(output_path),
                "point_count": value["measured_point_count"],
                "cancelled_point_count": len(value["cancelled_points"]),
            }

    manifest = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": stage_status,
        "run_id": spec["run_id"],
        "candidate_id": spec["candidate_id"],
        "stage": spec["stage"],
        "attempt_id": spec["attempt_id"],
        "raw_evidence_mutated": False,
        "sources": {
            "run_spec": {
                "path": str(run_spec_path.relative_to(root)),
                "sha256": sha256_path(run_spec_path),
            },
            "aggregate": {
                "path": str(aggregate_path.relative_to(root)),
                "sha256": sha256_path(aggregate_path),
            },
        },
        "products": products,
    }
    output_path = derived_dir / "postprocess-manifest.json"
    write_json(output_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path)
    args = parser.parse_args()
    result = process(args.root, args.run_spec, args.aggregate)
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
