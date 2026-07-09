from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


def decide(root: Path, aggregate_path: Path, raw_artifacts_dir: Path) -> dict[str, Any]:
    campaign = load_json(root / "config/campaign.json")
    sampling = load_json(root / "manifests/sampling_design.json")
    validation = load_json(root / "manifests/validation_design.json")
    aggregate = load_json(aggregate_path)
    benchmark_paths = sorted(raw_artifacts_dir.glob("benchmark*.json"))
    timing_paths = sorted(raw_artifacts_dir.glob("run-timing-node*.json"))
    if not benchmark_paths or not timing_paths:
        raise ValueError("timing policy requires benchmark and run-timing artifacts")
    benchmarks = [load_json(path) for path in benchmark_paths]
    timings = [load_json(path) for path in timing_paths]
    if any(item.get("validation_status") != "passed" for item in timings):
        raise ValueError("probe timing is not validated")
    sweep_seconds = max(
        float(item["case_sweep_timing"]["elapsed_seconds"]) for item in benchmarks
    )
    job_seconds = max(float(item["elapsed_seconds"]) for item in timings)
    measured_points = int(aggregate["measured_point_count"])
    sample = benchmarks[0]
    repeats = int(sample["config"]["warmup_repeats"]) + int(
        sample["config"]["measured_repeats"]
    )
    forwards = measured_points * repeats
    if forwards <= 0 or sweep_seconds <= 0 or job_seconds <= 0:
        raise ValueError("invalid probe timing")
    seconds_per_target_forward = sweep_seconds / forwards
    initialization_seconds = max(0.0, job_seconds - sweep_seconds)
    planning_margin = 1.20
    model_id = aggregate["candidate_id"].split("__", 1)[0]
    model_profile = load_json(root / f"config/models/{model_id}.json")
    source_model_id = model_profile.get("aic_case_source_model_id", model_id)
    probe_config = load_json(root / f"config/cases/{source_model_id}/probe_10.json")
    probe_capture_count = len(probe_config["required_cudagraph_capture_sizes"])

    def projection(config_path: Path) -> dict[str, float | int | str]:
        config = load_json(config_path)
        point_count = int(config["counts"]["total"])
        capture_count = len(config["required_cudagraph_capture_sizes"])
        sweep = planning_margin * seconds_per_target_forward * point_count * repeats
        return {
            "path": str(config_path.relative_to(root)),
            "point_count": point_count,
            "capture_size_count": capture_count,
            "fixed_initialization_seconds": initialization_seconds + sweep,
            "capture_scaled_conservative_seconds": (
                initialization_seconds * max(1.0, capture_count / probe_capture_count)
                + sweep
            ),
        }

    design = sampling["models"][source_model_id]
    primary_path = (
        root
        / sampling["artifacts"][
            f"{source_model_id}:anchors_halton_workload_maximin_96.json"
        ]["path"]
    )
    primary_projection = projection(primary_path)
    union = design["comparison_union"]
    union_projection = (
        projection(root / union["path"])
        if union["status"] == "within_half_budget_cap"
        else None
    )
    validation_model = validation["models"][source_model_id]
    full_projection = projection(root / validation_model["full_static_legal"]["path"])
    runtime_limit = float(campaign["runtime"]["benchmark_timeout_seconds"])
    sparse_ready = (
        float(primary_projection["capture_scaled_conservative_seconds"])
        <= runtime_limit
    )
    full_within_one_job = (
        float(full_projection["capture_scaled_conservative_seconds"]) <= runtime_limit
    )
    return {
        "schema_version": 2,
        "generated_at": utc_now(),
        "status": "ready" if sparse_ready else "blocked",
        "run_id": aggregate["run_id"],
        "candidate_id": aggregate["candidate_id"],
        "model_profile_id": model_id,
        "aic_case_source_model_id": source_model_id,
        "source_hashes": {
            "aggregate": sha256_path(aggregate_path),
            "sampling_design": sha256_path(root / "manifests/sampling_design.json"),
            "validation_design": sha256_path(root / "manifests/validation_design.json"),
            **{f"benchmark:{path.name}": sha256_path(path) for path in benchmark_paths},
            **{f"timing:{path.name}": sha256_path(path) for path in timing_paths},
        },
        "observed": {
            "probe_measured_points": measured_points,
            "probe_target_forwards": forwards,
            "case_sweep_seconds": sweep_seconds,
            "node_command_seconds": job_seconds,
            "initialization_seconds_estimate": initialization_seconds,
            "seconds_per_target_forward": seconds_per_target_forward,
            "probe_capture_size_count": probe_capture_count,
        },
        "planning_margin": planning_margin,
        "sparse": {
            "selected_budget": int(design["selected_budget"]),
            "selected_mode": "primary_aic_filtered",
            "projected_job_seconds": primary_projection,
            "comparison_union_projected_job_seconds": union_projection,
            "within_runtime_limit": sparse_ready,
        },
        "validation": {
            "selected_mode": "full" if full_within_one_job else "full_split_required",
            "projected_job_seconds": full_projection,
            "within_single_job_runtime_limit": full_within_one_job,
        },
        "interpretation": "The projection uses this candidate's measured probe timing and the frozen coordinate-only AIC filtering design. It is a scheduling bound, not a model-performance result.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--raw-artifacts-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = decide(args.root, args.aggregate, args.raw_artifacts_dir)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
