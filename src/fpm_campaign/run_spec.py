from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json
from .validation import validate_config


RUN_ID_RE = re.compile(r"^[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?$")


def find_candidate(matrix: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    matches = [
        item for item in matrix["candidates"] if item["candidate_id"] == candidate_id
    ]
    if len(matches) != 1:
        raise ValueError(f"candidate not found or ambiguous: {candidate_id}")
    return matches[0]


def build(
    root: Path,
    candidate_id: str,
    stage: str,
    case_path: Path,
    run_id: str,
    attempt_id: str,
    matrix_path: Path | None = None,
) -> dict[str, Any]:
    if not RUN_ID_RE.fullmatch(run_id) or len(run_id) > 63:
        raise ValueError(f"run ID is not a valid Kubernetes label/name: {run_id}")
    if not re.fullmatch(r"attempt-[1-9][0-9]*", attempt_id):
        raise ValueError(f"invalid attempt ID: {attempt_id}")
    if stage not in {
        "probe",
        "correctness",
        "sparse",
        "sampler_union",
        "sampler_comparison",
        "full",
        "audit",
        "cv_rerun",
        "profile",
        "aligned_validation",
        "decode_probe",
        "decode_sparse",
        "decode_audit",
    }:
        raise ValueError(f"unsupported stage: {stage}")
    campaign = load_json(root / "config/campaign.json")
    matrix_path = (matrix_path or root / "manifests/matrix.json").resolve()
    matrix = load_json(matrix_path)
    candidate = find_candidate(matrix, candidate_id)
    assessment = candidate["static_assessment"]
    if assessment["status"] == "blocked":
        raise ValueError(
            f"candidate is statically blocked: {assessment['blocking_reasons']}"
        )
    model = load_json(root / f"config/models/{candidate['model_id']}.json")
    if (
        model.get("inventory_status") != "observed"
        or not model.get("model_path")
        or not model.get("checkpoint_bytes")
    ):
        raise ValueError(f"model inventory is not frozen: {model['model_id']}")
    case_path = case_path.resolve()
    config = load_json(case_path)
    contract = validate_config(config)
    if config.get("model_id") != model["model_id"]:
        raise ValueError(
            f"case model {config.get('model_id')} does not match candidate model {model['model_id']}"
        )
    capture_sizes = config["required_cudagraph_capture_sizes"]
    capture_limit = int(campaign["runtime"]["piecewise_cudagraph"]["max_capture_size"])
    if int(config["cudagraph_capture_limit"]) != capture_limit:
        raise ValueError("case/runtime CUDA graph capture limits differ")
    if max(capture_sizes) > capture_limit:
        raise ValueError("case config requires CUDA graph size above runtime maximum")
    # vLLM requires max_cudagraph_capture_size to equal the largest explicit
    # capture size.  The campaign-wide value is only an upper bound; a
    # phase-specific case may intentionally use a smaller engine envelope.
    maximum_capture = int(max(capture_sizes))
    topology = {
        "world_size": int(candidate["world_size"]),
        "tensor_parallel_size": int(candidate["tensor_parallel_size"]),
        "pipeline_parallel_size": int(candidate["pipeline_parallel_size"]),
        "data_parallel_size": int(candidate["data_parallel_size"]),
        "expert_parallel_enabled": bool(candidate["expert_parallel_enabled"]),
        "nodes": int(candidate["nodes"]),
        "gpus_per_node": int(candidate["gpus_per_node"]),
    }
    if (
        topology["tensor_parallel_size"]
        * topology["pipeline_parallel_size"]
        * topology["data_parallel_size"]
        != topology["world_size"]
    ):
        raise ValueError("invalid topology product")
    override_path = root / "config/candidate_runtime_overrides.json"
    override_config = (
        load_json(override_path) if override_path.exists() else {"candidates": {}}
    )
    if override_config.get("schema_version") != 1:
        raise ValueError("unsupported candidate runtime override schema")
    overrides = override_config.get("candidates") or {}
    topology_candidate_id = candidate_id.split("__be_", 1)[0]
    runtime_override_key = (
        candidate_id if candidate_id in overrides else topology_candidate_id
    )
    runtime_override = overrides.get(runtime_override_key)
    nominal_max_model_len = int(contract["constraints"]["max_model_len"])
    runtime_max_model_len = int(
        (runtime_override or {}).get("max_model_len", nominal_max_model_len)
    )
    if not 2 <= runtime_max_model_len <= nominal_max_model_len:
        raise ValueError(
            f"invalid candidate max_model_len override: {runtime_max_model_len} "
            f"not in [2, {nominal_max_model_len}]"
        )
    nominal_gpu_memory_utilization = float(
        model.get(
            "runtime_gpu_memory_utilization",
            campaign["runtime"]["gpu_memory_utilization"],
        )
    )
    runtime_gpu_memory_utilization = float(
        (runtime_override or {}).get(
            "gpu_memory_utilization", nominal_gpu_memory_utilization
        )
    )
    if not 0 < runtime_gpu_memory_utilization <= nominal_gpu_memory_utilization:
        raise ValueError(
            "candidate gpu_memory_utilization must be positive and no greater "
            f"than nominal {nominal_gpu_memory_utilization}: "
            f"{runtime_gpu_memory_utilization}"
        )
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "campaign_id": campaign["campaign_id"],
        "run_id": run_id,
        "attempt_id": attempt_id,
        "candidate_id": candidate_id,
        "stage": stage,
        "cluster": campaign["cluster"],
        "image": campaign["runtime"]["image"],
        "model": {
            "model_id": model["model_id"],
            "served_model_name": model["served_model_name"],
            "model_path": model["model_path"],
            "checkpoint_bytes": int(model["checkpoint_bytes"]),
            "architecture": model["architecture"],
            "weight_precision": model["weight_precision"],
            "kv_cache_dtype": model["kv_cache_dtype"],
            "runtime_extra_args": model.get("runtime_extra_args") or [],
        },
        "topology": topology,
        "backend_variant": dict(candidate["backend_variant"]),
        "runtime": {
            "block_size": int(contract["constraints"]["scheduler_block_size"]),
            "gpu_memory_utilization": runtime_gpu_memory_utilization,
            "max_model_len": runtime_max_model_len,
            "phase_scope": contract["engine_envelope"]["phase_scope"],
            "max_num_batched_tokens": int(
                contract["engine_envelope"]["max_num_batched_tokens"]
            ),
            "max_num_seqs": int(contract["engine_envelope"]["max_num_seqs"]),
            "benchmark_timeout_seconds": int(
                campaign["runtime"]["benchmark_timeout_seconds"]
            ),
            "controller_timeout_seconds": int(
                campaign["runtime"]["stage_controller_timeout_seconds"]
            ),
            "cudagraph_mode": campaign["runtime"]["piecewise_cudagraph"]["mode"],
            "cudagraph_capture_sizes": capture_sizes,
            "max_cudagraph_capture_size": maximum_capture,
        },
        "resources": {
            "pod_gpu_request": topology["gpus_per_node"],
            "pod_memory_request_gib": min(900, topology["gpus_per_node"] * 112),
        },
        "case_config": {
            "source_path": str(case_path),
            "sha256": sha256_path(case_path),
            "purpose": config["purpose"],
            "counts": contract["counts"],
            "warmup_repeats": contract["warmups"],
            "measured_repeats": contract["repeats"],
        },
        "implementation": {
            "scheduler_sha256": sha256_path(
                root / "scheduler/explicit_case_scheduler.py"
            ),
            "runtime_entrypoint_sha256": sha256_path(root / "scheduler/run_engine.sh"),
            "validator_sha256": sha256_path(root / "src/fpm_campaign/validation.py"),
            "case_contract_sha256": sha256_path(root / "src/fpm_campaign/cases.py"),
            "runtime_api_contract_sha256": sha256_path(
                root / "config/runtime_api_contract.json"
            ),
            "k8s_template_sha256": sha256_path(root / "k8s/run.yaml.tpl"),
            "model_config_sha256": sha256_path(
                root / f"config/models/{candidate['model_id']}.json"
            ),
            "campaign_config_sha256": sha256_path(root / "config/campaign.json"),
            "matrix_path": str(matrix_path),
            "matrix_sha256": sha256_path(matrix_path),
            "backend_variants_sha256": sha256_path(
                root / campaign["matrix"]["backend_variants_path"]
            ),
        },
        "expected": {
            "dp_rank_count": topology["data_parallel_size"],
            "pod_count": topology["nodes"],
            "requested_point_count_per_dp_rank": contract["counts"]["total"],
        },
        "cleanup": {
            "selector": f"fpm.nvidia.com/run-id={run_id}",
            "command": f"RUN_ID={run_id} scripts/cleanup_run.sh",
            "evidence_before_delete": True,
        },
    }
    if runtime_override:
        result["runtime_override"] = dict(runtime_override)
        result["runtime_override"]["matched_key"] = runtime_override_key
        result["runtime_override"]["source_path"] = str(override_path.resolve())
        result["runtime_override"]["sha256"] = sha256_path(override_path)
        result["implementation"]["candidate_runtime_overrides_sha256"] = sha256_path(
            override_path
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt", default="attempt-1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix", type=Path)
    args = parser.parse_args()
    result = build(
        args.root,
        args.candidate,
        args.stage,
        args.cases,
        args.run_id,
        args.attempt,
        args.matrix,
    )
    write_json(args.output, result)
    print(
        json.dumps(
            {
                "status": "run_spec_pass",
                "output": str(args.output),
                "candidate_id": args.candidate,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
