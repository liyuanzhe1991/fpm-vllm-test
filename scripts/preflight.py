#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AIC_ROOT = Path(os.environ.get("AIC_REPO", ROOT / "external/aiconfigurator")).resolve()
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.util import load_json, sha256_path  # noqa: E402
from fpm_campaign.validation import validate_config  # noqa: E402


def resolve_provenance_source(relative: str) -> Path:
    path = Path(relative)
    if path.parts and path.parts[0] == "aiconfigurator":
        return AIC_ROOT.joinpath(*path.parts[1:])
    return ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--case", type=Path)
    args = parser.parse_args()
    if not args.all and args.case is None:
        parser.error("use --all or --case")

    paths = (
        [args.case] if args.case else sorted((ROOT / "config/cases").rglob("*.json"))
    )
    verdict: dict = {
        "schema_version": 2,
        "status": "pass",
        "checks": {
            "case_configs": {
                str(
                    path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
                ): validate_config(load_json(path))["counts"]
                for path in paths
            }
        },
    }
    if not args.all:
        print(json.dumps(verdict, indent=2))
        return

    sampling = load_json(ROOT / "manifests/sampling_design.json")
    if sampling["validation_data_access"]["latency_labels"] != "none":
        raise ValueError("sampling design accessed latency labels")
    expected_runtime_models = {
        "glm52_nvfp4",
        "glm52_nvfp4_bf16kv",
        "glm52_fp8",
        "glm52_fp8_bf16kv",
    }
    expected_aic_models = {"glm52_nvfp4", "glm52_fp8"}
    if set(sampling["models"]) != expected_runtime_models:
        raise ValueError("GLM-5.2 precision coverage drift")
    for model_id, model_design in sampling["models"].items():
        if model_design["legal_point_count"] != 306:
            raise ValueError(f"{model_id} AIC candidate population drift")
        if (
            model_design["selected_budget"] != 96
            or model_design["maximum_budget"] != 153
        ):
            raise ValueError(f"{model_id} sparse budget drift")
        runtime_length = model_design["runtime_length"]
        if runtime_length["max_aic_input_tokens_per_request"] != 131073:
            raise ValueError(f"{model_id} AIC max input drift")
        if runtime_length["derived_max_model_len"] != 131074:
            raise ValueError(f"{model_id} runtime max_model_len is not AIC-derived")

    validation = load_json(ROOT / "manifests/validation_design.json")
    expected_counts = {
        "full_static_legal": {"prefill": 122, "decode": 184, "total": 306},
        "primary_sparse": {"prefill": 48, "decode": 48, "total": 96},
        "heldout_primary": {"prefill": 74, "decode": 136, "total": 210},
    }
    if set(validation["models"]) != expected_runtime_models:
        raise ValueError("validation precision coverage drift")
    for model_id, validation_model in validation["models"].items():
        for name, counts in expected_counts.items():
            if validation_model[name]["counts"] != counts:
                raise ValueError(f"{model_id} {name} population drift")
        if not validation_model["heldout_primary"]["pass_fail_allowed"]:
            raise ValueError(f"{model_id} heldout population is too small")

    proposal = load_json(
        ROOT / "config/proposals/glm52_aic_vllm_dsa_anchor_halton_maximin_96.json"
    )
    source = proposal["source"]
    if source["mapping_status"] != "all_model_paths_and_attention_contracts_match":
        raise ValueError("GLM-5.2 precisions do not have exact verified AIC mappings")
    if set(source["model_mappings"]) != expected_aic_models:
        raise ValueError("AIC model mapping precision coverage drift")
    if any(
        value["attention_contract_mismatches"]
        for value in source["model_mappings"].values()
    ):
        raise ValueError("GLM-5.2 AIC/checkpoint attention contract mismatch")
    for relative, expected in source["files"].items():
        path = resolve_provenance_source(relative)
        if sha256_path(path) != expected:
            raise ValueError(f"AIC/model mapping source drift: {relative}")

    matrix = load_json(ROOT / "manifests/matrix.json")
    blocked = [
        item
        for item in matrix["candidates"]
        if item["static_assessment"]["status"] == "blocked"
    ]
    eligible = [
        item
        for item in matrix["candidates"]
        if item["static_assessment"]["status"] == "eligible_for_runtime_preflight"
    ]
    if matrix["candidate_count"] != 355 or len(blocked) != 70 or len(eligible) != 285:
        raise ValueError("precision/scale/backend matrix population drift")
    if {item["world_size"] for item in eligible} != {4, 8, 16}:
        raise ValueError("matrix world-size scope drift")
    fp8_w4 = [
        item
        for item in matrix["candidates"]
        if item["model_id"] == "glm52_fp8" and item["world_size"] == 4
    ]
    if len(fp8_w4) != 50 or any(
        item["static_assessment"]["status"] != "blocked" for item in fp8_w4
    ):
        raise ValueError("FP8 W4 static OOM gate drift")

    cleanup = (ROOT / "scripts/cleanup_run.sh").read_text()
    executor = (ROOT / "scripts/execute_stage.sh").read_text()
    if "remaining=0" not in cleanup or 'RUN_ID="${run_id}"' not in executor:
        raise ValueError("cluster cleanup contract is incomplete")

    verdict["checks"].update(
        {
            "sampling_isolation": "pass",
            "exact_aic_model_mapping": "pass",
            "candidate_count_per_precision": 306,
            "selected_budget": 96,
            "heldout_count_per_precision": 210,
            "matrix": {
                "total": matrix["candidate_count"],
                "eligible": len(eligible),
                "blocked": len(blocked),
            },
            "cleanup_contract": "pass",
        }
    )
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
