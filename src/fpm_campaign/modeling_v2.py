from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

from .matrix import static_assessment
from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


MODEL_IDS = (
    "glm52_nvfp4",
    "glm52_nvfp4_bf16kv",
    "glm52_fp8",
    "glm52_fp8_bf16kv",
)

TOPOLOGIES: dict[int, tuple[dict[str, Any], ...]] = {
    4: (
        {"id": "tp4", "family": "tp", "tp": 4, "pp": 1, "dp": 1, "ep": False},
        {"id": "tep4", "family": "tep", "tp": 4, "pp": 1, "dp": 1, "ep": True},
        {"id": "dep4", "family": "dep", "tp": 1, "pp": 1, "dp": 4, "ep": True},
        {"id": "pp4", "family": "pp", "tp": 1, "pp": 4, "dp": 1, "ep": False},
        {"id": "tp2pp2", "family": "pp", "tp": 2, "pp": 2, "dp": 1, "ep": False},
    ),
    8: (
        {"id": "tp8", "family": "tp", "tp": 8, "pp": 1, "dp": 1, "ep": False},
        {"id": "tep8", "family": "tep", "tp": 8, "pp": 1, "dp": 1, "ep": True},
        {"id": "dep8", "family": "dep", "tp": 1, "pp": 1, "dp": 8, "ep": True},
        {"id": "tp2pp4", "family": "pp", "tp": 2, "pp": 4, "dp": 1, "ep": False},
        {"id": "tp4pp2", "family": "pp", "tp": 4, "pp": 2, "dp": 1, "ep": False},
    ),
    16: (
        {"id": "tp16", "family": "tp", "tp": 16, "pp": 1, "dp": 1, "ep": False},
        {"id": "tep16", "family": "tep", "tp": 16, "pp": 1, "dp": 1, "ep": True},
        {"id": "dep16", "family": "dep", "tp": 1, "pp": 1, "dp": 16, "ep": True},
        {"id": "tp4pp4", "family": "pp", "tp": 4, "pp": 4, "dp": 1, "ep": False},
        {"id": "tp8pp2", "family": "pp", "tp": 8, "pp": 2, "dp": 1, "ep": False},
    ),
}


def _variant_applies(variant: dict[str, Any], family: str, phase: str) -> bool:
    if family not in variant["applicable_modes"]:
        return False
    axis = variant["axis"]
    if axis == "prefill_attention" and phase != "prefill":
        return False
    if axis == "decode_attention" and phase != "decode":
        return False
    return True


def generate(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    campaign_path = root / "config/campaign.json"
    variant_path = root / "config/backend_variants.json"
    campaign = load_json(campaign_path)
    variants = load_json(variant_path)["variants"]
    models = {
        model_id: load_json(root / f"config/models/{model_id}.json")
        for model_id in MODEL_IDS
    }
    candidates: list[dict[str, Any]] = []
    for model_id, world in itertools.product(MODEL_IDS, sorted(TOPOLOGIES)):
        model = models[model_id]
        for topology in TOPOLOGIES[world]:
            phases = (
                ("prefill",) if topology["family"] == "pp" else ("prefill", "decode")
            )
            for phase in phases:
                for variant in variants:
                    if not _variant_applies(variant, topology["family"], phase):
                        continue
                    if model["weight_precision"] not in variant.get(
                        "applicable_precisions", [model["weight_precision"]]
                    ):
                        continue
                    candidate_id = (
                        f"{model_id}__{topology['id']}__w{world}"
                        f"__tp{topology['tp']}_pp{topology['pp']}_dp{topology['dp']}"
                        f"_ep{int(topology['ep'])}__phase_{phase}__be_{variant['id']}"
                    )
                    candidate = {
                        "candidate_id": candidate_id,
                        "model_id": model_id,
                        "mode": topology["id"],
                        "mode_family": topology["family"],
                        "phase": phase,
                        "world_size": world,
                        "tensor_parallel_size": topology["tp"],
                        "pipeline_parallel_size": topology["pp"],
                        "data_parallel_size": topology["dp"],
                        "expert_parallel_enabled": topology["ep"],
                        "nodes": 1 if world <= 8 else 2,
                        "gpus_per_node": world if world <= 8 else 8,
                        "backend_variant": {
                            "id": variant["id"],
                            "axis": variant["axis"],
                            "runtime_args": list(variant.get("runtime_args") or []),
                            "expected_markers": list(
                                variant.get("expected_markers") or []
                            ),
                            "forbidden_markers": list(
                                variant.get("forbidden_markers") or []
                            ),
                            "static_status": variant.get(
                                "static_status", "eligible_for_runtime_probe"
                            ),
                            "static_reason": variant.get("static_reason"),
                            "static_evidence": variant.get("static_evidence"),
                        },
                    }
                    candidate["static_assessment"] = static_assessment(
                        candidate, model, campaign
                    )
                    candidates.append(candidate)
    return {
        "schema_version": 2,
        "generated_at": utc_now(),
        "experiment": "glm52_fpm_modeling_v2_phase_isolated",
        "campaign_id": campaign["campaign_id"],
        "scheduler_policy": "frozen_unmodified",
        "scheduler_sha256": sha256_path(root / "scheduler/explicit_case_scheduler.py"),
        "prefill_past_kv_policy": "P=0",
        "quality_gate_policy": "accuracy hard; measurement CV recorded only",
        "case_policy": {
            "candidate_domain": "all capacity-eligible projected AIC attention cases",
            "selection": "anchor_then_halton_then_workload_maximin_without_latency_labels",
            "budget": {"prefill": 48, "decode": 48, "maximum_fraction": 0.5},
            "capacity_repair": "same-role nearest unselected geometry point; no latency labels",
            "predictor": "workload_log_latency_local_quadratic12",
            "accuracy_thresholds_pct": {"mape_lt": 10.0, "p95_ape_lt": 30.0},
        },
        "source_hashes": {
            "campaign": sha256_path(campaign_path),
            "backend_variants": sha256_path(variant_path),
            **{
                f"model:{model_id}": sha256_path(
                    root / f"config/models/{model_id}.json"
                )
                for model_id in MODEL_IDS
            },
        },
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "manifests/fpm_modeling_v2_matrix.json"
    manifest = generate(args.root.resolve())
    write_json(output, manifest)
    eligible = sum(
        item["static_assessment"]["status"] != "blocked"
        for item in manifest["candidates"]
    )
    print(
        f"matrix candidates={manifest['candidate_count']} eligible={eligible} "
        f"output={output}"
    )


if __name__ == "__main__":
    main()
