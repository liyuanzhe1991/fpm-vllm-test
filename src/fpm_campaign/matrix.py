from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


def _candidate(
    model: dict[str, Any],
    mode: str,
    world: int,
    tp: int,
    pp: int,
    dp: int,
    ep: bool,
    variant: dict[str, Any],
) -> dict[str, Any]:
    candidate_id = (
        f"{model['model_id']}__{mode}__w{world}__tp{tp}_pp{pp}_dp{dp}_ep{int(ep)}"
        f"__be_{variant['id']}"
    )
    return {
        "candidate_id": candidate_id,
        "model_id": model["model_id"],
        "mode": mode,
        "world_size": world,
        "tensor_parallel_size": tp,
        "pipeline_parallel_size": pp,
        "data_parallel_size": dp,
        "expert_parallel_enabled": ep,
        "nodes": 1 if world <= 8 else 2,
        "gpus_per_node": world if world <= 8 else 8,
        "backend_variant": {
            "id": variant["id"],
            "axis": variant["axis"],
            "runtime_args": list(variant.get("runtime_args") or []),
            "expected_markers": list(variant.get("expected_markers") or []),
            "forbidden_markers": list(variant.get("forbidden_markers") or []),
            "static_status": variant.get("static_status", "eligible_for_runtime_probe"),
            "static_reason": variant.get("static_reason"),
            "static_evidence": variant.get("static_evidence"),
        },
    }


def static_assessment(
    candidate: dict[str, Any], model: dict[str, Any], campaign: dict[str, Any]
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[str] = []
    world = int(candidate["world_size"])
    tp = int(candidate["tensor_parallel_size"])
    pp = int(candidate["pipeline_parallel_size"])
    dp = int(candidate["data_parallel_size"])
    variant = candidate["backend_variant"]
    if variant["static_status"] != "eligible_for_runtime_probe":
        reasons.append(
            f"backend_variant_{variant['static_status']}:"
            f"{variant.get('static_reason') or 'no additional reason recorded'}"
        )
    if tp * pp * dp != world:
        reasons.append("tp_times_pp_times_dp_must_equal_world_size")
    if int(model["num_attention_heads"]) % tp:
        reasons.append("attention_heads_not_divisible_by_tp")
    if candidate["expert_parallel_enabled"]:
        ep_size = tp * dp
        if int(model["num_experts"]) % ep_size:
            reasons.append("experts_not_divisible_by_effective_ep_size")
    checkpoint_bytes = model.get("checkpoint_bytes")
    layout = model.get("tensor_layout") or {}
    memory = campaign["cluster"]["gpu_memory_bytes"]
    usable = memory * campaign["gates"]["static_device_memory_fraction"]
    lower_bound = None
    components = None
    if checkpoint_bytes is None:
        reasons.append("checkpoint_inventory_unresolved")
    else:
        tensor_bytes = int(layout.get("tensor_data_bytes", checkpoint_bytes))
        routed_expert_bytes = int(layout.get("routed_expert_tensor_bytes", 0))
        other_bytes = int(
            layout.get("other_tensor_bytes", tensor_bytes - routed_expert_bytes)
        )
        if routed_expert_bytes + other_bytes != tensor_bytes:
            reasons.append("tensor_layout_bytes_do_not_partition_total")
        expert_divisor = tp * pp * (dp if candidate["expert_parallel_enabled"] else 1)
        other_divisor = tp * pp
        components = {
            "tensor_data_bytes": tensor_bytes,
            "routed_expert_tensor_bytes": routed_expert_bytes,
            "other_tensor_bytes": other_bytes,
            "routed_expert_divisor": expert_divisor,
            "other_tensor_divisor": other_divisor,
            "routed_expert_bytes_per_gpu": int(routed_expert_bytes / expert_divisor),
            "other_tensor_bytes_per_gpu": int(other_bytes / other_divisor),
            "layout_evidence": layout.get("evidence"),
        }
        # With vLLM expert parallel enabled, routed experts are divided across
        # TP x attention-DP ranks inside each PP stage. Other tensors remain TP
        # and PP partitioned. This is a tensor-residency lower bound, not a peak
        # allocation prediction; every static pass still requires model-load
        # and KV-capacity probes.
        lower_bound = routed_expert_bytes / expert_divisor + other_bytes / other_divisor
        if lower_bound > usable:
            reasons.append(
                "expert_aware_tensor_bytes_per_gpu_exceed_static_usable_memory"
            )
        elif lower_bound > usable * 0.80:
            warnings.append(
                "tensor_residency_lower_bound_leaves_less_than_20pct_for_kv_and_runtime"
            )
    return {
        "status": "blocked" if reasons else "eligible_for_runtime_preflight",
        "blocking_reasons": reasons,
        "warnings": warnings,
        "checkpoint_lower_bound_bytes_per_gpu": None
        if lower_bound is None
        else int(lower_bound),
        "tensor_residency_components": components,
        "static_usable_gpu_bytes": int(usable),
        "note": "expert-aware tensor residency is a static lower-bound gate, not a peak-memory prediction; model-load and KV-capacity probes remain mandatory",
    }


def generate_matrix(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    campaign_path = root / "config/campaign.json"
    campaign = load_json(campaign_path)
    models = [
        load_json(path) for path in sorted((root / "config/models").glob("*.json"))
    ]
    variant_path = root / campaign["matrix"]["backend_variants_path"]
    variant_config = load_json(variant_path)
    if variant_config.get("schema_version") != 1:
        raise ValueError("unsupported backend variant schema")
    variants = variant_config.get("variants") or []
    if not variants or len({item["id"] for item in variants}) != len(variants):
        raise ValueError("backend variants must be non-empty and uniquely named")
    world_sizes = [int(value) for value in campaign["matrix"]["world_sizes"]]
    candidates: list[dict[str, Any]] = []
    for model, world, mode in itertools.product(
        models, world_sizes, campaign["matrix"]["core_modes"]
    ):
        applicable = [
            item
            for item in variants
            if mode in item["applicable_modes"]
            and model["weight_precision"]
            in item.get("applicable_precisions", [model["weight_precision"]])
        ]
        for variant in applicable:
            if mode == "tp":
                item = _candidate(model, mode, world, world, 1, 1, False, variant)
            elif mode == "tep":
                item = _candidate(model, mode, world, world, 1, 1, True, variant)
            elif mode == "dep":
                item = _candidate(model, mode, world, 1, 1, world, True, variant)
            else:
                raise ValueError(f"unsupported mode: {mode}")
            item["static_assessment"] = static_assessment(item, model, campaign)
            candidates.append(item)

    pp_decisions = []
    for model, world in itertools.product(models, world_sizes):
        alternatives = []
        selected = []
        for pp in campaign["matrix"]["pp_preference"]:
            if pp > world or world % pp:
                continue
            for variant in [
                item
                for item in variants
                if "pp" in item["applicable_modes"]
                and model["weight_precision"]
                in item.get("applicable_precisions", [model["weight_precision"]])
            ]:
                item = _candidate(
                    model, "pp", world, world // pp, pp, 1, False, variant
                )
                item["static_assessment"] = static_assessment(item, model, campaign)
                alternatives.append(
                    {
                        "pipeline_parallel_size": pp,
                        "tensor_parallel_size": world // pp,
                        "backend_variant": variant["id"],
                        "assessment": item["static_assessment"],
                    }
                )
                if item["static_assessment"]["status"] != "blocked":
                    selected.append(item)
            if selected:
                break
        candidates.extend(selected)
        pp_decisions.append(
            {
                "model_id": model["model_id"],
                "world_size": world,
                "selected_candidate_ids": [item["candidate_id"] for item in selected],
                "alternatives_in_preference_order": alternatives,
            }
        )

    manifest = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "campaign_id": campaign["campaign_id"],
        "source_hashes": {
            "campaign": sha256_path(campaign_path),
            "memory_preflight_contract": sha256_path(
                root / "config/memory_preflight_contract.json"
            ),
            "backend_variants": sha256_path(variant_path),
            **{
                f"model:{model['model_id']}": sha256_path(
                    root / f"config/models/{model['model_id']}.json"
                )
                for model in models
            },
        },
        "candidate_count": len(candidates),
        "core_candidate_count": sum(item["mode"] != "pp" for item in candidates),
        "candidates": candidates,
        "pp_selection": pp_decisions,
        "interpretation": {
            "static_block_is_deterministic": True,
            "static_pass_is_not_runtime_support": True,
            "runtime_gates": [
                "shared_model_inventory",
                "cluster_capacity",
                "model_load",
                "kv_capacity",
                "eight_case_probe",
            ],
        },
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "manifests/matrix.json"
    manifest = generate_matrix(args.root)
    write_json(output, manifest)
    blocked = sum(
        c["static_assessment"]["status"] == "blocked" for c in manifest["candidates"]
    )
    print(
        f"matrix candidates={manifest['candidate_count']} blocked={blocked} output={output}"
    )


if __name__ == "__main__":
    main()
