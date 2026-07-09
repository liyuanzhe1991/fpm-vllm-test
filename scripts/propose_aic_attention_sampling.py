#!/usr/bin/env python3
"""Build a GLM-5.2-family FPM shape design from AIC's vLLM DSA cases.

This tool is deliberately independent of all measured latency artifacts.  AIC's
emitted shape policy defines the finite candidate set; anchors, Halton projection,
and workload-space maximin only select members of that set.

Run with:
  uv run --no-project --with pyyaml python scripts/propose_aic_attention_sampling.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


CAMPAIGN_ROOT = Path(__file__).resolve().parents[1]
AIC_ROOT = Path(
    os.environ.get("AIC_REPO", CAMPAIGN_ROOT / "external/aiconfigurator")
).resolve()
OUTPUT_ROOT = CAMPAIGN_ROOT / "config" / "proposals"

AIC_MODEL_CASE = AIC_ROOT / "collector/cases/models/GlmMoeDsaForCausalLM_cases.yaml"
AIC_MODULE_CASE = AIC_ROOT / "collector/cases/base_ops/mla_module.yaml"
CAMPAIGN_MODELS_DIR = CAMPAIGN_ROOT / "config/models"
CAMPAIGN_CONFIG = CAMPAIGN_ROOT / "config/campaign.json"
MODEL_INVENTORY = CAMPAIGN_ROOT / "provenance/model-cache-inventory.json"

PHASE_BUDGET = {"prefill": 48, "decode": 48}
HALTON_COUNT = {"prefill": 12, "decode": 12}
HALTON_BASES = (2, 3)


Point = tuple[int, int]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_revision(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))


def source_label(path: Path) -> str:
    """Return a clone-independent provenance key for an input file."""
    resolved = path.resolve()
    if resolved.is_relative_to(AIC_ROOT):
        return str(Path("aiconfigurator") / resolved.relative_to(AIC_ROOT))
    if resolved.is_relative_to(CAMPAIGN_ROOT):
        return str(resolved.relative_to(CAMPAIGN_ROOT))
    raise ValueError(f"source is outside the repository contract: {path}")


def merged_vllm_sweep() -> dict[str, Any]:
    document = yaml.safe_load(AIC_MODULE_CASE.read_text())
    values = document["common_case_values"]
    merged = dict(values["mla_module"])
    override = values["mla_module_vllm"]
    merged.update(override)
    if "context_batch_sizes" in override or "generation_batch_sizes" in override:
        merged.pop("batch_sizes", None)
    if (
        "context_sequence_lengths" in override
        or "generation_sequence_lengths" in override
    ):
        merged.pop("sequence_lengths", None)
    return merged


def candidate_points(sweep: dict[str, Any]) -> tuple[dict[str, list[Point]], int]:
    context = sweep["context"]
    generation = sweep["generation"]
    context_exact = [
        (int(batch), int(length), int(prefix))
        for batch in sweep["context_batch_sizes"]
        for length in sweep["context_sequence_lengths"]
        if int(batch) * int(length) <= int(context["max_tokens"])
        for prefix in context["prefix_lengths"]
    ]
    # The previously agreed native-FPM policy ignores context past KV.  Project
    # AIC's P axis to P=0 and de-duplicate (B, S); do not alter AIC's B/S domain.
    prefill = sorted({(batch, length) for batch, length, _ in context_exact})
    decode = sorted(
        {
            (int(batch), int(prefix))
            for batch in sweep["generation_batch_sizes"]
            for prefix in sweep["generation_sequence_lengths"]
            if int(batch) * int(prefix) <= int(generation["max_tokens"])
        }
    )
    return {"prefill": prefill, "decode": decode}, len(context_exact)


def is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def b1_landmarks(phase: str, lengths: list[int]) -> list[int]:
    if phase == "prefill":
        # Preserve the earlier dense-at-short-length policy.  Non-power-of-two
        # AIC lengths remain available to Halton/maximin rather than anchors.
        return [
            value
            for value in lengths
            if value == min(lengths) or is_power_of_two(value)
        ]

    # Decode follows the earlier sparse landmark chain: after the minimum,
    # start at the third higher power-of-two exponent and then advance by two
    # exponents (a factor of four).  Snap only to values emitted by AIC.
    minimum, maximum = min(lengths), max(lengths)
    selected = {minimum, maximum}
    power_lengths = [value for value in lengths if is_power_of_two(value)]
    if power_lengths:
        min_exp = int(math.log2(minimum))
        for value in power_lengths:
            exponent = int(math.log2(value))
            if exponent >= min_exp + 3 and (exponent - (min_exp + 3)) % 2 == 0:
                selected.add(value)
    return sorted(selected)


def forced_anchors(
    phase: str, points: list[Point]
) -> tuple[list[Point], dict[Point, list[str]]]:
    by_batch: dict[int, list[int]] = defaultdict(list)
    for batch, length in points:
        by_batch[batch].append(length)
    batches = sorted(by_batch)
    available = set(points)
    roles: dict[Point, list[str]] = defaultdict(list)

    def add(point: Point, role: str) -> None:
        if point not in available:
            raise ValueError(f"anchor {point} is not an AIC {phase} candidate")
        if role not in roles[point]:
            roles[point].append(role)

    min_batch, max_batch = batches[0], batches[-1]
    add((min_batch, min(by_batch[min_batch])), "global_min_batch_min_length")
    add((max_batch, min(by_batch[max_batch])), "global_max_batch_min_length")
    add((min_batch, max(by_batch[min_batch])), "global_min_batch_max_length")
    add((max_batch, max(by_batch[max_batch])), "global_max_batch_max_length")

    for length in b1_landmarks(phase, sorted(by_batch[min_batch])):
        add((min_batch, length), "b1_length_landmark")

    boundary_indices = sorted(set(range(0, len(batches), 2)) | {len(batches) - 1})
    for index in boundary_indices:
        batch = batches[index]
        add((batch, min(by_batch[batch])), "lower_length_boundary")
        add((batch, max(by_batch[batch])), "upper_capacity_boundary")

    anchors = sorted(roles)
    return anchors, {point: sorted(point_roles) for point, point_roles in roles.items()}


def normalized_coordinates(
    points: list[Point],
) -> dict[Point, tuple[float, float, float]]:
    raw = {
        point: (
            math.log2(point[0]),
            math.log2(point[1]),
            math.log2(point[0] * point[1]),
        )
        for point in points
    }
    bounds = [
        (
            min(value[axis] for value in raw.values()),
            max(value[axis] for value in raw.values()),
        )
        for axis in range(3)
    ]

    def normalize(value: float, low: float, high: float) -> float:
        return 0.0 if high == low else (value - low) / (high - low)

    return {
        point: (
            normalize(value[0], *bounds[0]),
            math.sqrt(normalize(value[1], *bounds[1])),
            normalize(value[2], *bounds[2]),
        )
        for point, value in raw.items()
    }


def halton(index: int, base: int) -> float:
    value = 0.0
    fraction = 1.0 / base
    while index:
        value += fraction * (index % base)
        index //= base
        fraction /= base
    return value


def halton_selection(
    remaining: set[Point],
    coordinates: dict[Point, tuple[float, float, float]],
    count: int,
) -> tuple[list[Point], dict[Point, tuple[float, float]]]:
    selected: list[Point] = []
    targets: dict[Point, tuple[float, float]] = {}
    index = 1
    while remaining and len(selected) < count:
        target = (halton(index, HALTON_BASES[0]), halton(index, HALTON_BASES[1]))
        index += 1
        chosen = min(
            remaining,
            key=lambda point: (
                math.dist(coordinates[point][:2], target),
                point,
            ),
        )
        selected.append(chosen)
        targets[chosen] = target
        remaining.remove(chosen)
    return selected, targets


def maximin_fill(
    selected: list[Point],
    remaining: set[Point],
    coordinates: dict[Point, tuple[float, float, float]],
    target_count: int,
) -> list[Point]:
    output: list[Point] = []
    while remaining and len(selected) + len(output) < target_count:
        current = selected + output
        chosen = max(
            remaining,
            key=lambda point: (
                min(
                    math.dist(coordinates[point], coordinates[item]) for item in current
                ),
                -point[0],
                -point[1],
            ),
        )
        output.append(chosen)
        remaining.remove(chosen)
    return output


def reserve_order(
    selected: list[Point],
    remaining: set[Point],
    coordinates: dict[Point, tuple[float, float, float]],
) -> list[Point]:
    output: list[Point] = []
    while remaining:
        current = selected + output
        chosen = max(
            remaining,
            key=lambda point: (
                min(
                    math.dist(coordinates[point], coordinates[item]) for item in current
                ),
                -point[0],
                -point[1],
            ),
        )
        output.append(chosen)
        remaining.remove(chosen)
    return output


def coverage_metrics(points: list[Point], selected: list[Point]) -> dict[str, float]:
    coordinates = normalized_coordinates(points)
    distances = sorted(
        min(math.dist(coordinates[point], coordinates[item]) for item in selected)
        for point in points
    )
    return {
        "maximum_nearest_selected_distance": max(distances),
        "p95_nearest_selected_distance": distances[
            math.ceil(0.95 * len(distances)) - 1
        ],
        "mean_nearest_selected_distance": sum(distances) / len(distances),
    }


def fpm_shape(phase: str, point: Point, role: str, order: int) -> dict[str, Any]:
    batch, length = point
    return {
        "point_type": phase,
        "batch_size": batch,
        "suffix_length": length if phase == "prefill" else 1,
        "prefix_length": 0 if phase == "prefill" else length,
        "selection_role": role,
        "selection_order": order,
    }


def build_phase(phase: str, points: list[Point]) -> dict[str, Any]:
    budget = PHASE_BUDGET[phase]
    if budget > len(points) // 2:
        raise ValueError(
            f"{phase} budget {budget} exceeds half of {len(points)} AIC points"
        )

    coordinates = normalized_coordinates(points)
    anchors, anchor_roles = forced_anchors(phase, points)
    remaining = set(points) - set(anchors)
    halton_points, halton_targets = halton_selection(
        remaining, coordinates, HALTON_COUNT[phase]
    )
    maximin_points = maximin_fill(
        anchors + halton_points, remaining, coordinates, budget
    )
    selected = anchors + halton_points + maximin_points
    if len(selected) != budget or len(set(selected)) != budget:
        raise RuntimeError(f"invalid {phase} selection size")

    reserves = reserve_order(selected, set(points) - set(selected), coordinates)
    role_by_point = {
        **{point: "anchor" for point in anchors},
        **{point: "halton" for point in halton_points},
        **{point: "maximin" for point in maximin_points},
    }
    shapes = [
        fpm_shape(phase, point, role_by_point[point], index)
        for index, point in enumerate(selected)
    ]

    details = []
    for index, point in enumerate(selected):
        item: dict[str, Any] = {
            "coordinate": list(point),
            "selection_order": index,
            "selection_role": role_by_point[point],
        }
        if point in anchor_roles:
            item["anchor_roles"] = anchor_roles[point]
        if point in halton_targets:
            item["halton_target"] = list(halton_targets[point])
        details.append(item)

    return {
        "candidate_count": len(points),
        "budget": budget,
        "selected_fraction": budget / len(points),
        "counts_by_role": {
            "anchor": len(anchors),
            "halton": len(halton_points),
            "maximin": len(maximin_points),
        },
        "coverage": coverage_metrics(points, selected),
        "selection": details,
        "shapes": shapes,
        "reserve_maximin_order": [list(point) for point in reserves],
    }


def candidate_shape(phase: str, point: Point) -> dict[str, int | str]:
    batch, length = point
    return {
        "point_type": phase,
        "batch_size": batch,
        "suffix_length": length if phase == "prefill" else 1,
        "prefix_length": 0 if phase == "prefill" else length,
    }


def point_key(shape: dict[str, Any]) -> tuple[str, int, int, int]:
    return (
        str(shape["point_type"]),
        int(shape["batch_size"]),
        int(shape["suffix_length"]),
        int(shape["prefix_length"]),
    )


def run_shape(shape: dict[str, Any]) -> dict[str, int | str]:
    phase, batch, suffix, prefix = point_key(shape)
    return {
        "point_type": phase,
        "batch_size": batch,
        "suffix_length": suffix,
        "prefix_length": prefix,
    }


def make_case_config(
    *,
    purpose: str,
    shapes: list[dict[str, Any]],
    campaign: dict[str, Any],
    model: dict[str, Any],
    source: dict[str, Any],
    domain_max_input_tokens: int,
    domain_max_decode_prefix: int,
) -> dict[str, Any]:
    runtime = campaign["runtime"]
    capture = runtime["piecewise_cudagraph"]
    capture_limit = int(capture["max_capture_size"])
    clean_shapes = [run_shape(shape) for shape in shapes]
    forward_sizes = {
        int(shape["batch_size"])
        * (int(shape["suffix_length"]) if shape["point_type"] == "prefill" else 1)
        for shape in clean_shapes
    }
    capture_sizes = {
        int(value) for value in capture["capture_sizes"] if int(value) <= capture_limit
    }
    capture_sizes.update(value for value in forward_sizes if value <= capture_limit)
    eager_sizes = sorted(value for value in forward_sizes if value > capture_limit)
    counts = {
        "prefill": sum(shape["point_type"] == "prefill" for shape in clean_shapes),
        "decode": sum(shape["point_type"] == "decode" for shape in clean_shapes),
        "total": len(clean_shapes),
    }
    case_output_tokens = int(runtime["case_output_tokens"])
    required_max_model_len = domain_max_input_tokens + case_output_tokens
    model_capability = int(model["max_position_embeddings"])
    if required_max_model_len > model_capability:
        raise ValueError(
            f"AIC domain requires max_model_len={required_max_model_len}, "
            f"but {model['model_id']} supports only {model_capability}"
        )
    return {
        "schema_version": 1,
        "purpose": purpose,
        "model_id": model["model_id"],
        "prefill_policy": "native_vllm_requests_p0_projected_from_AIC_context",
        "decode_policy": "group_aware_synthetic_external_prefix_from_AIC_generation",
        "allow_runtime_capacity_filter": True,
        "warmup_repeats": int(runtime["warmup_repeats"]),
        "measured_repeats": int(runtime["measured_repeats"]),
        "runtime_length_derivation": {
            "policy": runtime["max_model_len_policy"],
            "max_aic_input_tokens_per_request": domain_max_input_tokens,
            "case_output_tokens": case_output_tokens,
            "derived_max_model_len": required_max_model_len,
            "model_capability_max_position_embeddings": model_capability,
        },
        "runtime_constraints": {
            "max_batch_size": int(runtime["max_batch_size"]),
            "max_fresh_tokens_per_forward": int(
                runtime["max_fresh_tokens_per_forward"]
            ),
            "max_total_logical_tokens": int(runtime["max_total_logical_tokens"]),
            "max_model_len": required_max_model_len,
            "max_decode_prefix_length": domain_max_decode_prefix,
            "scheduler_block_size": int(model["runtime_block_size"]),
        },
        "counts": counts,
        "cudagraph_capture_limit": capture_limit,
        "required_cudagraph_capture_sizes": sorted(capture_sizes),
        "eager_forward_token_counts": eager_sizes,
        "source": source,
        "shapes": clean_shapes,
    }


def main() -> None:
    sweep = merged_vllm_sweep()
    candidates, context_exact_count = candidate_points(sweep)
    model_case = yaml.safe_load(AIC_MODEL_CASE.read_text())
    campaign_models = [
        json.loads(path.read_text())
        for path in sorted(CAMPAIGN_MODELS_DIR.glob("*.json"))
    ]
    if not campaign_models:
        raise ValueError("campaign has no model configs")
    mapping_models = [
        model for model in campaign_models if not model.get("aic_case_source_model_id")
    ]
    campaign = json.loads(CAMPAIGN_CONFIG.read_text())
    aic_model_paths = list(model_case["model_paths"])
    inventory = json.loads(MODEL_INVENTORY.read_text())
    attention_contract_keys = [
        "architectures",
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "index_head_dim",
        "index_n_heads",
        "index_topk",
        "n_routed_experts",
        "num_experts_per_tok",
        "first_k_dense_replace",
        "moe_layer_freq",
    ]
    source_files = {
        source_label(AIC_MODEL_CASE): sha256(AIC_MODEL_CASE),
        source_label(AIC_MODULE_CASE): sha256(AIC_MODULE_CASE),
        source_label(MODEL_INVENTORY): sha256(MODEL_INVENTORY),
    }
    for campaign_model in campaign_models:
        campaign_model_path = CAMPAIGN_MODELS_DIR / f"{campaign_model['model_id']}.json"
        source_files[source_label(campaign_model_path)] = sha256(campaign_model_path)
    model_mappings = {}
    for campaign_model in mapping_models:
        aic_model_path = campaign_model["aic_model_path"]
        if aic_model_path not in aic_model_paths:
            raise ValueError(f"AIC model case does not include {aic_model_path}")
        if model_case["architecture"] != campaign_model["aic_case_architecture"]:
            raise ValueError(
                f"campaign/AIC architecture mismatch for {campaign_model['model_id']}"
            )
        aic_model_config_path = (
            AIC_ROOT
            / "src/aiconfigurator/model_configs"
            / f"{aic_model_path.replace('/', '--')}_config.json"
        )
        aic_model_config = json.loads(aic_model_config_path.read_text())
        inventory_matches = [
            item
            for item in inventory["models"]
            if (
                item["model_dir"] == campaign_model["model_path"]
                or (
                    item.get("config_sha256")
                    == campaign_model["checkpoint_config_sha256"]
                    and int(item.get("tree_bytes", -1))
                    == int(campaign_model["checkpoint_bytes"])
                )
            )
        ]
        observed_matches = [item["config"] for item in inventory_matches]
        if len(observed_matches) != 1:
            raise ValueError(
                "inventory does not uniquely resolve "
                f"{campaign_model['model_path']} by path or checkpoint identity"
            )
        observed_config = observed_matches[0]
        mismatches = {
            key: {
                "aic": aic_model_config.get(key),
                "observed": observed_config.get(key),
            }
            for key in attention_contract_keys
            if aic_model_config.get(key) != observed_config.get(key)
        }
        if mismatches:
            raise ValueError(
                f"AIC/observed attention contract mismatch for "
                f"{campaign_model['model_id']}: {mismatches}"
            )
        source_files[source_label(aic_model_config_path)] = sha256(
            aic_model_config_path
        )
        model_mappings[campaign_model["model_id"]] = {
            "served_model": campaign_model["served_model_name"],
            "aic_model": aic_model_path,
            "weight_precision": campaign_model["weight_precision"],
            "mapping_status": "exact_aic_model_path_and_attention_contract_match",
            "inventory_match": {
                "policy": "model_path_or_unique_config_sha256_and_tree_bytes",
                "observed_model_dir": inventory_matches[0]["model_dir"],
                "config_sha256": inventory_matches[0]["config_sha256"],
                "tree_bytes": inventory_matches[0]["tree_bytes"],
            },
            "attention_contract_mismatches": mismatches,
        }

    source = {
        "aic_revision": git_revision(AIC_ROOT),
        "architecture": model_case["architecture"],
        "aic_model_paths": aic_model_paths,
        "mapping_status": "all_model_paths_and_attention_contracts_match",
        "model_mappings": model_mappings,
        "attention_contract_keys": attention_contract_keys,
        "files": source_files,
        "aic_entrypoints": {
            "prefill": "vllm.collect_mla_module.get_dsa_context_module_test_cases",
            "decode": "vllm.collect_mla_module.get_dsa_generation_module_test_cases",
        },
    }

    candidate_document = {
        "schema_version": 1,
        "design_status": "provisional_no_latency_access",
        "source": source,
        "projection": {
            "prefill": "AIC context (B,S,P) -> native FPM (B,S,P=0), de-duplicated over AIC P",
            "decode": "AIC generation (B,KV) -> FPM (B,S=1,P=KV)",
        },
        "counts": {
            "aic_context_exact_with_prefix": context_exact_count,
            "prefill_projected": len(candidates["prefill"]),
            "decode": len(candidates["decode"]),
            "total": sum(len(value) for value in candidates.values()),
        },
        "shapes": [
            candidate_shape(phase, point)
            for phase in ("prefill", "decode")
            for point in candidates[phase]
        ],
    }
    candidate_path = (
        OUTPUT_ROOT
        / f"glm52_aic_vllm_dsa_candidates_{candidate_document['counts']['total']}.json"
    )
    write_json(candidate_path, candidate_document)

    phase_designs = {
        phase: build_phase(phase, candidates[phase]) for phase in ("prefill", "decode")
    }
    selected_shapes = [
        shape
        for phase in ("prefill", "decode")
        for shape in phase_designs[phase]["shapes"]
    ]
    selection_document = {
        "schema_version": 1,
        "design_status": "provisional_frozen_before_latency_access",
        "source": source,
        "candidate_source": {
            "path": str(candidate_path.relative_to(CAMPAIGN_ROOT)),
            "sha256": sha256(candidate_path),
        },
        "method": "aic_candidates_then_anchors_then_halton_then_workload_maximin",
        "latency_labels_used": False,
        "budget": {
            "prefill": PHASE_BUDGET["prefill"],
            "decode": PHASE_BUDGET["decode"],
            "total": sum(PHASE_BUDGET.values()),
            "candidate_total": sum(len(value) for value in candidates.values()),
            "maximum_allowed_total": sum(len(value) for value in candidates.values())
            // 2,
        },
        "coordinate": [
            "normalized_log_batch",
            "sqrt_normalized_log_length",
            "normalized_log_batch_times_length",
        ],
        "phases": phase_designs,
        "replacement_policy": {
            "target": "preserve the requested successful measurement budget",
            "candidate_constraint": "replacement must be an unselected point from the same AIC candidate set",
            "anchor": "same boundary role, nearest legal unselected point, then best global coverage",
            "halton": "next-nearest legal unselected point to the original Halton target",
            "maximin": "next item after recomputing maximin from surviving selected points",
            "transient_infrastructure_failure": "retry the same point before replacement",
            "deterministic_failure": "record reason and replace until budget is met or candidates are exhausted",
        },
        "shapes": selected_shapes,
    }
    selection_path = OUTPUT_ROOT / (
        f"glm52_aic_vllm_dsa_anchor_halton_maximin_{selection_document['budget']['total']}.json"
    )
    write_json(selection_path, selection_document)

    selected_keys = {point_key(shape) for shape in selected_shapes}
    all_shapes = candidate_document["shapes"]
    heldout_shapes = [
        shape for shape in all_shapes if point_key(shape) not in selected_keys
    ]
    candidate_keys = {point_key(shape) for shape in all_shapes}
    probe_keys = {
        ("prefill", 1, 1, 0),
        ("prefill", 256, 1, 0),
        ("prefill", 1, 32768, 0),
        ("prefill", 4, 32768, 0),
        ("prefill", 256, 512, 0),
        ("decode", 1, 1, 2),
        ("decode", 1024, 1, 2),
        ("decode", 1, 1, 131072),
        ("decode", 256, 1, 131072),
        ("decode", 1024, 1, 32768),
    }
    if not probe_keys <= candidate_keys:
        raise ValueError(
            f"probe points missing from AIC candidates: {probe_keys - candidate_keys}"
        )
    probe_shapes = [shape for shape in all_shapes if point_key(shape) in probe_keys]

    case_source = {
        "candidate_path": str(candidate_path.relative_to(CAMPAIGN_ROOT)),
        "candidate_sha256": sha256(candidate_path),
        "selection_path": str(selection_path.relative_to(CAMPAIGN_ROOT)),
        "selection_sha256": sha256(selection_path),
        "latency_labels_used": False,
    }
    domain_max_input_tokens = max(
        int(shape["prefix_length"]) + int(shape["suffix_length"])
        for shape in all_shapes
    )
    domain_max_decode_prefix = max(
        int(shape["prefix_length"])
        for shape in all_shapes
        if shape["point_type"] == "decode"
    )
    model_designs = {}
    validation_models = {}
    artifacts = {}
    validation_material = {"candidate_sha256": sha256(candidate_path)}
    run_case_files = {}
    for campaign_model in campaign_models:
        model_id = campaign_model["model_id"]
        case_dir = CAMPAIGN_ROOT / "config/cases" / model_id
        common = {
            "campaign": campaign,
            "model": campaign_model,
            "source": case_source,
            "domain_max_input_tokens": domain_max_input_tokens,
            "domain_max_decode_prefix": domain_max_decode_prefix,
        }
        cases = {
            "probe_10.json": make_case_config(
                purpose=f"{model_id}_AIC_vllm_DSA_capacity_extremes_probe_10",
                shapes=probe_shapes,
                **common,
            ),
            "anchors_halton_workload_maximin_96.json": make_case_config(
                purpose=f"{model_id}_AIC_vllm_DSA_sparse_anchor_halton_maximin_96",
                shapes=selected_shapes,
                **common,
            ),
            "heldout_primary.json": make_case_config(
                purpose=f"{model_id}_AIC_vllm_DSA_independent_heldout_210",
                shapes=heldout_shapes,
                **common,
            ),
            "full_static_legal.json": make_case_config(
                purpose=f"{model_id}_AIC_vllm_DSA_full_candidate_306",
                shapes=all_shapes,
                **common,
            ),
        }
        for name, value in cases.items():
            path = case_dir / name
            write_json(path, value)
            artifacts[f"{model_id}:{name}"] = {
                "path": str(path.relative_to(CAMPAIGN_ROOT)),
                "sha256": sha256(path),
                "counts": value["counts"],
            }
        primary = artifacts[f"{model_id}:anchors_halton_workload_maximin_96.json"]
        heldout = artifacts[f"{model_id}:heldout_primary.json"]
        full = artifacts[f"{model_id}:full_static_legal.json"]
        model_designs[model_id] = {
            "legal_point_count": len(all_shapes),
            "candidate_count": len(all_shapes),
            "maximum_budget": len(all_shapes) // 2,
            "selected_budget": len(selected_shapes),
            "heldout_count": len(heldout_shapes),
            "selected_fraction": len(selected_shapes) / len(all_shapes),
            "shared_geometry_id": sha256(selection_path),
            "runtime_length": {
                "max_aic_input_tokens_per_request": domain_max_input_tokens,
                "case_output_tokens": int(campaign["runtime"]["case_output_tokens"]),
                "derived_max_model_len": cases["full_static_legal.json"][
                    "runtime_constraints"
                ]["max_model_len"],
                "model_capability_max_position_embeddings": campaign_model[
                    "max_position_embeddings"
                ],
            },
            "phases": {
                phase: {
                    "legal_points": phase_designs[phase]["candidate_count"],
                    "selected_count": phase_designs[phase]["budget"],
                    "forced_anchor_count": phase_designs[phase]["counts_by_role"][
                        "anchor"
                    ],
                    "primary_coverage": phase_designs[phase]["coverage"],
                }
                for phase in ("prefill", "decode")
            },
            "phase_designs": phase_designs,
            "comparison_union": {
                "status": "within_half_budget_cap",
                "path": primary["path"],
                "point_count": len(selected_shapes),
            },
        }
        validation_models[model_id] = {
            "full_static_legal": full,
            "primary_sparse": primary,
            "heldout_primary": {
                **heldout,
                "pass_fail_allowed": all(
                    cases["heldout_primary.json"]["counts"][phase]
                    >= int(campaign["gates"]["minimum_heldout_per_phase"])
                    for phase in ("prefill", "decode")
                ),
            },
        }
        validation_material[f"{model_id}:primary_sha256"] = primary["sha256"]
        validation_material[f"{model_id}:heldout_sha256"] = heldout["sha256"]
        validation_material[f"{model_id}:full_sha256"] = full["sha256"]
        run_case_files[model_id] = {
            name: value["counts"] for name, value in cases.items()
        }

    sampling_manifest = {
        "schema_version": 3,
        "design_status": "frozen_before_latency_access",
        "design_freeze_id": sha256(selection_path),
        "source": {
            "path": str(candidate_path.relative_to(CAMPAIGN_ROOT)),
            "sha256": sha256(candidate_path),
            **source,
        },
        "validation_data_access": {
            "coordinate_grid": "target-model AIC emitted coordinates used",
            "latency_labels": "none",
            "prior_model_latency": "none",
        },
        "models": model_designs,
        "artifacts": artifacts,
    }
    write_json(CAMPAIGN_ROOT / "manifests/sampling_design.json", sampling_manifest)

    validation_manifest = {
        "schema_version": 3,
        "freeze_status": "coordinates_frozen_before_latency_access",
        "freeze_id": hashlib.sha256(canonical_json(validation_material)).hexdigest(),
        "dense_source": sampling_manifest["source"],
        "models": validation_models,
        "source_hashes": validation_material,
    }
    write_json(CAMPAIGN_ROOT / "manifests/validation_design.json", validation_manifest)

    print(
        json.dumps(
            {
                "candidate_path": str(candidate_path),
                "selection_path": str(selection_path),
                "candidate_counts": candidate_document["counts"],
                "budget": selection_document["budget"],
                "phase_summary": {
                    phase: {
                        "counts_by_role": phase_designs[phase]["counts_by_role"],
                        "coverage": phase_designs[phase]["coverage"],
                    }
                    for phase in phase_designs
                },
                "runtime_length": {
                    "max_aic_input_tokens_per_request": domain_max_input_tokens,
                    "case_output_tokens": int(
                        campaign["runtime"]["case_output_tokens"]
                    ),
                    "derived_max_model_len": domain_max_input_tokens
                    + int(campaign["runtime"]["case_output_tokens"]),
                },
                "run_case_files": run_case_files,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
