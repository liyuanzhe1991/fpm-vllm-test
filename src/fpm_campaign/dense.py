from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .cases import (
    counts,
    legal_key,
    point_key,
    required_capture_sizes,
    runtime_constraints,
)
from .util import (
    CAMPAIGN_ROOT,
    canonical_json,
    load_json,
    sha256_bytes,
    sha256_path,
    utc_now,
    write_json,
)


def _shape_from_key(key: tuple[str, int, int, int]) -> dict[str, Any]:
    phase, batch, suffix, prefix = key
    return {
        "point_type": phase,
        "batch_size": batch,
        "suffix_length": suffix,
        "prefix_length": prefix,
    }


def _base_config(
    campaign: dict[str, Any],
    model: dict[str, Any],
    constraints: dict[str, int],
    purpose: str,
    shapes: list[dict[str, Any]],
) -> dict[str, Any]:
    runtime = campaign["runtime"]
    return {
        "schema_version": 1,
        "purpose": purpose,
        "model_id": model["model_id"],
        "prefill_policy": "native_vllm_requests_p0",
        "decode_policy": "group_aware_synthetic_external_prefix",
        "warmup_repeats": int(runtime["warmup_repeats"]),
        "measured_repeats": int(runtime["measured_repeats"]),
        "runtime_constraints": constraints,
        "counts": counts(shapes),
        "required_cudagraph_capture_sizes": required_capture_sizes(
            shapes, runtime["piecewise_cudagraph"]["capture_sizes"]
        ),
        "shapes": shapes,
    }


def generate(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    campaign_path = root / "config/campaign.json"
    source_path = root / "config/source/aic_attention_dense_294.json"
    sampling_manifest_path = root / "manifests/sampling_design.json"
    campaign = load_json(campaign_path)
    source = load_json(source_path)
    sampling_manifest = load_json(sampling_manifest_path)
    model_artifacts: dict[str, Any] = {}
    material: dict[str, Any] = {
        "campaign_sha256": sha256_path(campaign_path),
        "source_sha256": sha256_path(source_path),
        "sampling_design_freeze_id": sampling_manifest["design_freeze_id"],
        "generator_sha256": sha256_path(Path(__file__)),
    }
    models = [
        load_json(path) for path in sorted((root / "config/models").glob("*.json"))
    ]
    for model in models:
        model_id = str(model["model_id"])
        constraints = runtime_constraints(campaign, model)
        legal_shapes: list[dict[str, Any]] = []
        static_cancelled: list[dict[str, Any]] = []
        seen: set[tuple[str, int, int, int]] = set()
        for shape in source.get("shapes") or []:
            key = point_key(shape)
            if key in seen:
                raise ValueError(f"duplicate source coordinate: {key}")
            seen.add(key)
            is_legal, reason = legal_key(key, constraints)
            if is_legal:
                legal_shapes.append(_shape_from_key(key))
            else:
                static_cancelled.append(
                    {"point": _shape_from_key(key), "reason": reason}
                )
        if not legal_shapes:
            raise ValueError(f"dense source produced no legal points for {model_id}")

        full = _base_config(
            campaign,
            model,
            constraints,
            f"{model_id}_aic_attention_dense_static_legal_validation",
            legal_shapes,
        )
        full["source"] = {
            "path": str(source_path.relative_to(root)),
            "sha256": sha256_path(source_path),
            "source_declared_counts": source.get("counts"),
        }
        full["static_cancelled_points"] = static_cancelled
        full_path = root / f"config/cases/{model_id}/full_static_legal.json"
        write_json(full_path, full)

        primary_artifact = sampling_manifest["artifacts"][
            f"{model_id}:anchors_halton_workload_maximin"
        ]
        primary_path = root / primary_artifact["path"]
        primary = load_json(primary_path)
        training_keys = {point_key(shape) for shape in primary["shapes"]}
        heldout_shapes = [
            shape for shape in legal_shapes if point_key(shape) not in training_keys
        ]
        heldout = _base_config(
            campaign,
            model,
            constraints,
            f"{model_id}_all_non_primary_aic_validation_coordinates",
            heldout_shapes,
        )
        heldout["selection"] = {
            "coordinate_source": "all legal AIC coordinates not selected by the frozen primary sampler",
            "latency_labels_accessed": False,
            "primary_sampler_path": str(primary_path.relative_to(root)),
            "primary_sampler_sha256": sha256_path(primary_path),
        }
        heldout_path = root / f"config/cases/{model_id}/heldout_primary.json"
        write_json(heldout_path, heldout)
        minimum = int(campaign["gates"]["minimum_heldout_per_phase"])
        pass_fail_allowed = all(
            heldout["counts"][phase] >= minimum for phase in ("prefill", "decode")
        )
        model_artifacts[model_id] = {
            "runtime_constraints": constraints,
            "full_static_legal": {
                "path": str(full_path.relative_to(root)),
                "sha256": sha256_path(full_path),
                "counts": full["counts"],
                "static_cancelled_count": len(static_cancelled),
            },
            "primary_sparse": {
                "path": str(primary_path.relative_to(root)),
                "sha256": sha256_path(primary_path),
                "counts": primary["counts"],
            },
            "heldout_primary": {
                "path": str(heldout_path.relative_to(root)),
                "sha256": sha256_path(heldout_path),
                "counts": heldout["counts"],
                "pass_fail_allowed": pass_fail_allowed,
            },
        }
        material[f"model:{model_id}"] = {
            "model_config_sha256": sha256_path(root / f"config/models/{model_id}.json"),
            "full_sha256": sha256_path(full_path),
            "primary_sha256": sha256_path(primary_path),
            "heldout_sha256": sha256_path(heldout_path),
        }

    manifest = {
        "schema_version": 2,
        "generated_at": utc_now(),
        "freeze_status": "coordinates_frozen_before_new_campaign_latency_labels",
        "freeze_id": sha256_bytes(canonical_json(material)),
        "dense_source": {
            "path": str(source_path.relative_to(root)),
            "sha256": sha256_path(source_path),
            "declared_counts": source.get("counts"),
        },
        "models": model_artifacts,
        "source_hashes": {
            **material,
            "sampling_manifest_file_sha256": sha256_path(sampling_manifest_path),
        },
    }
    write_json(root / "manifests/validation_design.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    args = parser.parse_args()
    manifest = generate(args.root)
    print(
        canonical_json(
            {"freeze_id": manifest["freeze_id"], "models": manifest["models"]}
        ).decode()
    )


if __name__ == "__main__":
    main()
