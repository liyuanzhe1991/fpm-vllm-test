from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from .cases import counts, point_key
from .util import CAMPAIGN_ROOT, sha256_path, write_json
from .validation import validate_config


def phase_case(
    base: dict[str, Any],
    *,
    phase: str,
    shapes: list[dict[str, Any]],
    envelope_shapes: list[dict[str, Any]] | None = None,
    purpose: str,
    source: dict[str, Any],
    allow_runtime_capacity_filter: bool,
    engine_prewarm_shapes: list[dict[str, Any]] | None = None,
    engine_prewarm_repeats: int = 0,
) -> dict[str, Any]:
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"unsupported phase: {phase}")
    if not shapes or any(shape["point_type"] != phase for shape in shapes):
        raise ValueError(f"{phase} case must contain only nonempty {phase} shapes")
    value = copy.deepcopy(base)
    value["purpose"] = purpose
    value["source"] = source
    value["allow_runtime_capacity_filter"] = allow_runtime_capacity_filter
    if engine_prewarm_shapes:
        if phase != "prefill":
            raise ValueError("engine prewarm currently supports prefill only")
        value["engine_prewarm_shapes"] = copy.deepcopy(engine_prewarm_shapes)
        value["engine_prewarm_repeats"] = int(engine_prewarm_repeats)
    else:
        value.pop("engine_prewarm_shapes", None)
        value.pop("engine_prewarm_repeats", None)
    value["shapes"] = copy.deepcopy(shapes)
    value["counts"] = counts(shapes)
    envelope = envelope_shapes or shapes
    if any(shape["point_type"] != phase for shape in envelope):
        raise ValueError(f"{phase} engine envelope contains another phase")
    max_forward_tokens = max(
        int(shape["batch_size"]) * int(shape["suffix_length"]) for shape in envelope
    )
    max_sequences = max(int(shape["batch_size"]) for shape in envelope)
    value["engine_envelope"] = {
        "phase_scope": f"{phase}_only",
        "max_num_batched_tokens": max_forward_tokens,
        "max_num_seqs": max_sequences,
        "derived_from_case_shapes": envelope_shapes is None,
        "derived_from_complete_phase_domain": envelope_shapes is not None,
        "complete_phase_domain_shape_count": len(envelope),
        "derivation": (
            "max(B*S) scheduled fresh tokens and max(B) sequences over this "
            "frozen case list"
        ),
    }
    capture_limit = int(value["cudagraph_capture_limit"])
    forward_sizes = {
        int(shape["batch_size"]) * int(shape["suffix_length"])
        for shape in [*envelope, *(engine_prewarm_shapes or [])]
    }
    value["required_cudagraph_capture_sizes"] = sorted(
        size for size in forward_sizes if size <= capture_limit
    )
    value["eager_forward_token_counts"] = sorted(
        {
            int(shape["batch_size"]) * int(shape["suffix_length"])
            for shape in shapes
            if int(shape["batch_size"]) * int(shape["suffix_length"]) > capture_limit
        }
    )
    validate_config(value)
    return value


def build_phase_cases(
    root: Path,
    *,
    model_id: str,
    phase: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Build phase-isolated cases without changing the frozen scheduler.

    Probe cases measure only a few representative forwards, but their Engine
    envelope and explicit CUDA Graph bucket list are derived from the complete
    phase domain.  Capacity observed by the probe therefore matches the later
    sparse/full collection Engine instead of the smaller smoke shape list.
    """

    if phase not in {"prefill", "decode"}:
        raise ValueError(f"unsupported phase: {phase}")
    model = json.loads((root / f"config/models/{model_id}.json").read_text())
    source_model_id = model.get("aic_case_source_model_id", model_id)
    full_path = root / f"config/cases/{source_model_id}/full_static_legal.json"
    sparse_path = (
        root / f"config/cases/{source_model_id}/anchors_halton_workload_maximin_96.json"
    )
    full = json.loads(full_path.read_text())
    sparse = json.loads(sparse_path.read_text())
    phase_base = copy.deepcopy(full)
    phase_base["model_id"] = model_id
    full_shapes = [shape for shape in full["shapes"] if shape["point_type"] == phase]
    sparse_shapes = [
        shape for shape in sparse["shapes"] if shape["point_type"] == phase
    ]
    if not full_shapes or not sparse_shapes:
        raise ValueError(f"missing {model_id} {phase} shapes")

    ordered_sparse = sorted(
        sparse_shapes,
        key=lambda shape: (
            int(shape["batch_size"]),
            int(shape["suffix_length"]),
            int(shape["prefix_length"]),
        ),
    )
    probe_indices = sorted({0, len(ordered_sparse) // 2, len(ordered_sparse) - 1})
    probe_shapes = [ordered_sparse[index] for index in probe_indices]

    if phase == "decode":
        by_batch: dict[int, dict[str, Any]] = {}
        for shape in sorted(
            full_shapes,
            key=lambda item: (int(item["prefix_length"]), int(item["batch_size"])),
        ):
            by_batch.setdefault(int(shape["batch_size"]), shape)
        capacity_probe_shapes = [by_batch[batch] for batch in sorted(by_batch)]
    else:
        capacity_probe_shapes = probe_shapes

    source = {
        "experiment": "glm52_fpm_modeling_v2_phase_isolated",
        "latency_labels_used": False,
        "prefill_past_kv_policy": "P=0",
        "full_aic_source": str(full_path.relative_to(root)),
        "full_aic_sha256": sha256_path(full_path),
        "sparse_design_source": str(sparse_path.relative_to(root)),
        "sparse_design_sha256": sha256_path(sparse_path),
    }
    values = {
        "full": phase_case(
            phase_base,
            phase=phase,
            shapes=full_shapes,
            purpose=f"{model_id}_aic_{phase}_only_full_{len(full_shapes)}",
            source={**source, "role": "capacity_domain_and_complete_validation"},
            allow_runtime_capacity_filter=True,
        ),
        "sparse": phase_case(
            phase_base,
            phase=phase,
            shapes=sparse_shapes,
            envelope_shapes=full_shapes,
            purpose=f"{model_id}_aic_{phase}_only_sparse_{len(sparse_shapes)}",
            source={**source, "role": "pre_capacity_sparse_design"},
            allow_runtime_capacity_filter=True,
        ),
        "probe": phase_case(
            phase_base,
            phase=phase,
            shapes=probe_shapes,
            envelope_shapes=full_shapes,
            purpose=f"{model_id}_aic_{phase}_only_probe_{len(probe_shapes)}",
            source={**source, "role": "backend_and_forward_gate"},
            allow_runtime_capacity_filter=False,
        ),
        "capacity_probe": phase_case(
            phase_base,
            phase=phase,
            shapes=capacity_probe_shapes,
            envelope_shapes=full_shapes,
            purpose=(
                f"{model_id}_aic_{phase}_only_capacity_probe_"
                f"{len(capacity_probe_shapes)}"
            ),
            source={
                **source,
                "role": "capacity_gate_with_complete_collection_engine_envelope",
            },
            allow_runtime_capacity_filter=False,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, value in values.items():
        path = output_dir / f"{phase}_only_{name}_{value['counts']['total']}.json"
        write_json(path, value)
        paths[name] = {
            "path": str(path.relative_to(root)),
            "sha256": sha256_path(path),
            "counts": value["counts"],
            "engine_envelope": value["engine_envelope"],
            "required_cudagraph_capture_sizes": value[
                "required_cudagraph_capture_sizes"
            ],
        }
    manifest = {
        "schema_version": 1,
        "experiment": "glm52_fpm_modeling_v2_phase_isolated",
        "model_id": model_id,
        "phase": phase,
        "scheduler_modified": False,
        "latency_labels_used": False,
        "cases": paths,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_decode_cases(root: Path, output_dir: Path) -> dict[str, Any]:
    model_id = "glm52_nvfp4"
    full_path = root / f"config/cases/{model_id}/full_static_legal.json"
    sparse_path = (
        root / f"config/cases/{model_id}/anchors_halton_workload_maximin_96.json"
    )
    full = json.loads(full_path.read_text())
    sparse = json.loads(sparse_path.read_text())
    full_shapes = [shape for shape in full["shapes"] if shape["point_type"] == "decode"]
    sparse_shapes = [
        shape for shape in sparse["shapes"] if shape["point_type"] == "decode"
    ]
    full_by_key = {point_key(shape): shape for shape in full_shapes}
    sparse_by_key = {point_key(shape): shape for shape in sparse_shapes}
    probe_keys = [
        ("decode", 1, 1, 2),
        ("decode", 16, 1, 32),
        ("decode", 1024, 1, 2),
    ]
    missing = [key for key in probe_keys if key not in sparse_by_key]
    if missing:
        raise ValueError(f"decode probe anchors absent from sparse design: {missing}")
    probe_shapes = [sparse_by_key[key] for key in probe_keys]
    # Capacity must be measured with the same CUDAGraph bucket set used by the
    # sparse and held-out collections.  A three-point smoke probe only creates
    # three graph sizes and can therefore overestimate the remaining KV cache.
    capacity_probe_keys = [
        ("decode", batch, 1, 2)
        for batch in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    ]
    missing_capacity = [key for key in capacity_probe_keys if key not in full_by_key]
    if missing_capacity:
        raise ValueError(
            f"decode capacity-probe buckets absent from AIC domain: {missing_capacity}"
        )
    capacity_probe_shapes = [full_by_key[key] for key in capacity_probe_keys]
    source = {
        "phase_specific_experiment": "glm52_nvfp4_decode_only_dep4_vs_tp2pp2",
        "latency_labels_used": False,
        "full_aic_source": str(full_path.relative_to(root)),
        "full_aic_sha256": sha256_path(full_path),
        "sparse_design_source": str(sparse_path.relative_to(root)),
        "sparse_design_sha256": sha256_path(sparse_path),
    }
    values = {
        "full": phase_case(
            full,
            phase="decode",
            shapes=full_shapes,
            purpose="glm52_nvfp4_aic_decode_only_full_184",
            source={**source, "role": "capacity_domain"},
            allow_runtime_capacity_filter=True,
        ),
        "sparse": phase_case(
            full,
            phase="decode",
            shapes=sparse_shapes,
            purpose="glm52_nvfp4_aic_decode_only_sparse_48",
            source={**source, "role": "pre_capacity_sparse_design"},
            allow_runtime_capacity_filter=True,
        ),
        "probe": phase_case(
            full,
            phase="decode",
            shapes=probe_shapes,
            purpose="glm52_nvfp4_aic_decode_only_probe_3",
            source={**source, "role": "engine_and_forward_gate"},
            allow_runtime_capacity_filter=False,
        ),
        "capacity_probe": phase_case(
            full,
            phase="decode",
            shapes=capacity_probe_shapes,
            purpose="glm52_nvfp4_aic_decode_only_capacity_probe_11",
            source={
                **source,
                "role": "engine_capacity_gate_with_collection_graph_buckets",
            },
            allow_runtime_capacity_filter=False,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, value in values.items():
        path = output_dir / f"decode_only_{name}_{value['counts']['total']}.json"
        write_json(path, value)
        paths[name] = {
            "path": str(path.relative_to(root)),
            "sha256": sha256_path(path),
            "counts": value["counts"],
            "engine_envelope": value["engine_envelope"],
        }
    manifest = {
        "schema_version": 1,
        "experiment": "glm52_nvfp4_decode_only_dep4_vs_tp2pp2",
        "latency_labels_used": False,
        "cases": paths,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-id")
    parser.add_argument("--phase", choices=("prefill", "decode"))
    args = parser.parse_args()
    root = args.root.resolve()
    if bool(args.model_id) != bool(args.phase):
        parser.error("--model-id and --phase must be provided together")
    if args.model_id and args.phase:
        output = args.output_dir or (
            root
            / "config/experiments/fpm_modeling_v2"
            / args.model_id
            / f"{args.phase}_only"
        )
        print(
            json.dumps(
                build_phase_cases(
                    root,
                    model_id=args.model_id,
                    phase=args.phase,
                    output_dir=output.resolve(),
                ),
                indent=2,
            )
        )
        return
    output = args.output_dir or (
        root / "config/phase_experiments/glm52_nvfp4/decode_only"
    )
    print(json.dumps(build_decode_cases(root, output.resolve()), indent=2))


if __name__ == "__main__":
    main()
