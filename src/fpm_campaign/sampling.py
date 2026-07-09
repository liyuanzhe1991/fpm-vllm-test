from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from .cases import (
    counts,
    fpm_point,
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


Coordinate = tuple[int, int]


def halton(index: int, base: int) -> float:
    if index < 0 or base < 2:
        raise ValueError("invalid Halton parameters")
    value = 0.0
    fraction = 1.0 / base
    while index:
        value += fraction * (index % base)
        index //= base
        fraction /= base
    return value


def phase_limits(constraints: dict[str, int], phase: str) -> tuple[int, int, int]:
    max_batch = int(constraints["max_batch_size"])
    if phase == "prefill":
        maximum = int(constraints["max_fresh_tokens_per_forward"])
        return max_batch, maximum, maximum
    if phase == "decode":
        return (
            max_batch,
            int(constraints["max_decode_prefix_length"]),
            int(constraints["max_total_logical_tokens"]),
        )
    raise ValueError(f"unsupported phase: {phase}")


def legal(constraints: dict[str, int], phase: str, point: Coordinate) -> bool:
    max_batch, max_length, max_product = phase_limits(constraints, phase)
    batch, length = point
    return (
        1 <= batch <= max_batch
        and 1 <= length <= max_length
        and batch * length <= max_product
    )


def workload_coordinate(
    constraints: dict[str, int], phase: str, point: Coordinate
) -> tuple[float, float, float]:
    """Model-independent coordinates used by the statistical interpolators."""

    max_batch, max_length, max_product = phase_limits(constraints, phase)
    batch, length = point
    return (
        math.log2(batch) / math.log2(max_batch),
        math.log2(length) / math.log2(max_length),
        math.log2(batch * length) / math.log2(max_product),
    )


def sampling_coordinate(
    constraints: dict[str, int], phase: str, point: Coordinate
) -> tuple[float, float, float]:
    """Geometry for selection; short lengths receive denser resolution."""

    batch, length, workload = workload_coordinate(constraints, phase, point)
    return batch, math.sqrt(length), workload


def _phase_points(
    source: dict[str, Any], constraints: dict[str, int], phase: str
) -> list[Coordinate]:
    output: list[Coordinate] = []
    seen: set[Coordinate] = set()
    for shape in source.get("shapes") or []:
        if shape.get("point_type") != phase:
            continue
        key = point_key(shape)
        is_legal, _ = legal_key(key, constraints)
        if not is_legal:
            continue
        point = (
            int(shape["batch_size"]),
            int(
                shape["suffix_length"] if phase == "prefill" else shape["prefix_length"]
            ),
        )
        if point in seen:
            raise ValueError(f"duplicate AIC {phase} coordinate: {point}")
        seen.add(point)
        output.append(point)
    if not output:
        raise ValueError(f"AIC source has no legal {phase} coordinates")
    return sorted(output)


def forced_anchors(
    points: list[Coordinate], policy: dict[str, Any], phase: str
) -> list[Coordinate]:
    available = set(points)
    anchors: list[Coordinate] = []

    def add(point: Coordinate) -> None:
        if point in available and point not in anchors:
            anchors.append(point)

    landmark_key = (
        "prefill_b1_length_landmarks"
        if phase == "prefill"
        else "decode_b1_length_landmarks"
    )
    for length in policy["forced_anchors"][landmark_key]:
        add((1, int(length)))
    for batch in sorted({point[0] for point in points}):
        lengths = sorted(
            length for candidate_batch, length in points if candidate_batch == batch
        )
        add((batch, lengths[0]))
        add((batch, lengths[-1]))
    return anchors


def halton_rank(
    points: list[Coordinate],
    constraints: dict[str, int],
    phase: str,
    bases: list[int],
) -> dict[Coordinate, int]:
    """Build a deterministic low-discrepancy ordering over an existing grid."""

    if len(bases) != 2:
        raise ValueError("two Halton bases are required")
    remaining = set(points)
    rank: dict[Coordinate, int] = {}
    normalized = {
        point: sampling_coordinate(constraints, phase, point)[:2] for point in points
    }
    index = 1
    # Repeated nearest-unselected projection converts continuous Halton points
    # to a permutation of the finite AIC set. It never creates a new shape.
    while remaining:
        target = (halton(index, int(bases[0])), halton(index, int(bases[1])))
        chosen = min(
            remaining,
            key=lambda point: (
                math.dist(normalized[point], target),
                point,
            ),
        )
        rank[chosen] = len(rank)
        remaining.remove(chosen)
        index += 1
    return rank


def maximin_sequence(
    points: list[Coordinate],
    anchors: list[Coordinate],
    constraints: dict[str, int],
    phase: str,
    rank: dict[Coordinate, int],
) -> list[Coordinate]:
    selected = list(anchors)
    remaining = set(points) - set(selected)
    xyz = {point: sampling_coordinate(constraints, phase, point) for point in points}
    minimum_distance = {
        point: min(math.dist(xyz[point], xyz[chosen]) for chosen in selected)
        for point in remaining
    }
    while remaining:
        chosen = min(
            remaining,
            key=lambda point: (-minimum_distance[point], rank[point], point),
        )
        selected.append(chosen)
        remaining.remove(chosen)
        for point in remaining:
            minimum_distance[point] = min(
                minimum_distance[point], math.dist(xyz[point], xyz[chosen])
            )
    return selected


def coverage(
    points: list[Coordinate],
    selected: list[Coordinate],
    constraints: dict[str, int],
    phase: str,
) -> dict[str, float | int]:
    xyz = {point: sampling_coordinate(constraints, phase, point) for point in points}
    distances = sorted(
        min(math.dist(xyz[point], xyz[chosen]) for chosen in selected)
        for point in points
    )
    p95_index = math.ceil(0.95 * len(distances)) - 1
    return {
        "legal_point_count": len(points),
        "selected_point_count": len(selected),
        "maximum_nearest_selected_distance": max(distances),
        "p95_nearest_selected_distance": distances[p95_index],
        "mean_nearest_selected_distance": sum(distances) / len(distances),
    }


def select_count(
    points: list[Coordinate],
    sequence: list[Coordinate],
    anchors: list[Coordinate],
    constraints: dict[str, int],
    policy: dict[str, Any],
    phase: str,
) -> tuple[int, dict[str, float | int]]:
    targets = policy["geometric_coverage_targets"]
    for count in range(len(anchors), len(sequence) + 1):
        metrics = coverage(points, sequence[:count], constraints, phase)
        if metrics["maximum_nearest_selected_distance"] <= float(
            targets["maximum_nearest_selected_distance_lte"]
        ) and metrics["p95_nearest_selected_distance"] <= float(
            targets["p95_nearest_selected_distance_lte"]
        ):
            return count, metrics
    raise ValueError(f"{phase} cannot satisfy frozen geometric coverage targets")


def linear_stride_selection(
    points: list[Coordinate],
    anchors: list[Coordinate],
    constraints: dict[str, int],
    phase: str,
    count: int,
) -> list[Coordinate]:
    selected = list(anchors)
    remaining = sorted(
        set(points) - set(selected),
        key=lambda point: (*sampling_coordinate(constraints, phase, point), point),
    )
    needed = count - len(selected)
    if needed < 0:
        raise ValueError("comparison budget is smaller than anchor count")
    if needed:
        indices = [
            min(len(remaining) - 1, math.floor((index + 0.5) * len(remaining) / needed))
            for index in range(needed)
        ]
        selected.extend(remaining[index] for index in indices)
    if len(set(selected)) != count:
        raise RuntimeError("linear stride produced duplicate points")
    return selected


def case_config(
    campaign: dict[str, Any],
    model: dict[str, Any],
    constraints: dict[str, int],
    method: str,
    phase_points: dict[str, list[Coordinate]],
) -> dict[str, Any]:
    shapes = [
        fpm_point(phase, *point)
        for phase in ("prefill", "decode")
        for point in phase_points[phase]
    ]
    runtime = campaign["runtime"]
    return {
        "schema_version": 1,
        "purpose": f"{model['model_id']}_{method}_aic_filtered_sparse_{len(shapes)}",
        "model_id": model["model_id"],
        "sampling_method": method,
        "budget": len(shapes),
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


def probe_config(
    campaign: dict[str, Any], model: dict[str, Any], constraints: dict[str, int]
) -> dict[str, Any]:
    phase_points = {
        phase: [
            (1, 1),
            (int(constraints["max_batch_size"]), 1),
            (
                int(constraints["max_batch_size"]),
                phase_limits(constraints, phase)[2]
                // int(constraints["max_batch_size"]),
            ),
            (1, phase_limits(constraints, phase)[1]),
        ]
        for phase in ("prefill", "decode")
    }
    return case_config(campaign, model, constraints, "capability_probe", phase_points)


def generate(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    campaign_path = root / "config/campaign.json"
    policy_path = root / "config/sampling_policy.json"
    source_path = root / "config/source/aic_attention_dense_294.json"
    campaign = load_json(campaign_path)
    policy = load_json(policy_path)
    source = load_json(source_path)
    models = [
        load_json(path) for path in sorted((root / "config/models").glob("*.json"))
    ]
    artifacts: dict[str, Any] = {}
    model_designs: dict[str, Any] = {}
    for model in models:
        model_id = str(model["model_id"])
        constraints = runtime_constraints(campaign, model)
        phase_inputs: dict[str, list[Coordinate]] = {}
        anchors_by_phase: dict[str, list[Coordinate]] = {}
        primary_by_phase: dict[str, list[Coordinate]] = {}
        halton_by_phase: dict[str, list[Coordinate]] = {}
        linear_by_phase: dict[str, list[Coordinate]] = {}
        phase_design: dict[str, Any] = {}
        for phase in ("prefill", "decode"):
            points = _phase_points(source, constraints, phase)
            anchors = forced_anchors(points, policy, phase)
            rank = halton_rank(
                points,
                constraints,
                phase,
                [int(value) for value in policy["candidate_generation"]["bases"]],
            )
            sequence = maximin_sequence(points, anchors, constraints, phase, rank)
            count, primary_coverage = select_count(
                points, sequence, anchors, constraints, policy, phase
            )
            halton_order = list(anchors) + [
                point
                for point in sorted(points, key=lambda point: (rank[point], point))
                if point not in anchors
            ]
            phase_inputs[phase] = points
            anchors_by_phase[phase] = anchors
            primary_by_phase[phase] = sequence[:count]
            halton_by_phase[phase] = halton_order[:count]
            linear_by_phase[phase] = linear_stride_selection(
                points, anchors, constraints, phase, count
            )
            phase_design[phase] = {
                "legal_points": len(points),
                "forced_anchor_count": len(anchors),
                "selected_count": count,
                "forced_anchors": [list(point) for point in anchors],
                "primary_coverage": primary_coverage,
                "halton_rank_sha256": sha256_bytes(
                    canonical_json(
                        [[list(point), rank[point]] for point in sorted(rank)]
                    )
                ),
            }

        methods = {
            "anchors_halton_workload_maximin": primary_by_phase,
            "anchors_halton_only": halton_by_phase,
            "anchors_linear_stride": linear_by_phase,
        }
        budget = sum(len(points) for points in primary_by_phase.values())
        legal_total = sum(len(points) for points in phase_inputs.values())
        maximum_budget = math.floor(
            legal_total * float(policy["maximum_budget_fraction"])
        )
        if budget > maximum_budget:
            raise ValueError(
                f"selected budget {budget} exceeds AIC half-budget cap {maximum_budget}"
            )
        method_configs: dict[str, dict[str, Any]] = {}
        for method, selected in methods.items():
            config = case_config(campaign, model, constraints, method, selected)
            path = root / f"config/cases/{model_id}/{method}_{budget}.json"
            write_json(path, config)
            method_configs[method] = config
            artifacts[f"{model_id}:{method}"] = {
                "path": str(path.relative_to(root)),
                "sha256": sha256_path(path),
                "counts": config["counts"],
            }

        union_shapes: list[dict[str, Any]] = []
        seen: set[tuple[str, int, int, int]] = set()
        for config in method_configs.values():
            for shape in config["shapes"]:
                key = point_key(shape)
                if key not in seen:
                    seen.add(key)
                    union_shapes.append(shape)
        if len(union_shapes) <= maximum_budget:
            union_selected = {
                phase: [
                    (
                        int(shape["batch_size"]),
                        int(
                            shape["suffix_length"]
                            if phase == "prefill"
                            else shape["prefix_length"]
                        ),
                    )
                    for shape in union_shapes
                    if shape["point_type"] == phase
                ]
                for phase in ("prefill", "decode")
            }
            union = case_config(
                campaign, model, constraints, "sampler_union", union_selected
            )
            union["per_method_budget"] = budget
            union["member_methods"] = list(methods)
            union_path = root / f"config/cases/{model_id}/sampler_union_{budget}.json"
            write_json(union_path, union)
            artifacts[f"{model_id}:sampler_union"] = {
                "path": str(union_path.relative_to(root)),
                "sha256": sha256_path(union_path),
                "counts": union["counts"],
            }
            union_status: dict[str, Any] = {
                "status": "within_half_budget_cap",
                "point_count": len(union_shapes),
                "path": str(union_path.relative_to(root)),
            }
        else:
            union_status = {
                "status": "not_materialized_exceeds_half_budget_cap",
                "point_count": len(union_shapes),
            }

        probe = probe_config(campaign, model, constraints)
        probe_path = root / f"config/cases/{model_id}/probe_8.json"
        write_json(probe_path, probe)
        artifacts[f"{model_id}:probe_8"] = {
            "path": str(probe_path.relative_to(root)),
            "sha256": sha256_path(probe_path),
            "counts": probe["counts"],
        }
        model_designs[model_id] = {
            "legal_point_count": legal_total,
            "maximum_budget": maximum_budget,
            "selected_budget": budget,
            "selected_fraction": budget / legal_total,
            "phases": phase_design,
            "comparison_union": union_status,
        }

    freeze_material = {
        "campaign_sha256": sha256_path(campaign_path),
        "policy_sha256": sha256_path(policy_path),
        "source_sha256": sha256_path(source_path),
        "model_designs": model_designs,
        "artifacts": artifacts,
    }
    manifest = {
        "schema_version": 2,
        "design_status": "frozen_before_new_campaign_latency_access",
        "generated_at": utc_now(),
        "design_freeze_id": sha256_bytes(canonical_json(freeze_material)),
        "validation_data_access": {
            "coordinate_grid": "AIC legal coordinates used",
            "latency_labels": "none",
            "prior_model_latency": "none",
        },
        "source": {
            "path": str(source_path.relative_to(root)),
            "sha256": sha256_path(source_path),
        },
        "models": model_designs,
        "artifacts": artifacts,
        "source_hashes": {
            "campaign": sha256_path(campaign_path),
            "sampling_policy": sha256_path(policy_path),
            "aic_coordinate_source": sha256_path(source_path),
            "generator": sha256_path(Path(__file__)),
            **{
                f"model:{model['model_id']}": sha256_path(
                    root / f"config/models/{model['model_id']}.json"
                )
                for model in models
            },
        },
    }
    write_json(root / "manifests/sampling_design.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    args = parser.parse_args()
    manifest = generate(args.root)
    print(
        canonical_json(
            {
                "freeze_id": manifest["design_freeze_id"],
                "models": manifest["models"],
            }
        ).decode()
    )


if __name__ == "__main__":
    main()
