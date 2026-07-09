from __future__ import annotations

import argparse
import copy
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json
from .validation import validate_config


Point = tuple[int, int]
Key = tuple[str, int, int, int]


def point_key(shape: dict[str, Any]) -> Key:
    return (
        str(shape["point_type"]),
        int(shape["batch_size"]),
        int(shape["suffix_length"]),
        int(shape["prefix_length"]),
    )


def phase_point(key: Key) -> Point:
    phase, batch, suffix, prefix = key
    return batch, suffix if phase == "prefill" else prefix


def shape_from_point(phase: str, point: Point) -> dict[str, int | str]:
    batch, length = point
    return {
        "point_type": phase,
        "batch_size": batch,
        "suffix_length": length if phase == "prefill" else 1,
        "prefix_length": 0 if phase == "prefill" else length,
    }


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


def _role_matches(
    role: str,
    point: Point,
    original: Point,
    eligible_by_batch: dict[int, list[int]],
) -> bool:
    batch, length = point
    batches = sorted(eligible_by_batch)
    min_batch, max_batch = batches[0], batches[-1]
    minimum = min(eligible_by_batch[batch])
    maximum = max(eligible_by_batch[batch])
    predicates = {
        "global_min_batch_min_length": batch == min_batch and length == minimum,
        "global_max_batch_min_length": batch == max_batch and length == minimum,
        "global_min_batch_max_length": batch == min_batch and length == maximum,
        "global_max_batch_max_length": batch == max_batch and length == maximum,
        "b1_length_landmark": batch == min_batch,
        "lower_length_boundary": batch == original[0] and length == minimum,
        "upper_capacity_boundary": batch == original[0] and length == maximum,
    }
    if role not in predicates:
        raise ValueError(f"unsupported anchor role: {role}")
    return predicates[role]


def _nearest_anchor_replacement(
    *,
    original: Point,
    roles: list[str],
    pool: set[Point],
    selected: set[Point],
    coordinates: dict[Point, tuple[float, float, float]],
    eligible_by_batch: dict[int, list[int]],
) -> Point:
    if not pool:
        raise ValueError("no eligible AIC point remains for anchor replacement")

    def score(point: Point) -> tuple[float, float, float, int, int]:
        role_matches = sum(
            _role_matches(role, point, original, eligible_by_batch) for role in roles
        )
        nearest_selected = (
            min(math.dist(coordinates[point], coordinates[item]) for item in selected)
            if selected
            else 0.0
        )
        # Preserve every satisfiable boundary role first, then remain nearest to
        # the filtered anchor; coverage is only a deterministic tie breaker.
        return (
            -float(role_matches),
            math.dist(coordinates[point], coordinates[original]),
            -nearest_selected,
            point[0],
            point[1],
        )

    return min(pool, key=score)


def _nearest_halton_replacement(
    *,
    target: tuple[float, float],
    pool: set[Point],
    selected: set[Point],
    coordinates: dict[Point, tuple[float, float, float]],
) -> Point:
    if not pool:
        raise ValueError("no eligible AIC point remains for Halton replacement")

    def score(point: Point) -> tuple[float, float, int, int]:
        nearest_selected = (
            min(math.dist(coordinates[point], coordinates[item]) for item in selected)
            if selected
            else 0.0
        )
        return (
            math.dist(coordinates[point][:2], target),
            -nearest_selected,
            point[0],
            point[1],
        )

    return min(pool, key=score)


def _maximin_replacement(
    *,
    pool: set[Point],
    selected: set[Point],
    coordinates: dict[Point, tuple[float, float, float]],
) -> Point:
    if not pool or not selected:
        raise ValueError("maximin replacement requires a pool and surviving points")
    return max(
        pool,
        key=lambda point: (
            min(math.dist(coordinates[point], coordinates[item]) for item in selected),
            -point[0],
            -point[1],
        ),
    )


def repair_phase(
    *,
    phase: str,
    all_points: list[Point],
    eligible_points: set[Point],
    phase_design: dict[str, Any],
) -> dict[str, Any]:
    coordinates = normalized_coordinates(all_points)
    details = sorted(
        phase_design["selection"], key=lambda item: item["selection_order"]
    )
    original = [tuple(int(value) for value in item["coordinate"]) for item in details]
    if len(original) != len(set(original)):
        raise ValueError(f"duplicate original {phase} selection")
    original_set = set(original)
    surviving = original_set & eligible_points
    filtered = original_set - eligible_points
    pool = eligible_points - surviving
    if len(eligible_points) < len(original):
        raise ValueError(
            f"{phase} has only {len(eligible_points)} eligible points for "
            f"budget {len(original)}"
        )

    eligible_by_batch: dict[int, list[int]] = defaultdict(list)
    for batch, length in eligible_points:
        eligible_by_batch[batch].append(length)
    replacements: dict[Point, Point] = {}
    selected = set(surviving)

    for role in ("anchor", "halton", "maximin"):
        for detail, point in zip(details, original, strict=True):
            if point not in filtered or detail["selection_role"] != role:
                continue
            if role == "anchor":
                replacement = _nearest_anchor_replacement(
                    original=point,
                    roles=list(detail.get("anchor_roles") or []),
                    pool=pool,
                    selected=selected,
                    coordinates=coordinates,
                    eligible_by_batch=eligible_by_batch,
                )
            elif role == "halton":
                replacement = _nearest_halton_replacement(
                    target=tuple(float(value) for value in detail["halton_target"]),
                    pool=pool,
                    selected=selected,
                    coordinates=coordinates,
                )
            else:
                replacement = _maximin_replacement(
                    pool=pool,
                    selected=selected,
                    coordinates=coordinates,
                )
            replacements[point] = replacement
            selected.add(replacement)
            pool.remove(replacement)

    repaired = [replacements.get(point, point) for point in original]
    if len(repaired) != len(set(repaired)) or not set(repaired) <= eligible_points:
        raise RuntimeError(f"invalid repaired {phase} selection")
    replacement_records = []
    for detail, point in zip(details, original, strict=True):
        if point not in replacements:
            continue
        replacement = replacements[point]
        record: dict[str, Any] = {
            "selection_order": int(detail["selection_order"]),
            "selection_role": detail["selection_role"],
            "filtered_coordinate": list(point),
            "replacement_coordinate": list(replacement),
            "normalized_distance_from_filtered": math.dist(
                coordinates[point], coordinates[replacement]
            ),
        }
        if detail.get("anchor_roles"):
            record["anchor_roles"] = list(detail["anchor_roles"])
            record["replacement_role_matches"] = {
                anchor_role: _role_matches(
                    anchor_role, replacement, point, eligible_by_batch
                )
                for anchor_role in detail["anchor_roles"]
            }
        if detail.get("halton_target"):
            target = tuple(float(value) for value in detail["halton_target"])
            record["halton_target"] = list(target)
            record["replacement_distance_from_halton_target"] = math.dist(
                coordinates[replacement][:2], target
            )
        replacement_records.append(record)

    return {
        "phase": phase,
        "candidate_count": len(all_points),
        "eligible_count": len(eligible_points),
        "capacity_cancelled_count": len(all_points) - len(eligible_points),
        "budget": len(original),
        "surviving_selected_count": len(surviving),
        "filtered_selected_count": len(filtered),
        "replacement_count": len(replacements),
        "replacements": replacement_records,
        "repaired_points": [list(point) for point in repaired],
    }


def _case_config(
    *,
    base: dict[str, Any],
    campaign: dict[str, Any],
    purpose: str,
    shapes: list[dict[str, int | str]],
    source: dict[str, Any],
) -> dict[str, Any]:
    output = copy.deepcopy(base)
    output["purpose"] = purpose
    output["allow_runtime_capacity_filter"] = False
    output["source"] = source
    output["shapes"] = shapes
    output["counts"] = {
        "prefill": sum(shape["point_type"] == "prefill" for shape in shapes),
        "decode": sum(shape["point_type"] == "decode" for shape in shapes),
        "total": len(shapes),
    }
    capture = campaign["runtime"]["piecewise_cudagraph"]
    capture_limit = int(capture["max_capture_size"])
    forward_sizes = {
        int(shape["batch_size"])
        * (int(shape["suffix_length"]) if shape["point_type"] == "prefill" else 1)
        for shape in shapes
    }
    fixed_capture = {
        int(value) for value in capture["capture_sizes"] if int(value) <= capture_limit
    }
    output["required_cudagraph_capture_sizes"] = sorted(
        fixed_capture | {value for value in forward_sizes if value <= capture_limit}
    )
    output["eager_forward_token_counts"] = sorted(
        value for value in forward_sizes if value > capture_limit
    )
    validate_config(output)
    return output


def _benchmark_artifacts(raw_artifacts: Path) -> list[Path]:
    paths = []
    for path in sorted(raw_artifacts.glob("*.json")):
        try:
            value = load_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        if value.get("schema_version") == 2 and value.get("capacity_scan"):
            paths.append(path)
    if not paths:
        raise ValueError(f"no benchmark artifacts under {raw_artifacts}")
    return paths


def build(
    *,
    root: Path,
    candidate_id: str,
    probe_attempt: str,
    selection_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    model_id = candidate_id.split("__", 1)[0]
    full_path = root / f"config/cases/{model_id}/full_static_legal.json"
    campaign_path = root / "config/campaign.json"
    run_dir = root / f"runs/{candidate_id}/probe/{probe_attempt}"
    run_spec_path = run_dir / "control/run-spec.json"
    artifact_paths = _benchmark_artifacts(run_dir / "raw/artifacts")
    full = load_json(full_path)
    campaign = load_json(campaign_path)
    selection = load_json(selection_path)
    run_spec = load_json(run_spec_path)
    validate_config(full)
    if run_spec["candidate_id"] != candidate_id or run_spec["stage"] != "probe":
        raise ValueError("probe run-spec scope does not match requested candidate")
    if full["model_id"] != model_id:
        raise ValueError("full case model does not match candidate")
    if selection.get("latency_labels_used") is not False:
        raise ValueError("selection proposal must explicitly exclude latency labels")

    all_keys = [point_key(shape) for shape in full["shapes"]]
    if len(all_keys) != len(set(all_keys)):
        raise ValueError("full candidate case contains duplicate points")
    all_key_set = set(all_keys)
    cancelled_union: set[Key] = set()
    scans = []
    for artifact_path in artifact_paths:
        benchmark = load_json(artifact_path)
        if benchmark.get("status") != "passed":
            raise ValueError(f"benchmark is not passed: {artifact_path}")
        scan = benchmark["capacity_scan"]
        if int(scan["requested_point_count"]) != len(all_keys):
            raise ValueError("capacity scan did not cover the full AIC candidate set")
        cancelled = {
            point_key(item["point"]) for item in scan.get("cancelled_points") or []
        }
        if not cancelled <= all_key_set:
            raise ValueError(
                "capacity scan includes a point outside the AIC candidate set"
            )
        cancelled_union.update(cancelled)
        scans.append(
            {
                "artifact_path": str(artifact_path.relative_to(root)),
                "artifact_sha256": sha256_path(artifact_path),
                "dp_rank": int((benchmark.get("config") or {}).get("dp_rank", -1)),
                "available_physical_blocks": int(scan["available_physical_blocks"]),
                "eligible_point_count": int(scan["eligible_point_count"]),
                "cancelled_point_count": int(scan["cancelled_point_count"]),
            }
        )

    eligible_keys = all_key_set - cancelled_union
    all_by_phase: dict[str, list[Point]] = {"prefill": [], "decode": []}
    eligible_by_phase: dict[str, set[Point]] = {"prefill": set(), "decode": set()}
    for key in all_keys:
        all_by_phase[key[0]].append(phase_point(key))
        if key in eligible_keys:
            eligible_by_phase[key[0]].add(phase_point(key))

    phase_results = {
        phase: repair_phase(
            phase=phase,
            all_points=all_by_phase[phase],
            eligible_points=eligible_by_phase[phase],
            phase_design=selection["phases"][phase],
        )
        for phase in ("prefill", "decode")
    }
    repaired_keys = {
        point_key(shape_from_point(phase, tuple(point)))
        for phase, result in phase_results.items()
        for point in result["repaired_points"]
    }
    repaired_shapes = [
        shape_from_point(phase, tuple(point))
        for phase in ("prefill", "decode")
        for point in phase_results[phase]["repaired_points"]
    ]
    eligible_shapes = [
        shape_from_point(key[0], phase_point(key))
        for key in all_keys
        if key in eligible_keys
    ]
    heldout_shapes = [
        shape_from_point(key[0], phase_point(key))
        for key in all_keys
        if key in eligible_keys and key not in repaired_keys
    ]
    source = {
        "method": "capacity_intersection_then_role_preserving_anchor_halton_maximin_backfill",
        "latency_labels_used": False,
        "latency_fields_read_by_algorithm": [],
        "candidate_id": candidate_id,
        "probe_run_id": run_spec["run_id"],
        "probe_attempt": probe_attempt,
        "full_candidate_path": str(full_path.relative_to(root)),
        "full_candidate_sha256": sha256_path(full_path),
        "selection_path": str(selection_path.relative_to(root)),
        "selection_sha256": sha256_path(selection_path),
        "run_spec_path": str(run_spec_path.relative_to(root)),
        "run_spec_sha256": sha256_path(run_spec_path),
        "capacity_scans": scans,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    sparse_path = output_dir / f"capacity_repaired_sparse_{len(repaired_shapes)}.json"
    heldout_path = output_dir / f"capacity_eligible_heldout_{len(heldout_shapes)}.json"
    eligible_path = output_dir / f"capacity_eligible_full_{len(eligible_shapes)}.json"
    write_json(
        sparse_path,
        _case_config(
            base=full,
            campaign=campaign,
            purpose=f"{model_id}_{candidate_id}_capacity_repaired_sparse",
            shapes=repaired_shapes,
            source=source,
        ),
    )
    write_json(
        heldout_path,
        _case_config(
            base=full,
            campaign=campaign,
            purpose=f"{model_id}_{candidate_id}_capacity_eligible_heldout",
            shapes=heldout_shapes,
            source=source,
        ),
    )
    write_json(
        eligible_path,
        _case_config(
            base=full,
            campaign=campaign,
            purpose=f"{model_id}_{candidate_id}_capacity_eligible_full",
            shapes=eligible_shapes,
            source=source,
        ),
    )
    result = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": "passed",
        "candidate_id": candidate_id,
        "probe_attempt": probe_attempt,
        "method": source["method"],
        "latency_labels_used": False,
        "capacity_policy": "eligible_on_every_observed_dp_rank",
        "counts": {
            "aic_candidate": len(all_keys),
            "capacity_eligible": len(eligible_keys),
            "capacity_cancelled": len(cancelled_union),
            "sparse_budget": len(repaired_shapes),
            "heldout": len(heldout_shapes),
        },
        "phases": phase_results,
        "sources": source,
        "artifacts": {
            "sparse": {
                "path": str(sparse_path.relative_to(root)),
                "sha256": sha256_path(sparse_path),
            },
            "heldout": {
                "path": str(heldout_path.relative_to(root)),
                "sha256": sha256_path(heldout_path),
            },
            "eligible_full": {
                "path": str(eligible_path.relative_to(root)),
                "sha256": sha256_path(eligible_path),
            },
        },
    }
    write_json(output_dir / "capacity-repair.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--probe-attempt", required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    selection_path = args.selection or next(
        (args.root / "config/proposals").glob(
            "*_aic_vllm_dsa_anchor_halton_maximin_*.json"
        )
    )
    output_dir = args.output_dir or (
        args.root / "derived" / args.candidate / "capacity-design" / args.probe_attempt
    )
    result = build(
        root=args.root.resolve(),
        candidate_id=args.candidate,
        probe_attempt=args.probe_attempt,
        selection_path=selection_path.resolve(),
        output_dir=output_dir.resolve(),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
