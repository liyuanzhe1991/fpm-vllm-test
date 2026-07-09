from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


Key = tuple[str, int, int, int]


def aggregate_measurements(aggregate: dict[str, Any]) -> dict[Key, float]:
    output = {}
    for result in aggregate.get("results") or []:
        point = result["point"]
        key = (
            point["point_type"],
            int(point["local_batch_size"]),
            int(point["suffix_length"]),
            int(point["prefix_length"]),
        )
        if key in output:
            raise ValueError(f"duplicate aggregate point: {key}")
        output[key] = float(result["topology_stats"]["median_seconds"])
    return output


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def coordinate(
    key: Key, constraints: dict[str, int], workload: bool
) -> tuple[float, ...]:
    phase, batch, suffix, prefix = key
    length = suffix if phase == "prefill" else prefix
    max_batch = int(constraints["max_batch_size"])
    if phase == "prefill":
        max_length = int(constraints["max_fresh_tokens_per_forward"])
        max_product = max_length
    else:
        max_length = int(constraints["max_decode_prefix_length"])
        max_product = int(constraints["max_total_logical_tokens"])
    values = [
        math.log2(batch) / math.log2(max_batch),
        math.log2(length) / math.log2(max_length),
    ]
    if workload:
        values.append(math.log2(batch * length) / math.log2(max_product))
    return tuple(values)


def graph_bucket(key: Key, base_capture_sizes: list[int]) -> int:
    phase, batch, suffix, _ = key
    tokens = batch * suffix if phase == "prefill" else batch
    for value in base_capture_sizes:
        if tokens <= value:
            return value
    return base_capture_sizes[-1]


def predict_idw4(
    target: Key,
    sources: dict[Key, float],
    constraints: dict[str, int],
    *,
    workload: bool,
    log_latency: bool,
    regime_aware: bool,
    base_capture_sizes: list[int],
) -> tuple[float, float, list[Key], bool]:
    if target in sources:
        return sources[target], 0.0, [target], False
    target_coordinate = coordinate(target, constraints, workload)
    candidates = []
    target_bucket = graph_bucket(target, base_capture_sizes)
    for key, latency in sources.items():
        if key[0] != target[0]:
            continue
        source_coordinate = coordinate(key, constraints, workload)
        distance_squared = sum(
            (left - right) ** 2
            for left, right in zip(target_coordinate, source_coordinate, strict=True)
        )
        candidates.append(
            (distance_squared, key, latency, graph_bucket(key, base_capture_sizes))
        )
    if len(candidates) < 4:
        raise ValueError(f"fewer than four {target[0]} training points")
    used_regime_fallback = False
    if regime_aware:
        same = [item for item in candidates if item[3] == target_bucket]
        if len(same) >= 4:
            candidates = same
        else:
            used_regime_fallback = True
            candidates.sort(
                key=lambda item: (
                    abs(math.log2(item[3] / target_bucket)),
                    item[0],
                    item[1],
                )
            )
            eligible_buckets = set(item[3] for item in candidates[:4]) | {target_bucket}
            candidates = [item for item in candidates if item[3] in eligible_buckets]
    nearest = sorted(candidates, key=lambda item: (item[0], item[1]))[:4]
    if nearest[0][0] <= 0:
        raise ValueError(
            f"zero-distance source was not recognized as overlap: {target}"
        )
    weights = [1.0 / item[0] for item in nearest]
    if log_latency:
        prediction = math.exp(
            sum(
                weight * math.log(item[2])
                for weight, item in zip(weights, nearest, strict=True)
            )
            / sum(weights)
        )
    else:
        prediction = sum(
            weight * item[2] for weight, item in zip(weights, nearest, strict=True)
        ) / sum(weights)
    return (
        prediction,
        math.sqrt(nearest[0][0]),
        [item[1] for item in nearest],
        used_regime_fallback,
    )


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-14:
            raise ValueError("local polynomial normal matrix is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    left - factor * right
                    for left, right in zip(
                        augmented[row], augmented[column], strict=True
                    )
                ]
    return [augmented[row][-1] for row in range(size)]


def predict_local_quadratic12(
    target: Key,
    sources: dict[Key, float],
    constraints: dict[str, int],
) -> tuple[float, float, list[Key], bool]:
    """Numerical local-polynomial interpolation using sparse data only.

    Neighbor selection uses the same normalized ``(log B, log L, log B*L)``
    workload geometry as the primary sampler.  A target-centered quadratic in
    the two independent log axes is fit to log latency with inverse-distance
    weights and a fixed 1e-3 ridge on non-intercept coefficients.
    """

    if target in sources:
        return sources[target], 0.0, [target], False
    target_coordinate = coordinate(target, constraints, workload=True)
    candidates = []
    for key, latency in sources.items():
        if key[0] != target[0]:
            continue
        source_coordinate = coordinate(key, constraints, workload=True)
        distance_squared = sum(
            (left - right) ** 2
            for left, right in zip(target_coordinate, source_coordinate, strict=True)
        )
        candidates.append((distance_squared, key, latency, source_coordinate))
    if len(candidates) < 12:
        raise ValueError(f"fewer than twelve {target[0]} training points")
    nearest = sorted(candidates, key=lambda item: (item[0], item[1]))[:12]
    normal = [[0.0] * 6 for _ in range(6)]
    rhs = [0.0] * 6
    for distance_squared, _, latency, source_coordinate in nearest:
        delta_batch = source_coordinate[0] - target_coordinate[0]
        delta_length = source_coordinate[1] - target_coordinate[1]
        features = [
            1.0,
            delta_batch,
            delta_length,
            delta_batch * delta_batch,
            delta_batch * delta_length,
            delta_length * delta_length,
        ]
        weight = 1.0 / math.sqrt(max(distance_squared, 1e-15))
        log_latency = math.log(latency)
        for row in range(6):
            rhs[row] += weight * features[row] * log_latency
            for column in range(6):
                normal[row][column] += weight * features[row] * features[column]
    for index in range(1, 6):
        normal[index][index] += 1e-3
    coefficients = _solve_linear_system(normal, rhs)
    prediction = math.exp(coefficients[0])
    if not math.isfinite(prediction) or prediction <= 0:
        raise ValueError(f"invalid local quadratic prediction for {target}")
    return prediction, math.sqrt(nearest[0][0]), [item[1] for item in nearest], False


PREDICTORS = {
    "raw_latency_idw4": {
        "kind": "idw4",
        "workload": False,
        "log_latency": False,
        "regime_aware": False,
    },
    "workload_log_latency_idw4": {
        "kind": "idw4",
        "workload": True,
        "log_latency": True,
        "regime_aware": False,
    },
    "regime_aware_log_latency_idw4": {
        "kind": "idw4",
        "workload": True,
        "log_latency": True,
        "regime_aware": True,
    },
    "workload_log_latency_local_quadratic12": {"kind": "local_quadratic12"},
}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors = [float(row["absolute_percentage_error_pct"]) for row in rows]
    observed = [float(row["observed_seconds"]) for row in rows]
    predicted = [float(row["predicted_seconds"]) for row in rows]
    return {
        "heldout_count": len(rows),
        "mape_pct": sum(errors) / len(errors) if errors else math.nan,
        "median_ape_pct": percentile(errors, 0.50),
        "p90_ape_pct": percentile(errors, 0.90),
        "p95_ape_pct": percentile(errors, 0.95),
        "max_ape_pct": max(errors) if errors else math.nan,
        "aggregate_signed_latency_error_pct": 100.0
        * (sum(predicted) - sum(observed))
        / sum(observed)
        if observed
        else math.nan,
        "nearest_distance_p95": percentile(
            [float(row["nearest_distance"]) for row in rows], 0.95
        ),
        "regime_fallback_count": sum(bool(row["regime_fallback"]) for row in rows),
    }


def evaluate(
    root: Path,
    trainings: dict[str, Path],
    validation_path: Path,
    validation_config_path: Path,
    method_freeze_status: str = "frozen_before_validation",
    measurement_quality_policy: str = "hard_gate",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if method_freeze_status not in {
        "frozen_before_validation",
        "post_validation_development",
    }:
        raise ValueError(f"invalid method freeze status: {method_freeze_status}")
    if measurement_quality_policy not in {
        "hard_gate",
        "record_only_not_an_acceptance_gate",
    }:
        raise ValueError(
            f"invalid measurement quality policy: {measurement_quality_policy}"
        )
    campaign = load_json(root / "config/campaign.json")
    validation = load_json(validation_path)
    validation_config = load_json(validation_config_path)
    constraints = validation_config["runtime_constraints"]
    truth = aggregate_measurements(validation)
    active_phases = sorted({key[0] for key in truth})
    if not active_phases:
        raise ValueError("validation aggregate contains no measured phases")
    base_capture = [
        int(value)
        for value in campaign["runtime"]["piecewise_cudagraph"]["capture_sizes"]
    ]
    all_rows = []
    summaries = {}
    source_hashes = {
        "validation": sha256_path(validation_path),
        "validation_config": sha256_path(validation_config_path),
    }
    thresholds = campaign["accuracy"]
    for sampler, path in sorted(trainings.items()):
        training = load_json(path)
        if training["candidate_id"] != validation["candidate_id"]:
            raise ValueError(f"candidate mismatch for sampler {sampler}")
        sources = aggregate_measurements(training)
        source_hashes[f"training:{sampler}"] = sha256_path(path)
        summaries[sampler] = {}
        for predictor_name, options in PREDICTORS.items():
            predictor_rows = []
            for key, observed in sorted(truth.items()):
                overlap = key in sources
                if options["kind"] == "local_quadratic12":
                    prediction, distance, neighbors, fallback = (
                        predict_local_quadratic12(key, sources, constraints)
                    )
                else:
                    prediction, distance, neighbors, fallback = predict_idw4(
                        key,
                        sources,
                        constraints,
                        base_capture_sizes=base_capture,
                        **{
                            name: value
                            for name, value in options.items()
                            if name != "kind"
                        },
                    )
                row = {
                    "sampler": sampler,
                    "predictor": predictor_name,
                    "phase": key[0],
                    "batch_size": key[1],
                    "suffix_length": key[2],
                    "prefix_length": key[3],
                    "training_coordinate_overlap": overlap,
                    "observed_seconds": observed,
                    "predicted_seconds": prediction,
                    "signed_error_pct": 100.0 * (prediction - observed) / observed,
                    "absolute_percentage_error_pct": 100.0
                    * abs(prediction - observed)
                    / observed,
                    "nearest_distance": distance,
                    "neighbors": json.dumps([list(item) for item in neighbors]),
                    "regime_fallback": fallback,
                }
                all_rows.append(row)
                if not overlap:
                    predictor_rows.append(row)
            summaries[sampler][predictor_name] = {}
            for phase in active_phases:
                phase_rows = [row for row in predictor_rows if row["phase"] == phase]
                metrics = summarize(phase_rows)
                enough = metrics["heldout_count"] >= int(
                    campaign["gates"]["minimum_heldout_per_phase"]
                )
                accuracy_pass = (
                    enough
                    and metrics["mape_pct"] < float(thresholds["mape_pct_lt"])
                    and metrics["p95_ape_pct"] < float(thresholds["p95_ape_pct_lt"])
                )
                metrics["acceptance_status"] = (
                    "passed"
                    if accuracy_pass
                    else ("failed" if enough else "insufficient_heldout")
                )
                summaries[sampler][predictor_name][phase] = metrics

    primary_sampler = campaign["accuracy"]["primary_sampler"]
    primary_predictor = campaign["accuracy"]["primary_predictor"]
    if primary_sampler not in summaries:
        raise ValueError(f"primary sampler aggregate missing: {primary_sampler}")
    primary = summaries[primary_sampler][primary_predictor]
    measurement_quality = {
        "training": {
            sampler: load_json(path)["measurement_quality"]
            for sampler, path in trainings.items()
        },
        "validation": validation["measurement_quality"],
    }
    quality_pass = all(
        float(item["high_cv_fraction"])
        <= float(campaign["runtime"]["phase_high_cv_failure_fraction"])
        for group in [
            *(value["by_phase"] for value in measurement_quality["training"].values()),
            measurement_quality["validation"]["by_phase"],
        ]
        for item in group.values()
        if item["points"]
    )
    overall_accuracy = all(
        primary[phase]["acceptance_status"] == "passed" for phase in active_phases
    )
    result = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "candidate_id": validation["candidate_id"],
        "validation_stage": validation["stage"],
        "selection_and_predictor_frozen_before_validation_labels": (
            method_freeze_status == "frozen_before_validation"
        ),
        "method_freeze_status": method_freeze_status,
        "source_hashes": source_hashes,
        "thresholds": {
            "mape_pct_lt": thresholds["mape_pct_lt"],
            "p95_ape_pct_lt": thresholds["p95_ape_pct_lt"],
            "median_ape_reported_as_diagnostic": thresholds[
                "median_ape_reported_as_diagnostic"
            ],
            "minimum_heldout_per_phase": campaign["gates"]["minimum_heldout_per_phase"],
        },
        "active_phases": active_phases,
        "measurement_quality": {**measurement_quality, "pass": quality_pass},
        "summaries": summaries,
        "primary": {
            "sampler": primary_sampler,
            "predictor": primary_predictor,
            "by_phase": primary,
            "accuracy_pass": overall_accuracy,
            "measurement_quality_pass": quality_pass,
            "measurement_quality_policy": measurement_quality_policy,
            "overall_pass": (
                overall_accuracy
                if measurement_quality_policy == "record_only_not_an_acceptance_gate"
                else overall_accuracy and quality_pass
            ),
        },
    }
    return result, all_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument(
        "--training", action="append", required=True, help="sampler=aggregate.json"
    )
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--validation-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--method-freeze-status",
        choices=("frozen_before_validation", "post_validation_development"),
        default="frozen_before_validation",
    )
    parser.add_argument(
        "--measurement-quality-policy",
        choices=("hard_gate", "record_only_not_an_acceptance_gate"),
        default="hard_gate",
    )
    args = parser.parse_args()
    trainings = {}
    for value in args.training:
        name, separator, path = value.partition("=")
        if not separator or not name or name in trainings:
            raise ValueError(f"invalid or duplicate --training: {value}")
        trainings[name] = Path(path)
    result, rows = evaluate(
        args.root,
        trainings,
        args.validation,
        args.validation_config,
        args.method_freeze_status,
        args.measurement_quality_policy,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "accuracy.json", result)
    fieldnames = list(rows[0]) if rows else []
    with (args.output_dir / "point_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result["primary"], indent=2))


if __name__ == "__main__":
    main()
