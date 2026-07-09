from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from typing import Any

from .capability import extract_runtime_evidence
from .util import CAMPAIGN_ROOT, load_json, utc_now, write_json
from .visualization import payloads as visualization_payloads
from .visualization import render as render_visualizations


def candidate_rows(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in matrix["candidates"]:
        assessment = item["static_assessment"]
        rows.append(
            {
                "candidate": item["candidate_id"],
                "mode": item["mode"],
                "W": item["world_size"],
                "TP": item["tensor_parallel_size"],
                "PP": item["pipeline_parallel_size"],
                "DP": item["data_parallel_size"],
                "EP": item["expert_parallel_enabled"],
                "residency_gib": (
                    "unknown"
                    if assessment["checkpoint_lower_bound_bytes_per_gpu"] is None
                    else round(
                        float(assessment["checkpoint_lower_bound_bytes_per_gpu"])
                        / 2**30,
                        2,
                    )
                ),
                "static_status": assessment["status"],
                "reason": (
                    ", ".join(assessment["blocking_reasons"])
                    or ", ".join(assessment.get("warnings") or [])
                    or "runtime gates pending"
                ),
            }
        )
    return rows


def attempt_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    classification_paths = list((root / "runs").rglob("failure-classification*.json"))
    latest_classification = {
        parent: max(paths)
        for parent, paths in {
            path.parent: [
                candidate
                for candidate in classification_paths
                if candidate.parent == path.parent
            ]
            for path in classification_paths
        }.items()
    }
    classified_attempts = set(latest_classification)
    failure_paths = list(latest_classification.values())
    failure_paths.extend(
        path
        for path in (root / "runs").rglob("infra-*.json")
        if path.parent not in classified_attempts
    )
    for path in sorted(failure_paths):
        item = load_json(path)
        rows.append(
            {
                "attempt": item["attempt_id"],
                "run_id": item["run_id"],
                "status": item["status"],
                "pod_or_gpu": (
                    "0 GPU Pods"
                    if item.get("gpu_pods_created") == 0
                    else f"Pod={item.get('pod_phase', 'unknown')}, container_started={item.get('container_started')}"
                ),
                "classification": item["classification"],
                "evidence": str(path.relative_to(root)),
            }
        )
    for path in sorted((root / "runs").rglob("extraction-verdict.json")):
        item = load_json(path)
        rows.append(
            {
                "attempt": path.parts[-3],
                "run_id": item["run_id"],
                "status": item["status"],
                "pod_or_gpu": f"benchmarks={item['benchmark_artifact_count']}",
                "classification": "formal_measurement",
                "evidence": str(path.relative_to(root)),
            }
        )
    return rows


def _valid_json(path: Path) -> dict[str, Any] | None:
    try:
        value = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def aggregate_paths(root: Path) -> list[Path]:
    """Return only validated formal aggregate-shaped derived artifacts.

    A filename is deliberately not treated as evidence.  The content must carry
    the aggregate timing boundary and a result list, which keeps reports from
    accidentally counting configs, projections, or accuracy summaries.
    """

    paths = []
    for path in sorted((root / "derived").rglob("*.json")):
        item = _valid_json(path)
        if not item:
            continue
        if (
            item.get("timing_boundary")
            == "Dynamo scheduler schedule-to-update_from_output engine wall time"
            and isinstance(item.get("results"), list)
            and item.get("candidate_id")
            and item.get("stage")
        ):
            paths.append(path)
    return paths


def aggregate_rows(root: Path, paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        item = load_json(path)
        quality = item.get("measurement_quality") or {}
        rows.append(
            {
                "run_id": item["run_id"],
                "candidate": item["candidate_id"],
                "stage": item["stage"],
                "points": int(item.get("measured_point_count", len(item["results"]))),
                "cancelled": len(item.get("cancelled_points") or []),
                "high_cv": int(quality.get("high_cv_point_count", 0)),
                "evidence": str(path.relative_to(root)),
            }
        )
    return rows


def resource_timing_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / "runs").rglob("resource-wall-clock.json")):
        item = _valid_json(path)
        if (
            not item
            or item.get("scope") != "lws_creation_to_last_result_writer_success"
        ):
            continue
        rows.append(
            {
                "run_id": item["run_id"],
                "candidate": item["candidate_id"],
                "stage": item["stage"],
                "elapsed_seconds": float(item["elapsed_seconds"]),
                "started": item["started_at_utc"],
                "finished": item["finished_at_utc"],
                "evidence": str(path.relative_to(root)),
            }
        )
    return rows


def accuracy_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []
    for path in sorted((root / "derived").rglob("accuracy.json")):
        item = _valid_json(path)
        if not item or not isinstance(item.get("primary"), dict):
            continue
        report_item = dict(item)
        report_item["_report_evidence"] = str(path.relative_to(root))
        budget_match = re.search(r"budget([0-9]+)", str(path))
        report_item["_report_budget"] = (
            int(budget_match.group(1)) if budget_match else "unknown"
        )
        documents.append(report_item)
        primary = item["primary"]
        method_freeze_status = item.get("method_freeze_status", "legacy_unspecified")
        frozen_before_validation = bool(
            item.get("selection_and_predictor_frozen_before_validation_labels")
        )
        for phase in ("prefill", "decode"):
            metrics = (primary.get("by_phase") or {}).get(phase)
            if not metrics:
                continue
            rows.append(
                {
                    "candidate": item["candidate_id"],
                    "validation_stage": item.get("validation_stage", "unknown"),
                    "phase": phase,
                    "sampler": primary["sampler"],
                    "predictor": primary["predictor"],
                    "method_freeze_status": method_freeze_status,
                    "frozen_before_validation": frozen_before_validation,
                    "heldout": int(metrics["heldout_count"]),
                    "mape_pct": float(metrics["mape_pct"]),
                    "median_ape_pct": float(metrics["median_ape_pct"]),
                    "p95_ape_pct": float(metrics["p95_ape_pct"]),
                    "status": metrics["acceptance_status"],
                    "quality_pass": bool(primary["measurement_quality_pass"]),
                    "overall_pass": bool(primary["overall_pass"]),
                    "evidence": str(path.relative_to(root)),
                }
            )
    return rows, documents


def frozen_accuracy_passed_candidates(documents: list[dict[str, Any]]) -> set[str]:
    """Return candidates with a passing evaluation whose method was pre-frozen.

    Development evaluations remain visible in the report, but cannot promote a
    model merely because a method was tuned against those validation labels.
    """

    return {
        item["candidate_id"]
        for item in documents
        if (
            bool(item["primary"].get("overall_pass"))
            and bool(
                item.get("selection_and_predictor_frozen_before_validation_labels")
            )
        )
    }


def frozen_accuracy_passed_models(documents: list[dict[str, Any]]) -> set[str]:
    return {
        candidate.split("__", 1)[0]
        for candidate in frozen_accuracy_passed_candidates(documents)
    }


def confirmatory_sampler_rows(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten only pre-frozen confirmatory sampler comparisons."""

    rows = []
    for item in documents:
        if item.get("method_freeze_status") != "frozen_before_validation":
            continue
        predictor = item["primary"]["predictor"]
        for sampler, predictors in sorted((item.get("summaries") or {}).items()):
            phases = predictors.get(predictor) or {}
            for phase in ("prefill", "decode"):
                metrics = phases.get(phase)
                if not metrics:
                    continue
                rows.append(
                    {
                        "candidate": item["candidate_id"],
                        "budget": item.get("_report_budget", "unknown"),
                        "sampler": sampler,
                        "predictor": predictor,
                        "phase": phase,
                        "heldout": int(metrics["heldout_count"]),
                        "mape_pct": float(metrics["mape_pct"]),
                        "median_ape_pct": float(metrics["median_ape_pct"]),
                        "p95_ape_pct": float(metrics["p95_ape_pct"]),
                        "max_ape_pct": float(metrics["max_ape_pct"]),
                        "status": metrics["acceptance_status"],
                        "evidence": item.get("_report_evidence", "unknown"),
                    }
                )
    return rows


def passed_candidate_summary_rows(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for item in documents:
        primary = item.get("primary") or {}
        if not (
            primary.get("overall_pass")
            and item.get("selection_and_predictor_frozen_before_validation_labels")
        ):
            continue
        phases = primary.get("by_phase") or {}
        if not all(phase in phases for phase in ("prefill", "decode")):
            continue
        rows.append(
            {
                "candidate": item["candidate_id"],
                "budget": item.get("_report_budget", "unknown"),
                "sampler": primary["sampler"],
                "predictor": primary["predictor"],
                "prefill_mape_pct": float(phases["prefill"]["mape_pct"]),
                "prefill_median_ape_pct": float(phases["prefill"]["median_ape_pct"]),
                "prefill_p95_ape_pct": float(phases["prefill"]["p95_ape_pct"]),
                "decode_mape_pct": float(phases["decode"]["mape_pct"]),
                "decode_median_ape_pct": float(phases["decode"]["median_ape_pct"]),
                "decode_p95_ape_pct": float(phases["decode"]["p95_ape_pct"]),
                "evidence": item.get("_report_evidence", "unknown"),
            }
        )
    return sorted(rows, key=lambda row: str(row["candidate"]))


def _attention_backend_label(value: dict[str, Any] | None) -> str:
    value = value or {}
    backend = str(value.get("backend", "not_observed"))
    details = []
    implementation = value.get("implementation")
    if implementation and implementation != "runtime_version_not_observed":
        details.append(str(implementation))
    indexer = value.get("indexer")
    if indexer and indexer != "not_observed":
        details.append(f"indexer: {indexer}")
    source = value.get("source")
    if source and source not in {
        "not_observed",
        "runtime_log_marker",
        "runtime_log_markers",
    }:
        details.append(f"source: {source}")
    return backend if not details else f"{backend} ({'; '.join(details)})"


def _collective_backend_label(
    communication: dict[str, Any],
    group: str,
    active: bool,
) -> str:
    if not active:
        return "N/A (group inactive)"
    dispatch = (communication.get("group_dispatch_order") or {}).get(group)
    if isinstance(dispatch, list):
        return " -> ".join(str(value) for value in dispatch) + " (ordered dispatch)"
    if isinstance(dispatch, dict) and dispatch.get("inconsistent_observations"):
        return f"INCONSISTENT observations: {dispatch['inconsistent_observations']}"
    return "not observed in probe log"


def _capability_runtime_evidence(
    root: Path,
    path: Path,
    item: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    relative_attempt = path.relative_to(root / "derived").parent
    run_base = root / "runs" / relative_attempt
    run_spec_path = run_base / "control/run-spec.json"
    run_spec = _valid_json(run_spec_path) or {}
    logs = sorted((run_base / "raw/pod-logs").glob("*.log"))
    runtime_evidence = item.get("runtime_evidence")
    if not runtime_evidence and run_spec and logs:
        contracts = load_json(root / "config/backend_contracts.json")
        model_id = str(item["model_id"])
        text = "\n".join(log.read_text(errors="replace") for log in logs)
        runtime_evidence = extract_runtime_evidence(
            text,
            model_id,
            contracts,
            run_spec,
        )
    return run_spec, runtime_evidence or {}, logs


def capability_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / "derived").rglob("capability.json")):
        item = _valid_json(path)
        if not item or "marker_checks" not in item:
            continue
        run_spec, runtime_evidence, logs = _capability_runtime_evidence(
            root, path, item
        )
        model = run_spec.get("model") or {}
        configuration = runtime_evidence.get("configuration") or {}
        topology = configuration.get("topology") or run_spec.get("topology") or {}
        precision = configuration.get("precision") or {}
        backends = runtime_evidence.get("backends") or {}
        attention = backends.get("attention") or {}
        moe = backends.get("moe") or {}
        communication = backends.get("communication") or {}
        validation_scope = runtime_evidence.get("validation_scope") or {}
        tp = int(topology.get("tensor_parallel_size", 1))
        pp = int(topology.get("pipeline_parallel_size", 1))
        dp = int(topology.get("data_parallel_size", 1))
        ep = bool(topology.get("expert_parallel_enabled", False))
        nccl_versions = communication.get("versions") or []
        checks = item.get("marker_checks") or []
        rows.append(
            {
                "candidate": item["candidate_id"],
                "model_id": item["model_id"],
                "model": model.get("served_model_name", item["model_id"]),
                "architecture": configuration.get(
                    "architecture", model.get("architecture", "unknown")
                ),
                "parallel_mode": configuration.get("parallel_mode", "unknown"),
                "world_size": int(topology.get("world_size", tp * pp * dp)),
                "tp": tp,
                "pp": pp,
                "dp": dp,
                "ep": ep,
                "nodes": int(topology.get("nodes", 1)),
                "gpus_per_node": int(
                    topology.get("gpus_per_node", topology.get("world_size", 1))
                ),
                "weight_precision": precision.get(
                    "weights", model.get("weight_precision", "unknown")
                ),
                "kv_cache_precision": precision.get(
                    "kv_cache", model.get("kv_cache_dtype", "unknown")
                ),
                "moe_precision": precision.get(
                    "moe", moe.get("precision", "not_recorded")
                ),
                "activation_precision": precision.get(
                    "activations", "not_separately_recorded"
                ),
                "block_size": configuration.get(
                    "block_size",
                    (run_spec.get("runtime") or {}).get("block_size", "unknown"),
                ),
                "cudagraph": (
                    f"{configuration.get('cudagraph_mode', 'unknown')}, "
                    f"max={configuration.get('max_cudagraph_capture_size', 'unknown')}"
                ),
                "prefill_attention_backend": _attention_backend_label(
                    attention.get("prefill")
                ),
                "decode_attention_backend": _attention_backend_label(
                    attention.get("decode")
                ),
                "moe_backend": (
                    f"{moe.get('backend', 'not_observed')} "
                    f"({moe.get('precision', 'precision not recorded')})"
                ),
                "tp_backend": _collective_backend_label(communication, "tp", tp > 1),
                "pp_backend": _collective_backend_label(communication, "pp", pp > 1),
                "dp_backend": _collective_backend_label(communication, "dp", dp > 1),
                "ep_backend": _collective_backend_label(communication, "ep", ep),
                "communication_runtime": (
                    f"{communication.get('library', 'not_observed')} "
                    f"{', '.join(str(value) for value in nccl_versions) or 'version not observed'}"
                ),
                "validation_level": validation_scope.get("level", "not_recorded"),
                "isolated_backend_microbenchmark": bool(
                    validation_scope.get("isolated_backend_microbenchmark", False)
                ),
                "profiler_kernel_boundary_verified": bool(
                    validation_scope.get("profiler_kernel_boundary_verified", False)
                ),
                "status": item["status"],
                "outcome": item.get("outcome", item["status"]),
                "markers": f"{sum(bool(check.get('pass')) for check in checks)}/{len(checks)}",
                "forwards": int(
                    (item.get("fpm_check") or {}).get("measured_point_count", 0)
                ),
                "evidence": str(path.relative_to(root)),
                "configuration_evidence": (
                    str(
                        (
                            root
                            / "runs"
                            / path.relative_to(root / "derived").parent
                            / "control/run-spec.json"
                        ).relative_to(root)
                    )
                ),
                "backend_log_evidence": ", ".join(
                    str(log.relative_to(root)) for log in logs
                )
                or "missing",
            }
        )
    return rows


def aic_export_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / "derived").rglob("export-manifest.json")):
        item = _valid_json(path)
        if not item or "aic_direct_input" not in item:
            continue
        direct = item["aic_direct_input"]
        companion = item.get("analytical_companion") or {}
        rows.append(
            {
                "iterations": int(direct["iteration_count"]),
                "ranks": int(direct["attention_dp_rank_count"]),
                "wall_time_unit": direct["wall_time_unit"],
                "consumer": direct["consumer"],
                "parquet": companion.get("parquet_status", "unknown"),
                "promotion": item["promotion_status"],
                "evidence": str(path.relative_to(root)),
            }
        )
    return rows


def latest_cluster_preflight(root: Path) -> tuple[Path | None, dict[str, Any] | None]:
    candidates = []
    for path in (root / "inventory/cluster").glob("*/preflight.json"):
        item = _valid_json(path)
        if item and item.get("checked_at_utc"):
            candidates.append((str(item["checked_at_utc"]), path, item))
    if not candidates:
        return None, None
    _, path, item = max(candidates, key=lambda value: value[0])
    return path, item


def metric(value: float) -> str:
    return "unknown" if not math.isfinite(value) else f"{value:.3f}"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def clean(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(clean(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def html_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(value))}</td>" for value in row)
        + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def predictor_name(item: dict[str, Any]) -> str:
    primary = item.get("primary_predictor")
    if primary:
        return str(primary)
    predictor = item.get("predictor")
    if isinstance(predictor, dict):
        return str(predictor.get("name") or "unknown")
    return str(predictor or "unknown")


def validation_summary_rows(root: Path, validation: dict[str, Any]) -> list[list[Any]]:
    dense_source = load_json(root / validation["dense_source"]["path"])
    dense_total = int(dense_source["counts"]["total"])
    rows: list[list[Any]] = []
    for model_id, item in validation["models"].items():
        full = item["full_static_legal"]
        full_total = int(full["counts"]["total"])
        static_cancelled = full.get("static_cancelled_count")
        if static_cancelled is None:
            static_cancelled = dense_total - full_total
        heldout = item.get("heldout_audit") or item.get("heldout_primary")
        if not heldout:
            raise KeyError(f"{model_id} has no heldout validation artifact")
        rows.append(
            [model_id, full["counts"], int(static_cancelled), heldout["counts"]]
        )
    return rows


def sampler_union_summary_rows(root: Path, sampling: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for model_id, design in sampling["models"].items():
        union = design["comparison_union"]
        config = load_json(root / union["path"])
        rows.append(
            [
                model_id,
                int(union["point_count"]),
                config["counts"],
                len(config["required_cudagraph_capture_sizes"]),
            ]
        )
    return rows


def engine_prewarm_summary_rows(root: Path) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for benchmark_path in sorted((root / "runs").rglob("raw/artifacts/benchmark.json")):
        benchmark = _valid_json(benchmark_path)
        prewarm = (benchmark or {}).get("engine_prewarm") or {}
        if not prewarm.get("points"):
            continue
        relative = benchmark_path.relative_to(root / "runs").parts
        candidate_id, stage, attempt_id = relative[:3]
        attempt_root = benchmark_path.parents[2]
        wall_clock = _valid_json(attempt_root / "raw/resource-wall-clock.json") or {}
        aggregate_path = (
            root / "derived" / candidate_id / stage / attempt_id / "aggregate.json"
        )
        aggregate = _valid_json(aggregate_path) or {}
        quality = (aggregate.get("measurement_quality") or {}).get("by_phase") or {}
        points = ", ".join(
            f"{item['point_type']} B={item['batch_size']} "
            f"S={item['suffix_length']} P={item['prefix_length']}"
            for item in prewarm["points"]
        )
        rows.append(
            [
                candidate_id,
                attempt_id,
                points,
                prewarm.get("completed_observations", "unknown"),
                len(benchmark.get("results") or []),
                f"{float((benchmark.get('case_sweep_timing') or {}).get('elapsed_seconds', math.nan)):.3f}",
                f"{float(wall_clock.get('elapsed_seconds', math.nan)):.3f}",
                int((quality.get("prefill") or {}).get("high_cv_points", 0)),
                int((quality.get("decode") or {}).get("high_cv_points", 0)),
                str(benchmark_path.relative_to(root)),
            ]
        )
    return rows


def build(root: Path) -> tuple[str, str, dict[str, Any]]:
    campaign = load_json(root / "config/campaign.json")
    matrix = load_json(root / "manifests/matrix.json")
    sampling = load_json(root / "manifests/sampling_design.json")
    validation = load_json(root / "manifests/validation_design.json")
    confirmatory_freeze_rows = []
    freeze_paths = [root / "manifests/interpolation_method_freeze.json"]
    freeze_paths.extend(sorted((root / "manifests").glob("*_confirmatory_freeze.json")))
    for path in freeze_paths:
        item = _valid_json(path)
        if not item:
            continue
        candidate = item.get("candidate_id")
        if not candidate and item.get("development_evidence"):
            parts = Path(str(item["development_evidence"])).parts
            candidate = (
                parts[1] if len(parts) > 1 and parts[0] == "derived" else "unknown"
            )
        confirmatory_freeze_rows.append(
            [
                candidate or "unknown",
                item.get("confirmatory_budget", item.get("sampler_budget", "unknown")),
                predictor_name(item),
                item.get("frozen_at_utc", "unknown"),
                item.get("status", "unknown"),
                str(path.relative_to(root)),
            ]
        )
    runtime_amendment_rows = []
    for path in sorted((root / "manifests").glob("*_runtime_amendment.json")):
        item = _valid_json(path)
        if not item:
            continue
        change = item.get("change") or {}
        runtime_amendment_rows.append(
            [
                item.get("candidate_id", "unknown"),
                change.get("max_model_len_before", "unknown"),
                change.get("max_model_len_after", "unknown"),
                item.get("reason", "unknown"),
                str(path.relative_to(root)),
            ]
        )
    models = {
        path.stem: load_json(path)
        for path in sorted((root / "config/models").glob("*.json"))
    }
    candidates = candidate_rows(matrix)
    attempts = attempt_rows(root)
    latest_preflight_path, latest_preflight = latest_cluster_preflight(root)
    aggregate_files = aggregate_paths(root)
    aggregates = aggregate_rows(root, aggregate_files)
    timings = resource_timing_rows(root)
    accuracies, accuracy_documents = accuracy_rows(root)
    sampler_comparisons = confirmatory_sampler_rows(accuracy_documents)
    passed_candidate_summaries = passed_candidate_summary_rows(accuracy_documents)
    capabilities = capability_rows(root)
    aic_exports = aic_export_rows(root)
    aic_reader_path = root / "derived/verification/aic-reader-environment.json"
    aic_reader = _valid_json(aic_reader_path) if aic_reader_path.exists() else None
    formal_run_ids = sorted({item["run_id"] for item in aggregates})
    statically_eligible = {
        item["candidate"] for item in candidates if item["static_status"] != "blocked"
    }
    capability_passed = {
        item["candidate"] for item in capabilities if item["status"] == "passed"
    }
    accuracy_passed_candidates = frozen_accuracy_passed_candidates(accuracy_documents)
    accuracy_passed_models = {
        candidate.split("__", 1)[0] for candidate in accuracy_passed_candidates
    }
    complete = (
        statically_eligible <= capability_passed
        and statically_eligible <= accuracy_passed_candidates
    )
    if complete:
        status = "completed"
    elif formal_run_ids:
        status = "measurement_or_analysis_in_progress"
    elif latest_preflight is not None and not bool(latest_preflight.get("pass")):
        status = "measurement_blocked_by_cluster_capacity"
    else:
        status = "awaiting_formal_measurement"
    model_rows = [
        [
            item["display_name"],
            item["architecture"],
            item["weight_precision"],
            f"{item['checkpoint_bytes']:,}",
            f"{item['tensor_layout']['routed_expert_tensor_bytes']:,}",
            f"{item['tensor_layout']['other_tensor_bytes']:,}",
            item["max_position_embeddings"],
            item["runtime_block_size"],
            item["model_path"],
        ]
        for item in models.values()
    ]
    candidate_table_rows = [
        [
            row[name]
            for name in (
                "candidate",
                "mode",
                "W",
                "TP",
                "PP",
                "DP",
                "EP",
                "residency_gib",
                "static_status",
                "reason",
            )
        ]
        for row in candidates
    ]
    attempt_table_rows = [
        [
            row[name]
            for name in (
                "attempt",
                "run_id",
                "status",
                "pod_or_gpu",
                "classification",
                "evidence",
            )
        ]
        for row in attempts
    ]
    aggregate_table_rows = [
        [
            row[name]
            for name in (
                "run_id",
                "candidate",
                "stage",
                "points",
                "cancelled",
                "high_cv",
                "evidence",
            )
        ]
        for row in aggregates
    ]
    timing_table_rows = [
        [
            row["run_id"],
            row["candidate"],
            row["stage"],
            f"{row['elapsed_seconds']:.3f}",
            row["started"],
            row["finished"],
            row["evidence"],
        ]
        for row in timings
    ]
    capability_configuration_table_rows = [
        [
            row["candidate"],
            row["model"],
            row["architecture"],
            row["parallel_mode"],
            row["world_size"],
            row["tp"],
            row["pp"],
            row["dp"],
            row["ep"],
            f"{row['nodes']} x {row['gpus_per_node']}",
            row["weight_precision"],
            row["kv_cache_precision"],
            row["moe_precision"],
            row["activation_precision"],
            row["block_size"],
            row["cudagraph"],
            row["configuration_evidence"],
        ]
        for row in capabilities
    ]
    capability_compute_backend_table_rows = [
        [
            row["candidate"],
            row["prefill_attention_backend"],
            row["decode_attention_backend"],
            row["moe_backend"],
            row["markers"],
            row["forwards"],
            row["status"],
            row["backend_log_evidence"],
        ]
        for row in capabilities
    ]
    capability_communication_table_rows = [
        [
            row["candidate"],
            row["tp_backend"],
            row["ep_backend"],
            row["dp_backend"],
            row["pp_backend"],
            row["communication_runtime"],
            row["validation_level"],
            row["isolated_backend_microbenchmark"],
            row["profiler_kernel_boundary_verified"],
            row["outcome"],
            row["evidence"],
        ]
        for row in capabilities
    ]
    accuracy_table_rows = [
        [
            row["candidate"],
            row["validation_stage"],
            row["phase"],
            row["sampler"],
            row["predictor"],
            row["method_freeze_status"],
            row["heldout"],
            metric(row["mape_pct"]),
            metric(row["median_ape_pct"]),
            metric(row["p95_ape_pct"]),
            row["status"],
            row["quality_pass"],
            row["overall_pass"],
            row["evidence"],
        ]
        for row in accuracies
    ]
    sampler_comparison_table_rows = [
        [
            row["candidate"],
            row["budget"],
            row["sampler"],
            row["phase"],
            row["heldout"],
            metric(row["mape_pct"]),
            metric(row["median_ape_pct"]),
            metric(row["p95_ape_pct"]),
            metric(row["max_ape_pct"]),
            row["status"],
            row["evidence"],
        ]
        for row in sampler_comparisons
    ]
    passed_candidate_table_rows = [
        [
            row["candidate"],
            row["budget"],
            metric(row["prefill_mape_pct"]),
            metric(row["prefill_median_ape_pct"]),
            metric(row["prefill_p95_ape_pct"]),
            metric(row["decode_mape_pct"]),
            metric(row["decode_median_ape_pct"]),
            metric(row["decode_p95_ape_pct"]),
            row["evidence"],
        ]
        for row in passed_candidate_summaries
    ]
    aic_export_table_rows = [
        [
            row[name]
            for name in (
                "iterations",
                "ranks",
                "wall_time_unit",
                "consumer",
                "parquet",
                "promotion",
                "evidence",
            )
        ]
        for row in aic_exports
    ]
    validation_rows = validation_summary_rows(root, validation)
    sampler_union_rows = sampler_union_summary_rows(root, sampling)
    engine_prewarm_rows = engine_prewarm_summary_rows(root)
    total_resource_seconds = (
        sum(item["elapsed_seconds"] for item in timings) if timings else None
    )
    timing_by_stage: dict[str, float] = {}
    for item in timings:
        timing_by_stage[item["stage"]] = (
            timing_by_stage.get(item["stage"], 0.0) + item["elapsed_seconds"]
        )
    timing_stage_table_rows = [
        [stage, sum(item["stage"] == stage for item in timings), f"{seconds:.3f}"]
        for stage, seconds in sorted(timing_by_stage.items())
    ]
    full_resource_seconds = sum(
        item["elapsed_seconds"] for item in timings if item["stage"] == "full"
    )
    full_resource_seconds_value = (
        full_resource_seconds
        if any(item["stage"] == "full" for item in timings)
        else None
    )
    charts = visualization_payloads(aggregate_files)
    chart_html = render_visualizations(charts)
    eligible_nodes = (
        None
        if latest_preflight is None
        else latest_preflight.get("eligible_node_count")
    )
    cluster_gate_text = (
        "No cluster preflight has been captured."
        if latest_preflight is None
        else (
            f"Latest corrected preflight `{latest_preflight_path.relative_to(root)}` reports "
            f"eligible nodes={eligible_nodes}, pass={latest_preflight.get('pass')}."
        )
    )
    result_text = (
        "All statically eligible candidates have passing capability evidence and both models have a passing frozen accuracy evaluation."
        if complete
        else (
            f"{len(formal_run_ids)} formal run(s) are available. "
            f"Frozen confirmatory candidate passes: {len(accuracy_passed_candidates)} "
            f"({', '.join(sorted(accuracy_passed_candidates)) or 'none'}); "
            "remaining topology/model gates are still open."
            if formal_run_ids
            else (
                "No formal GLM-5.2 or MiniMax-M3 FPM latency has been collected. The corrected cluster gate currently has no eligible B200 capacity, so no reserved-node taint or DRA claim was bypassed."
                if latest_preflight is not None and not latest_preflight.get("pass")
                else "No formal GLM-5.2 or MiniMax-M3 FPM latency has been collected yet."
            )
        )
    )
    collection_time_text = (
        "unknown (no successful formal resource-wall-clock artifact)"
        if total_resource_seconds is None
        else f"{total_resource_seconds:.3f} s across {len(timings)} successful formal run(s)"
    )
    completed_capability_ids = (
        ", ".join(row["candidate"] for row in capabilities) or "none"
    )
    capability_scope_text = (
        f"Completed capability probes in the current evidence set: {completed_capability_ids}. "
        "A matrix candidate absent from these tables has no completed backend evidence and "
        "must not inherit a backend result from another world size, model, or topology."
    )
    generated = utc_now()
    method_freeze_path = root / "manifests/interpolation_method_freeze.json"
    method_freeze = (
        _valid_json(method_freeze_path) if method_freeze_path.exists() else None
    )
    markdown = f"""# GLM-5.2 / MiniMax-M3 B200 FPM campaign report

Generated: `{generated}`<br>
Campaign status: `{status}`

## Executive result

The reusable campaign implementation covers static design, model inventory, runtime/backend contracts, guarded cluster lifecycle, immutable evidence capture, DP-rank aggregation, statistical interpolation, draft AIC export, and standalone reporting. {result_text}

Infrastructure-only attempts do **not** count as model capability failures. A capability result requires a successful nonempty FPM aggregate and backend-marker checks. Every recorded attempt is paired with label-scoped cleanup evidence; the asset inventory separately verifies raw evidence is read-only.

{md_table(["Candidate", "Budget", "Prefill MAPE %", "Prefill Median %", "Prefill P95 %", "Decode MAPE %", "Decode Median %", "Decode P95 %", "Evidence"], passed_candidate_table_rows) if passed_candidate_table_rows else "No candidate has a frozen confirmatory pass."}

## Evidence boundary

- FPM latency means Dynamo scheduler `schedule` to `update_from_output` engine wall time, not kernel-only or request end-to-end time.
- Prefill uses real vLLM requests at `P=0`; decode uses deterministic synthetic external KV history.
- DEP `B` is local per attention-DP rank; exported `global_B = B × DP`. Topology latency is max rank wall-time per repeat, then the median of those maxima.
- Component timing cannot be inferred from FPM. Attention/MoE/communication backend claims require runtime log markers, successful forwards, and representative profiler evidence for kernel-boundary claims.
- Raw evidence and model-cache mounts are read-only. Model weights are referenced, never copied.

## Model inventory

{md_table(["Model", "Runtime architecture", "Weights", "Checkpoint bytes", "Routed-expert bytes", "Other tensor bytes", "Max positions", "Block", "Shared path"], model_rows)}

The observed MiniMax checkpoint differs from the current AIC local config: the runtime artifact is `MiniMaxM3SparseForConditionalGeneration` with a text context of 524288, so its dense legal set is 292 points rather than blindly reusing all 294 GLM coordinates.

The memory gate parses safetensors headers rather than treating DEP as full-checkpoint replication. Exact routed-expert bytes are divided by the pinned vLLM EP group (`TP×DP` for this campaign); non-routed bytes follow TP/PP partitioning. This cancels only deterministic lower-bound OOMs. Static passes still require real model-load and KV-capacity probes because allocator, kernels, temporary buffers, and TP/PP imbalance are not peak-modeled.

## Frozen sampling and validation

- Sampling freeze: `{sampling["design_freeze_id"]}`.
- Interpolation freeze: `{method_freeze.get("frozen_at_utc", "missing") if method_freeze else "missing"}` with status `{method_freeze.get("status", "missing") if method_freeze else "missing"}` (`manifests/interpolation_method_freeze.json`).
- Sparse coordinate selection uses neither validation latency labels nor a model-specific latency surface. The aligned confirmatory Job deliberately measures the already-frozen sparse coordinates and validation coordinates together to remove cross-Job drift.
- The frozen primary budget is 96 points per model: 48 Prefill and 48 Decode, below the one-half dense-candidate cap.
- Primary selection is boundary/landmark anchors + Halton candidate generation + workload-space maximin.
- The frozen primary predictor is a 12-neighbor, target-centered local quadratic fit of log latency. Neighbor selection uses normalized `(log B, log L, log B×L)` workload distance, inverse-distance weights, and a fixed `0.001` ridge on non-intercept terms. It is a deterministic statistical interpolator, not an ML model.
- Comparisons retain workload log-latency IDW-4, raw-latency 2-D IDW-4, and regime-aware log IDW-4.

The collection runs the frozen comparison union once. Actual union sizes are below; the timing gate uses these manifest-derived counts and a capture-scaled conservative bound.

{md_table(["Model", "Selected budget", "Unique union counts", "Capture sizes"], sampler_union_rows)}

{md_table(["Model", "Full legal", "Static cancellations", "Frozen audit"], validation_rows)}

{md_table(["Candidate", "Budget", "Predictor", "Frozen at UTC", "Status", "Evidence"], confirmatory_freeze_rows)}

{md_table(["Candidate", "Old max model len", "New max model len", "Reason", "Evidence"], runtime_amendment_rows) if runtime_amendment_rows else "No post-freeze runtime-capacity amendment was required."}

## Backend contract from pinned runtime code

- GLM-5.2/SM100: sparse decode backend `FLASHINFER_MLA_SPARSE`, prefill backend `FLASH_ATTN MLA`, block size 64, and NVFP4 MoE backend marker `FLASHINFER_TRTLLM`.
- MiniMax-M3/SM100: native sparse prefill uses MSA for index scoring and sparse attention; decode intentionally uses Triton fused indexer + split-K attention. Block size is 128. Sparse attention is an eager break outside the surrounding CUDA graph.
- Source paths and SHA-256 values are frozen in `config/backend_contracts.json` against image `{campaign["runtime"]["image"]}`.

## Validated experiment configuration and Backend evidence

{capability_scope_text}

Precision fields are not interchangeable: `Weights` is checkpoint weight format, `KV cache` is cache storage format, `MoE compute` is the routed-expert backend format, and activation precision was not separately recorded by these artifacts. `TP/EP/DP/PP dispatch` is the ordered vLLM backend dispatch list observed in the probe log; it is not a claim that one entry handles every collective. `N/A` means the group was inactive in that topology, while `not observed` means evidence is missing.

### Experiment configuration

{md_table(["Candidate", "Model", "Architecture", "Mode", "W", "TP", "PP", "DP", "EP", "Nodes x GPU", "Weights", "KV cache", "MoE compute", "Activations", "Block", "CUDA graph", "Configuration evidence"], capability_configuration_table_rows) if capability_configuration_table_rows else "No model capability probe has completed; configuration is unknown."}

### Attention and MoE Backends

{md_table(["Candidate", "Prefill Attention BE", "Decode Attention BE", "MoE BE", "Markers", "FPM forwards", "Status", "Runtime-log evidence"], capability_compute_backend_table_rows) if capability_compute_backend_table_rows else "No runtime Backend evidence exists."}

For GLM-5.2, `FLASH_ATTN_MLA (FA2)` means the runtime selected the FlashAttention MLA Prefill Backend and explicitly logged that FA4 was unsupported for `head_size=256`, so execution fell back to FA2.

### Communication Backends and validation level

{md_table(["Candidate", "TP dispatch", "EP dispatch", "DP dispatch", "PP dispatch", "Communication runtime", "Validation level", "Isolated BE microbench", "Profiler boundary verified", "Outcome", "Capability evidence"], capability_communication_table_rows) if capability_communication_table_rows else "No communication Backend evidence exists."}

`integrated_FPM_forward_plus_runtime_log_markers` means the complete model Forward ran and the Backend selection appeared in its runtime log. It does **not** mean that Attention, MoE, or communication was independently microbenchmarked, nor that an Nsight trace verified exact kernel boundaries.

## Candidate matrix

{md_table(["Candidate", "Mode", "W", "TP", "PP", "DP", "EP", "Residency GiB/GPU", "Static status", "Reason"], candidate_table_rows)}

## Attempts and cleanup

{md_table(["Attempt", "Run ID", "Status", "Pod/GPU", "Classification", "Evidence"], attempt_table_rows) if attempt_table_rows else "No attempts recorded."}

## Formal aggregate inventory

{md_table(["Run ID", "Candidate", "Stage", "Points", "Cancelled", "High-CV", "Evidence"], aggregate_table_rows) if aggregate_table_rows else "No formal aggregate exists."}

## Resource wall-clock

Total successful collection wall-clock: **{collection_time_text}**. This is the sum of each LWS creation-to-last-result-writer-success duration; it is not GPU kernel time. A full-sweep-only total is `{f"{full_resource_seconds_value:.3f} s" if full_resource_seconds_value is not None else "unknown"}`.

{md_table(["Run ID", "Candidate", "Stage", "Seconds", "Started", "Finished", "Evidence"], timing_table_rows) if timing_table_rows else "No successful formal resource-wall-clock artifact exists."}

{md_table(["Stage", "Successful runs", "Seconds"], timing_stage_table_rows) if timing_stage_table_rows else "No timing stage summary exists."}

## Single-Engine prewarm experiments

{md_table(["Candidate", "Attempt", "Prewarm", "Completed prewarm", "Formal points", "Sweep s", "Job s", "Prefill high-CV", "Decode high-CV", "Evidence"], engine_prewarm_rows) if engine_prewarm_rows else "No Engine-level prewarm experiment exists."}

Engine prewarm observations are explicitly excluded from both the formal result count and case-sweep timing. A successful 177-point run can still fail the measurement-quality gate when too many per-point five-repeat CV values exceed 10%.

## Current cluster gate

{cluster_gate_text}

## Accuracy and timing status

{md_table(["Candidate", "Validation stage", "Phase", "Sampler", "Predictor", "Method status", "Held-out", "MAPE %", "Median APE %", "P95 APE %", "Status", "Quality", "Overall", "Evidence"], accuracy_table_rows) if accuracy_table_rows else "No formal accuracy evaluation exists, so MAPE, Median APE, P95 APE, CV quality, and pass/fail are **unknown**, not zero."}

Accuracy may be promoted only when the selection and predictor were frozen before the validation labels, with at least 32 non-overlapping held-out points per phase and thresholds `MAPE < {campaign["accuracy"]["mape_pct_lt"]}%`, `P95 APE < {campaign["accuracy"]["p95_ape_pct_lt"]}%`. Median APE is diagnostic only.

### Frozen confirmatory sampler comparison

{md_table(["Candidate", "Budget", "Sampler", "Phase", "Held-out", "MAPE %", "Median APE %", "P95 APE %", "Max APE %", "Status", "Evidence"], sampler_comparison_table_rows) if sampler_comparison_table_rows else "No pre-frozen confirmatory sampler comparison exists."}

## AIC format

The direct consumer contract is frozen in `config/aic_fpm_contract.json` against AIC commit `2cd0c07f2dd8ef0efa7e3ba4cfafe04d7b087413`. `aic_export.py` emits the nested Dynamo FPM v1 iterations consumed by `RustForwardPassPerfModel.tune_with_fpms()`, preserving one FPM per attention-DP rank and measured repeat; `wall_time` remains seconds. `scripts/tune_aic_from_export.py` is the executable reader round-trip.

The flat `fpm_forward_perf` JSONL/CSV/optional-Parquet files are analytical companions, **not** AIC's direct tuning input. They retain model/topology/phase/local-global batch/ISL/step/capture/repeat/rank statistics. AIC's native base estimate preserves Prefill B/S through `num_prefill_requests` and per-request length, but its current correction/regression feature for Prefill is only `sum_prefill_tokens`; if native compilation falls back to regression, shapes with equal `B×S` become indistinguishable. Promotion remains gated until both models have capability and accuracy passes.

Local compiled-consumer availability: `{aic_reader["status"] if aic_reader else "not_checked"}` ({aic_reader.get("exception", "no import error") if aic_reader else "no environment evidence"}). Source/hash contract and export-shape tests pass, but an actual Rust consumer round-trip must remain unclaimed until the compiled `aiconfigurator_core` module is installed and a formal export exists.

{md_table(["Iterations", "DP ranks", "Wall-time unit", "Consumer", "Parquet", "Promotion", "Evidence"], aic_export_table_rows) if aic_export_table_rows else "No AIC export exists because no candidate has passed the formal accuracy gate."}

## Reproduction entry points

```bash
python3 scripts/bootstrap_campaign.py
python3 scripts/preflight.py --all
bash scripts/run_tests.sh
python3 scripts/inventory_assets.py
```

When capacity becomes available, create a fresh run-spec and call `scripts/execute_stage.sh`; do not reuse attempts 1-3. The controller captures evidence before `scripts/cleanup_run.sh` and verifies no run-labeled object remains.
"""
    html_candidate = html_table(
        [
            "Candidate",
            "Mode",
            "W",
            "TP",
            "PP",
            "DP",
            "EP",
            "Residency GiB/GPU",
            "Static status",
            "Reason",
        ],
        candidate_table_rows,
    )
    html_attempt = (
        html_table(
            ["Attempt", "Run ID", "Status", "Pod/GPU", "Classification", "Evidence"],
            attempt_table_rows,
        )
        if attempt_table_rows
        else "<p>No attempts recorded.</p>"
    )
    html_aggregate = (
        html_table(
            [
                "Run ID",
                "Candidate",
                "Stage",
                "Points",
                "Cancelled",
                "High-CV",
                "Evidence",
            ],
            aggregate_table_rows,
        )
        if aggregate_table_rows
        else "<p>No formal aggregate exists.</p>"
    )
    html_timing = (
        html_table(
            [
                "Run ID",
                "Candidate",
                "Stage",
                "Seconds",
                "Started",
                "Finished",
                "Evidence",
            ],
            timing_table_rows,
        )
        if timing_table_rows
        else "<p>No successful formal resource-wall-clock artifact exists.</p>"
    )
    html_capability_configuration = (
        html_table(
            [
                "Candidate",
                "Model",
                "Architecture",
                "Mode",
                "W",
                "TP",
                "PP",
                "DP",
                "EP",
                "Nodes x GPU",
                "Weights",
                "KV cache",
                "MoE compute",
                "Activations",
                "Block",
                "CUDA graph",
                "Configuration evidence",
            ],
            capability_configuration_table_rows,
        )
        if capability_configuration_table_rows
        else "<p>No model capability probe has completed; configuration is unknown.</p>"
    )
    html_capability_compute = (
        html_table(
            [
                "Candidate",
                "Prefill Attention BE",
                "Decode Attention BE",
                "MoE BE",
                "Markers",
                "FPM forwards",
                "Status",
                "Runtime-log evidence",
            ],
            capability_compute_backend_table_rows,
        )
        if capability_compute_backend_table_rows
        else "<p>No runtime Backend evidence exists.</p>"
    )
    html_capability_communication = (
        html_table(
            [
                "Candidate",
                "TP dispatch",
                "EP dispatch",
                "DP dispatch",
                "PP dispatch",
                "Communication runtime",
                "Validation level",
                "Isolated BE microbench",
                "Profiler boundary verified",
                "Outcome",
                "Capability evidence",
            ],
            capability_communication_table_rows,
        )
        if capability_communication_table_rows
        else "<p>No communication Backend evidence exists.</p>"
    )
    html_accuracy = (
        html_table(
            [
                "Candidate",
                "Validation stage",
                "Phase",
                "Sampler",
                "Predictor",
                "Method status",
                "Held-out",
                "MAPE %",
                "Median APE %",
                "P95 APE %",
                "Status",
                "Quality",
                "Overall",
                "Evidence",
            ],
            accuracy_table_rows,
        )
        if accuracy_table_rows
        else "<p>No formal accuracy evaluation exists; values are unknown, not zero.</p>"
    )
    html_sampler_comparison = (
        html_table(
            [
                "Candidate",
                "Budget",
                "Sampler",
                "Phase",
                "Held-out",
                "MAPE %",
                "Median APE %",
                "P95 APE %",
                "Max APE %",
                "Status",
                "Evidence",
            ],
            sampler_comparison_table_rows,
        )
        if sampler_comparison_table_rows
        else "<p>No pre-frozen confirmatory sampler comparison exists.</p>"
    )
    html_passed_candidates = (
        html_table(
            [
                "Candidate",
                "Budget",
                "Prefill MAPE %",
                "Prefill Median %",
                "Prefill P95 %",
                "Decode MAPE %",
                "Decode Median %",
                "Decode P95 %",
                "Evidence",
            ],
            passed_candidate_table_rows,
        )
        if passed_candidate_table_rows
        else "<p>No candidate has a frozen confirmatory pass.</p>"
    )
    html_timing_stage = (
        html_table(["Stage", "Successful runs", "Seconds"], timing_stage_table_rows)
        if timing_stage_table_rows
        else "<p>No timing stage summary exists.</p>"
    )
    html_aic_export = (
        html_table(
            [
                "Iterations",
                "DP ranks",
                "Wall-time unit",
                "Consumer",
                "Parquet",
                "Promotion",
                "Evidence",
            ],
            aic_export_table_rows,
        )
        if aic_export_table_rows
        else "<p>No AIC export exists because no candidate has passed the formal accuracy gate.</p>"
    )
    html_report = f"""<!doctype html><html><head><meta charset="utf-8"><title>GLM-5.2 / MiniMax-M3 FPM campaign</title><style>
body{{font-family:Inter,ui-sans-serif,system-ui,sans-serif;margin:0;background:#f4f6f8;color:#17202a}}main{{max-width:1500px;margin:auto;padding:32px}}h1{{margin-bottom:4px}}h2{{margin-top:34px;border-bottom:2px solid #d8dee6;padding-bottom:8px}}.status{{display:inline-block;background:#fff3cd;color:#664d03;padding:8px 12px;border-radius:8px}}.card,.chart-card{{background:white;border:1px solid #d8dee6;border-radius:12px;padding:18px;margin:16px 0;box-shadow:0 2px 8px #0000000a;overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;background:white}}th,td{{border:1px solid #d8dee6;padding:7px;text-align:left;vertical-align:top}}th{{background:#edf2f7;position:sticky;top:0}}code{{background:#edf2f7;padding:2px 5px;border-radius:4px}}.ok{{color:#146c43}}.warn{{color:#9a6700}}ul{{line-height:1.55}}canvas{{max-width:100%;height:auto;border:1px solid #e3e8ee;border-radius:8px}}</style></head><body><main>
<h1>GLM-5.2 / MiniMax-M3 B200 FPM campaign</h1><p>Generated <code>{html.escape(generated)}</code></p><p class="status">{html.escape(status)}</p>
<div class="card"><h2>Executive result</h2><p>The campaign implementation and offline gates are in place. {html.escape(result_text)}</p><p>Successful collection wall-clock: <b>{html.escape(collection_time_text)}</b>.</p></div>{html_passed_candidates}
<h2>Evidence boundary</h2><ul><li>FPM is schedule-to-update engine wall time, not kernel-only or request E2E.</li><li>Prefill is native P=0 requests; Decode uses synthetic external KV.</li><li>DEP uses local B, global B=B×DP, and max-rank-per-repeat aggregation.</li><li>Raw evidence is read-only; model weights are referenced, not copied.</li></ul>
<h2>Model inventory</h2>{html_table(["Model", "Runtime architecture", "Weights", "Checkpoint bytes", "Routed-expert bytes", "Other tensor bytes", "Max positions", "Block", "Shared path"], model_rows)}<div class="card"><p>DEP memory preflight uses exact safetensors header bytes and the pinned vLLM EP ownership rule. It cancels deterministic lower-bound OOMs only; model-load and KV-capacity probes remain mandatory.</p></div>
<h2>Frozen validation</h2><div class="card"><p>Sampling freeze: <code>{html.escape(sampling["design_freeze_id"])}</code>.</p><p>Interpolation freeze: <code>{html.escape(method_freeze.get("frozen_at_utc", "missing") if method_freeze else "missing")}</code>, status <code>{html.escape(method_freeze.get("status", "missing") if method_freeze else "missing")}</code>.</p></div>{html_table(["Model", "Full legal", "Static cancellations", "Frozen audit"], validation_rows)}{html_table(["Candidate", "Budget", "Predictor", "Frozen at UTC", "Status", "Evidence"], confirmatory_freeze_rows)}{html_table(["Candidate", "Old max model len", "New max model len", "Reason", "Evidence"], runtime_amendment_rows) if runtime_amendment_rows else "<p>No post-freeze runtime-capacity amendment was required.</p>"}
<h2>Sparse collection cost</h2>{html_table(["Model", "Selected budget", "Unique union counts", "Capture sizes"], sampler_union_rows)}<div class="card"><p>The timing gate uses the manifest-derived comparison union and its actual point count; the report does not assume legacy hard-coded sampler budgets.</p></div>
<h2>Backend contract</h2><div class="card"><p><b>GLM-5.2:</b> SM100 FlashInfer sparse MLA Decode, FlashAttention MLA Prefill, block 64, NVFP4 FlashInfer TRTLLM MoE.</p><p><b>MiniMax-M3:</b> MSA Prefill; intentional Triton Decode; block 128; sparse kernels execute at an eager break outside the surrounding graph.</p></div>
<h2>Validated experiment configuration and Backend evidence</h2><div class="card"><p>{html.escape(capability_scope_text)}</p><p><code>Weights</code>, <code>KV cache</code>, and <code>MoE compute</code> name different precision domains; activation precision was not separately recorded. Communication values are ordered vLLM dispatch lists, not a claim that one entry handles every collective. <code>N/A</code> means inactive; <code>not observed</code> means missing evidence.</p></div>
<h3>Experiment configuration</h3>{html_capability_configuration}
<h3>Attention and MoE Backends</h3>{html_capability_compute}<div class="card"><p>For GLM-5.2, <code>FLASH_ATTN_MLA (FA2)</code> records the runtime fallback from unsupported FA4 at <code>head_size=256</code>.</p></div>
<h3>Communication Backends and validation level</h3>{html_capability_communication}<div class="card"><p><code>integrated_FPM_forward_plus_runtime_log_markers</code> proves a complete model Forward plus runtime Backend-selection markers. It is not an isolated component microbenchmark or an Nsight kernel-boundary verification.</p></div>
<h2>Candidate matrix</h2>{html_candidate}
<h2>Attempts and cleanup</h2>{html_attempt}
<h2>Formal aggregate inventory</h2>{html_aggregate}
<h2>Resource wall-clock</h2>{html_timing}{html_timing_stage}
<h2>Single-Engine prewarm experiments</h2>{html_table(["Candidate", "Attempt", "Prewarm", "Completed prewarm", "Formal points", "Sweep s", "Job s", "Prefill high-CV", "Decode high-CV", "Evidence"], engine_prewarm_rows) if engine_prewarm_rows else "<p>No Engine-level prewarm experiment exists.</p>"}<div class="card"><p>Engine prewarm observations are excluded from the formal result count and case-sweep timing. A complete sweep still fails measurement quality when too many points have five-repeat CV above 10%.</p></div>
<h2>Current cluster gate</h2><div class="card"><p>{html.escape(cluster_gate_text)}</p></div>
<h2>Accuracy</h2>{html_accuracy}<div class="card"><p>Promotion requires a method frozen before validation labels, MAPE &lt;{campaign["accuracy"]["mape_pct_lt"]}%, P95 APE &lt;{campaign["accuracy"]["p95_ape_pct_lt"]}%, at least 32 non-overlapping held-out points per phase, and a passing measurement-quality gate. Median APE is diagnostic only.</p></div>
<h3>Frozen confirmatory sampler comparison</h3>{html_sampler_comparison}
<h2>Measured latency surfaces</h2>{chart_html}
<h2>AIC format</h2><div class="card"><p>The direct export is nested Dynamo FPM v1 consumed by <code>RustForwardPassPerfModel.tune_with_fpms()</code>; one object is retained per measured repeat and attention-DP rank, with <code>wall_time</code> in seconds. The flat JSONL/CSV/optional-Parquet table is analysis-only.</p><p class="warn">Current AIC native correction/regression uses only <code>sum_prefill_tokens</code> for Prefill. Native base estimation still preserves B/S, but regression fallback cannot distinguish equal B×S shapes.</p><p>Local compiled consumer: <code>{html.escape(aic_reader["status"] if aic_reader else "not_checked")}</code>. Source/hash and export-shape tests pass; the Rust reader round-trip remains pending when the compiled module is unavailable.</p><p>Contracts: <code>config/aic_fpm_contract.json</code> and <code>config/schemas/aic_fpm_tuning_iterations_v1.schema.json</code>. Promotion waits for a capability + accuracy pass from both models.</p></div>{html_aic_export}
<h2>Assets</h2><p>See <code>inventory/assets.jsonl</code> and <code>inventory/SHA256SUMS</code>; these are regenerated after this report so the report itself is indexed.</p>
</main></body></html>"""
    summary = {
        "schema_version": 1,
        "generated_at": generated,
        "campaign_id": campaign["campaign_id"],
        "status": status,
        "formal_measurement_run_count": len(formal_run_ids),
        "formal_aggregate_artifact_count": len(aggregates),
        "attempt_count": len(attempts),
        "eligible_cluster_nodes": eligible_nodes,
        "matrix": {
            "candidates": len(candidates),
            "static_eligible": sum(
                row["static_status"] != "blocked" for row in candidates
            ),
            "static_blocked": sum(
                row["static_status"] == "blocked" for row in candidates
            ),
            "capability_passed": len(capability_passed),
            "accuracy_passed": len(accuracy_passed_candidates),
        },
        "capability_evidence": {
            "completed_candidate_count": len(capabilities),
            "completed_candidates": [row["candidate"] for row in capabilities],
            "rows": capabilities,
            "dispatch_semantics": "ordered_vllm_backend_dispatch_list",
            "validation_level": "integrated_FPM_forward_plus_runtime_log_markers",
        },
        "sampling_freeze_id": sampling["design_freeze_id"],
        "validation_freeze_id": validation["freeze_id"],
        "confirmatory_freeze_count": len(confirmatory_freeze_rows),
        "runtime_amendment_count": len(runtime_amendment_rows),
        "engine_prewarm_run_count": len(engine_prewarm_rows),
        "accuracy": {
            "evaluation_count": len(accuracy_documents),
            "frozen_evaluation_count": sum(
                bool(
                    item.get("selection_and_predictor_frozen_before_validation_labels")
                )
                for item in accuracy_documents
            ),
            "development_evaluation_count": sum(
                not bool(
                    item.get("selection_and_predictor_frozen_before_validation_labels")
                )
                for item in accuracy_documents
            ),
            "passed_models": sorted(accuracy_passed_models),
            "passed_candidates": sorted(accuracy_passed_candidates),
            "passed_candidate_summary": passed_candidate_summaries,
            "rows": accuracies,
            "confirmatory_sampler_comparison": sampler_comparisons,
        }
        if accuracy_documents
        else None,
        "resource_wall_clock": {
            "successful_run_count": len(timings),
            "total_seconds": total_resource_seconds,
            "full_sweep_seconds": full_resource_seconds_value,
            "by_stage_seconds": timing_by_stage,
            "scope": "sum_of_lws_creation_to_last_result_writer_success",
        },
        "latency_surface_count": len(charts),
        "aic_export_count": len(aic_exports),
        "aic_compiled_reader_status": None
        if aic_reader is None
        else aic_reader["status"],
        "cleanup_proofs": len(list((root / "inventory/cleanup").glob("*.txt"))),
        "limitations": [
            *([] if formal_run_ids else ["No formal model FPM measurement yet."]),
            *(
                []
                if latest_preflight is None or latest_preflight.get("pass")
                else [
                    "Latest recorded capacity check has no node set satisfying its requested topology."
                ]
            ),
            *(
                []
                if set(models) <= accuracy_passed_models
                else [
                    "AIC format remains draft until both models pass capability and accuracy gates."
                ]
            ),
        ],
    }
    return markdown, html_report, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    args = parser.parse_args()
    markdown, html_report, summary = build(args.root)
    reports = args.root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "campaign-report.md").write_text(markdown)
    (reports / "campaign-report.html").write_text(html_report)
    write_json(reports / "campaign-summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
