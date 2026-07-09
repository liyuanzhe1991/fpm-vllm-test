from __future__ import annotations

import argparse
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, utc_now, write_json


W4_CANDIDATE_RE = re.compile(
    r"^glm52_(?P<precision>nvfp4|fp8)__(?P<mode>tp|tep|dep|pp)__w4__"
)


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root))


def _href(root: Path, path: Path, label: str | None = None) -> str:
    relative = _relative(root, path)
    return (
        f'<a href="../{html.escape(relative, quote=True)}">'
        f"{html.escape(label or relative)}</a>"
    )


def _seconds(value: float | None) -> str:
    if value is None:
        return "—"
    minutes, seconds = divmod(float(value), 60.0)
    if minutes < 1:
        return f"{seconds:.1f}s"
    if minutes < 60:
        return f"{int(minutes)}m {seconds:04.1f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h {minutes:02d}m {seconds:04.1f}s"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{float(value):.2f}%"


def _status_badge(status: str, label: str | None = None) -> str:
    css = {
        "passed": "ok",
        "accuracy_pass_quality_fail": "warn",
        "failed": "bad",
        "blocked": "bad",
        "pending": "pending",
        "not_run": "pending",
    }.get(status, "pending")
    return f'<span class="badge {css}">{html.escape(label or status)}</span>'


def _table(headers: list[str], rows: list[list[str]], css: str = "") -> str:
    head = "".join(f"<th>{html.escape(item)}</th>" for item in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{item}</td>" for item in row) + "</tr>" for row in rows
    )
    return (
        f'<div class="table-wrap {css}"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _shape_length(shape: dict[str, Any]) -> int:
    if shape["point_type"] == "prefill":
        return int(shape["suffix_length"])
    return int(shape["prefix_length"])


def group_points(
    shapes: list[dict[str, Any]], phase: str
) -> list[tuple[int, list[int]]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for shape in shapes:
        if shape.get("point_type") != phase:
            continue
        grouped[int(shape["batch_size"])].append(_shape_length(shape))
    return [(batch, sorted(set(lengths))) for batch, lengths in sorted(grouped.items())]


def _point_groups_html(shapes: list[dict[str, Any]], phase: str) -> str:
    axis = "S" if phase == "prefill" else "P"
    groups = group_points(shapes, phase)
    return "".join(
        f'<div class="point-row"><b>B={batch}</b><span>{axis}='
        f"{html.escape(', '.join(str(value) for value in lengths))}</span></div>"
        for batch, lengths in groups
    )


def _decode_sampled_points_html(points: dict[str, list[int]]) -> str:
    return "".join(
        f'<div class="point-row"><b>B={html.escape(str(batch))}</b><span>P='
        f"{html.escape(', '.join(str(value) for value in sorted(prefixes)))}</span></div>"
        for batch, prefixes in sorted(points.items(), key=lambda item: int(item[0]))
    )


def _find_one(root: Path, pattern: str) -> Path:
    paths = sorted(root.glob(pattern))
    if len(paths) != 1:
        raise RuntimeError(f"expected one path for {pattern}, found {len(paths)}")
    return paths[0]


def choose_canonical_accuracy(paths: list[Path]) -> Path:
    if not paths:
        raise RuntimeError("no accuracy artifacts")
    priorities = (
        "partitioned",
        "cv-merged",
        "budget96/accuracy.json",
    )
    for marker in priorities:
        matches = [path for path in paths if marker in str(path)]
        if matches:
            return sorted(matches)[-1]
    return sorted(paths)[-1]


def _load_w4_capabilities(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "derived").glob("*__w4__*/probe/*/capability.json")):
        item = load_json(path)
        if item.get("status") != "passed":
            continue
        runtime = item["runtime_evidence"]
        rows.append(
            {
                "candidate_id": item["candidate_id"],
                "path": path,
                "run_id": item["run_id"],
                "configuration": runtime["configuration"],
                "backends": runtime["backends"],
                "validation_scope": runtime["validation_scope"],
                "forwards": item["fpm_check"]["measured_point_count"],
            }
        )
    return rows


def _load_capacity_design(root: Path, candidate_id: str) -> dict[str, Any]:
    path = _find_one(
        root,
        f"derived/{candidate_id}/capacity-design/*/capacity-repair.json",
    )
    item = load_json(path)
    item["_path"] = path
    for name, artifact in item["artifacts"].items():
        artifact_path = root / artifact["path"]
        artifact["document"] = load_json(artifact_path)
        artifact["_path"] = artifact_path
    return item


def _accuracy_document(root: Path, candidate_id: str) -> dict[str, Any]:
    paths = sorted(
        (root / "derived" / candidate_id / "accuracy").glob("*/accuracy.json")
    )
    path = choose_canonical_accuracy(paths)
    item = load_json(path)
    item["_path"] = path
    return item


def _load_decode_phase_experiment(root: Path) -> dict[str, Any]:
    path = root / "reports/glm52-decode-dep4-tp2pp2-summary.json"
    item = load_json(path)
    if item.get("status") != "passed" or item.get("phase_scope") != "decode_only":
        raise RuntimeError("Decode-only DEP4/TP2PP2 experiment is not a passed result")
    labels = {candidate["label"] for candidate in item.get("candidates") or []}
    if labels != {"DEP4", "TP2PP2"}:
        raise RuntimeError(f"unexpected Decode-only candidate set: {sorted(labels)}")
    item["_path"] = path
    return item


def _benchmark(
    root: Path, candidate_id: str, stage: str, attempt: str
) -> dict[str, Any]:
    path = (
        root / "runs" / candidate_id / stage / attempt / "raw/artifacts/benchmark.json"
    )
    item = load_json(path)
    item["_path"] = path
    return item


def _resource_wall(
    root: Path, candidate_id: str, stage: str, attempt: str
) -> dict[str, Any] | None:
    path = (
        root / "runs" / candidate_id / stage / attempt / "raw/resource-wall-clock.json"
    )
    if not path.exists():
        return None
    item = load_json(path)
    item["_path"] = path
    return item


def _candidate_attempt_timing(root: Path, candidate_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = root / "runs" / candidate_id
    for benchmark_path in sorted(base.glob("*/*/raw/artifacts/benchmark.json")):
        attempt_dir = benchmark_path.parents[2]
        item = load_json(benchmark_path)
        wall_path = attempt_dir / "raw/resource-wall-clock.json"
        wall = load_json(wall_path) if wall_path.exists() else None
        timing_path = attempt_dir / "raw/artifacts/run-timing-node0.json"
        process_timing = load_json(timing_path) if timing_path.exists() else None
        rows.append(
            {
                "stage": attempt_dir.parent.name,
                "attempt": attempt_dir.name,
                "benchmark_path": benchmark_path,
                "wall_path": wall_path if wall else None,
                "job_seconds": (
                    float(wall["elapsed_seconds"])
                    if wall
                    else (
                        float(process_timing["elapsed_seconds"])
                        if process_timing and process_timing.get("elapsed_seconds")
                        else None
                    )
                ),
                "job_scope": (
                    wall["scope"]
                    if wall
                    else "node process timing; LWS wall unavailable"
                ),
                "sweep_seconds": float(item["case_sweep_timing"]["elapsed_seconds"]),
                "requested": len(item.get("requested_points") or []),
                "measured": len(item.get("results") or []),
                "cancelled": len(item.get("cancelled_points") or []),
                "engine_prewarm": item.get("engine_prewarm"),
            }
        )
    return rows


def _matrix_status(root: Path, completed: set[str]) -> dict[str, Any]:
    queue = load_json(root / "manifests/execution_queue.json")["entries"]
    rows = [item for item in queue if item["world_size"] == 4]
    fp8 = [item for item in rows if item["model_id"] == "glm52_fp8"]
    nvfp4 = [item for item in rows if item["model_id"] == "glm52_nvfp4"]
    eligible = [item for item in nvfp4 if item["status"] == "pending_runtime_gates"]
    return {
        "candidate_count": len(rows),
        "fp8_static_cancelled": sum(
            item["status"] == "cancelled_static" for item in fp8
        ),
        "fp8_by_mode": {
            mode: sum(item["mode"] == mode for item in fp8)
            for mode in sorted({item["mode"] for item in fp8})
        },
        "nvfp4_completed": len(completed),
        "nvfp4_runtime_capacity_cancelled": sum(
            item["status"] == "cancelled_runtime_capacity" for item in nvfp4
        ),
        "nvfp4_static_cancelled": sum(
            item["status"] == "cancelled_static" for item in nvfp4
        ),
        "nvfp4_runtime_eligible_not_run": sum(
            item["candidate_id"] not in completed for item in eligible
        ),
        "nvfp4_unrun_by_axis": {
            axis: sum(
                item["candidate_id"] not in completed
                and item["backend_variant"]["axis"] == axis
                for item in eligible
            )
            for axis in sorted({item["backend_variant"]["axis"] for item in eligible})
        },
    }


def _failure_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(
        (root / "runs").glob("*__w4__*/*/*/failure-classification-v2.json")
    ):
        item = load_json(path)
        root_cause = item.get("root_cause")
        rows.append(
            {
                "candidate_id": item["candidate_id"],
                "stage": item["stage"],
                "attempt": item["attempt_id"],
                "status": item["status"],
                "classification": item["classification"],
                "root_cause": root_cause,
                "gpu_pods_created": item.get("gpu_pods_created"),
                "path": path,
            }
        )
    return rows


def _build_summary(root: Path) -> dict[str, Any]:
    capabilities = _load_w4_capabilities(root)
    decode_phase_experiment = _load_decode_phase_experiment(root)
    completed = {row["candidate_id"] for row in capabilities}
    matrix_status = _matrix_status(root, completed)
    candidate_rows = []
    for capability in capabilities:
        candidate_id = capability["candidate_id"]
        capacity = _load_capacity_design(root, candidate_id)
        accuracy = _accuracy_document(root, candidate_id)
        candidate_rows.append(
            {
                **capability,
                "capacity": capacity,
                "accuracy": accuracy,
                "attempt_timings": _candidate_attempt_timing(root, candidate_id),
            }
        )
    candidate_rows.sort(
        key=lambda item: {"TP-only": 0, "TEP": 1, "PP": 2}.get(
            item["configuration"]["parallel_mode"], 9
        )
    )

    recorded_wall_paths = sorted(
        path
        for path in (root / "runs").glob("*__w4__*/*/*/raw/resource-wall-clock.json")
        if W4_CANDIDATE_RE.match(path.parts[-5])
    )
    recorded_wall_seconds = sum(
        float(load_json(path)["elapsed_seconds"]) for path in recorded_wall_paths
    )
    tep_audit = next(
        (
            timing
            for row in candidate_rows
            if row["configuration"]["parallel_mode"] == "TEP"
            for timing in row["attempt_timings"]
            if timing["stage"] == "audit"
        ),
        None,
    )
    lower_bound_seconds = recorded_wall_seconds + (
        float(tep_audit["job_seconds"])
        if tep_audit and tep_audit["wall_path"] is None
        else 0.0
    )
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "scope": {
            "model": "GLM-5.2",
            "gpu": "NVIDIA B200",
            "world_size": 4,
            "cluster": "dynamo-nscale-dev-cluster",
            "namespace": "yuanli-aic",
            "runtime_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly@sha256:67c4e55999cfd1f79cb5b5d59fcc20def55e6f465f819f4dbdb69c08613a6b4c",
            "vllm": "0.24.0",
            "precision": ["NVFP4 weights + fp8_e4m3 KV", "FP8 weights (not run)"],
            "max_model_len": 131074,
            "max_aic_input_tokens_per_request": 131073,
            "model_capability_max_position_embeddings": 1048576,
            "max_cudagraph_capture_size": 8192,
        },
        "matrix_status": matrix_status,
        "sampling": {
            "dense_aic_points": 306,
            "dense_by_phase": {"prefill": 122, "decode": 184},
            "maximum_budget": 153,
            "selected_budget": 96,
            "selected_by_phase": {"prefill": 48, "decode": 48},
            "selection_roles": {
                "prefill": {"anchor": 21, "halton": 12, "maximin": 15},
                "decode": {"anchor": 19, "halton": 12, "maximin": 17},
            },
            "latency_labels_used": False,
            "capacity_policy": "eligible_on_every_observed_dp_rank",
            "repeats": {"warmup": 2, "measured": 5},
        },
        "acceptance": {"mape_pct_lt": 10.0, "p95_ape_pct_lt": 30.0},
        "candidates": candidate_rows,
        "decode_phase_experiment": decode_phase_experiment,
        "failures": _failure_rows(root),
        "timing": {
            "resource_wall_record_count": len(recorded_wall_paths),
            "resource_wall_seconds": recorded_wall_seconds,
            "completed_gpu_time_lower_bound_seconds": lower_bound_seconds,
            "lower_bound_note": "Excludes failed attempts without resource-wall-clock, queue wait, and zero-GPU preflight blocks; TEP audit contributes node-process timing because artifact transfer failed after benchmark completion.",
        },
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            key: _json_safe(item) for key, item in value.items() if key != "document"
        }
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _canonical_timing(candidate: dict[str, Any]) -> dict[str, Any]:
    mode = candidate["configuration"]["parallel_mode"]
    timings = candidate["attempt_timings"]
    selected: list[dict[str, Any]] = []
    for stage in ("probe", "sparse"):
        matching = [item for item in timings if item["stage"] == stage]
        if matching:
            selected.append(matching[-1])
    if mode == "TP-only":
        selected.extend(
            item for item in timings if item["stage"] in {"audit", "cv_rerun"}
        )
    elif mode == "TEP":
        selected.extend(item for item in timings if item["stage"] == "audit")
    else:
        selected.extend(
            item
            for item in timings
            if item["stage"] == "aligned_validation"
            and item["attempt"] in {"attempt-2", "attempt-3", "attempt-4", "attempt-5"}
        )
    return {
        "items": selected,
        "job_seconds": sum(float(item["job_seconds"] or 0.0) for item in selected),
        "sweep_seconds": sum(float(item["sweep_seconds"] or 0.0) for item in selected),
    }


def _compact_root_cause(item: dict[str, Any]) -> str:
    cause = item.get("root_cause")
    if item["classification"] == "cluster_capacity_preflight_blocked":
        return "启动前无可用节点；0 GPU Pod，未占用 GPU。"
    if item["classification"] == "infrastructure_or_runtime_failure" and not cause:
        return "benchmark 已完成；kubectl artifact tar 流 unexpected EOF，后续从 Pod 日志恢复。"
    if not cause:
        return "未记录 root cause。"
    match = re.search(r"Tried to allocate ([0-9.]+ GiB)", cause)
    if match:
        return f"CUDA OOM，请求额外 {match.group(1)}。"
    return cause[:180]


def _render(root: Path, summary: dict[str, Any]) -> str:
    candidates = summary["candidates"]
    matrix = summary["matrix_status"]
    sampling = summary["sampling"]

    candidate_rows = []
    accuracy_rows = []
    interpolation_rows = []
    capacity_rows = []
    backend_rows = []
    timing_rows = []
    point_sections = []
    canonical_total = 0.0
    decode_experiment = summary["decode_phase_experiment"]
    decode_result_rows = []
    decode_point_sections = []
    for decode_candidate in decode_experiment["candidates"]:
        accuracy = decode_candidate["accuracy"]
        collection = decode_candidate["collection"]
        capacity = decode_candidate["capacity"]
        runtime_backends = decode_candidate["runtime_backends"]
        decode_result_rows.append(
            [
                html.escape(decode_candidate["label"]),
                html.escape(decode_candidate["topology"]),
                html.escape(decode_candidate["backend_variant"]),
                html.escape(runtime_backends["decode_attention"]),
                html.escape(runtime_backends["moe"]),
                f"{capacity['capacity_eligible']} / {capacity['aic_candidate']}",
                f"{collection['sparse_measured']} / {collection['heldout_measured']}",
                _pct(accuracy["mape_pct"]),
                _pct(accuracy["p95_ape_pct"]),
                _pct(accuracy["max_ape_pct"]),
                _seconds(decode_candidate["timing"]["formal_collection_seconds"]),
                _status_badge(
                    "passed" if accuracy["acceptance_status"] == "passed" else "failed",
                    "整体通过" if accuracy["acceptance_status"] == "passed" else "失败",
                ),
            ]
        )
        artifacts = decode_candidate["artifacts"]
        decode_point_sections.append(
            f"""
            <details class="point-detail">
              <summary>{html.escape(decode_candidate["label"])}：Decode-only 实采 48 点与 held-out {collection["heldout_measured"]} 点</summary>
              <p class="evidence">训练点：{_href(root, root / artifacts["sparse_config"])}<br>
              held-out：{_href(root, root / artifacts["heldout_config"])}<br>
              精度：{_href(root, root / artifacts["accuracy"])}</p>
              {_decode_sampled_points_html(decode_candidate["sampled_points"])}
            </details>
            """
        )
    decode_attempt_rows = [
        [html.escape(str(value)) for value in attempt]
        for attempt in decode_experiment["attempt_history"]
    ]

    method_labels = {
        "raw_latency_idw4": "原始 B/L 坐标 IDW-4",
        "workload_log_latency_idw4": "workload + log-latency IDW-4",
        "regime_aware_log_latency_idw4": "regime-aware log-latency IDW-4",
        "workload_log_latency_local_quadratic12": "workload 局部二次回归 (12 邻点)",
    }

    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        config = candidate["configuration"]
        mode = config["parallel_mode"]
        topology = config["topology"]
        accuracy = candidate["accuracy"]
        primary = accuracy["primary"]
        quality = accuracy["measurement_quality"]
        capacity = candidate["capacity"]
        timing = _canonical_timing(candidate)
        canonical_total += timing["job_seconds"]
        primary_status = (
            "passed" if primary["overall_pass"] else "accuracy_pass_quality_fail"
        )
        candidate_rows.append(
            [
                f"<b>{html.escape(mode)}</b>",
                f"TP{topology['tensor_parallel_size']} / PP{topology['pipeline_parallel_size']} / "
                f"DP{topology['data_parallel_size']} / EP={'on' if topology['expert_parallel_enabled'] else 'off'}",
                "NVFP4 / fp8_e4m3 / NVFP4",
                _status_badge(
                    primary_status,
                    "整体通过" if primary["overall_pass"] else "精度过线，质量未过",
                ),
                _href(root, accuracy["_path"], "accuracy.json"),
            ]
        )
        for phase in ("prefill", "decode"):
            metric = primary["by_phase"][phase]
            phase_quality = quality["validation"]["by_phase"][phase]
            acceptance = metric["mape_pct"] < 10 and metric["p95_ape_pct"] < 30
            accuracy_rows.append(
                [
                    html.escape(mode),
                    phase,
                    str(metric["heldout_count"]),
                    _pct(metric["mape_pct"]),
                    _pct(metric["p95_ape_pct"]),
                    _pct(metric["max_ape_pct"]),
                    f"{phase_quality['high_cv_points']}/{phase_quality['points']}",
                    _status_badge(
                        "passed" if acceptance else "failed",
                        "精度通过" if acceptance else "精度失败",
                    ),
                ]
            )
        summaries = accuracy["summaries"][primary["sampler"]]
        for method, phases in summaries.items():
            for phase in ("prefill", "decode"):
                metric = phases[phase]
                interpolation_rows.append(
                    [
                        html.escape(mode),
                        html.escape(method_labels.get(method, method)),
                        phase,
                        _pct(metric["mape_pct"]),
                        _pct(metric["p95_ape_pct"]),
                        _status_badge(
                            "passed"
                            if metric["acceptance_status"] == "passed"
                            else "failed",
                            "通过"
                            if metric["acceptance_status"] == "passed"
                            else "失败",
                        ),
                    ]
                )
        phase_summary = capacity["phases"]
        capacity_rows.append(
            [
                html.escape(mode),
                str(capacity["counts"]["aic_candidate"]),
                str(capacity["counts"]["capacity_eligible"]),
                str(capacity["counts"]["capacity_cancelled"]),
                "48 + 48 = 96",
                str(capacity["counts"]["heldout"]),
                f"prefill {phase_summary['prefill']['filtered_selected_count']}；"
                f"decode {phase_summary['decode']['filtered_selected_count']}",
                f"decode 补 {phase_summary['decode']['replacement_count']} 点",
            ]
        )
        backends = candidate["backends"]
        communication = backends["communication"]
        groups = communication["group_dispatch_order"]
        backend_rows.append(
            [
                html.escape(mode),
                f"{backends['attention']['prefill']['backend']} ({backends['attention']['prefill'].get('implementation', '—')})",
                html.escape(backends["attention"]["decode"]["backend"]),
                html.escape(backends["moe"]["backend"]),
                "<br>".join(
                    f"{html.escape(group.upper())}: {html.escape(' → '.join(order))}"
                    for group, order in sorted(groups.items())
                    if group in {"tp", "pp", "ep", "dp"}
                ),
                html.escape(
                    communication["library"]
                    + " "
                    + ", ".join(communication["versions"])
                ),
                _status_badge("passed", "综合 forward 已验证"),
            ]
        )
        timing_rows.append(
            [
                html.escape(mode),
                "+".join(
                    f"{item['stage']}:{item['attempt']}" for item in timing["items"]
                ),
                _seconds(timing["job_seconds"]),
                _seconds(timing["sweep_seconds"]),
                "TEP audit 为 node-process；其余为 LWS wall"
                if mode == "TEP"
                else "LWS creation → result writer success",
            ]
        )
        sparse = capacity["artifacts"]["sparse"]
        heldout = capacity["artifacts"]["heldout"]
        replacements = capacity["phases"]["decode"]["replacements"]
        replacement_rows = []
        for replacement in replacements:
            old = replacement["filtered_coordinate"]
            new = replacement["replacement_coordinate"]
            replacement_rows.append(
                [
                    html.escape(replacement["selection_role"]),
                    f"B={old[0]}, P={old[1]}",
                    f"B={new[0]}, P={new[1]}",
                    f"{replacement['normalized_distance_from_filtered']:.4f}",
                ]
            )
        point_sections.append(
            f"""
            <details class="point-detail">
              <summary>{html.escape(mode)}：实际采集 96 点与 held-out {capacity["counts"]["heldout"]} 点</summary>
              <p class="evidence">训练点：{_href(root, sparse["_path"])}<br>held-out：{_href(root, heldout["_path"])}</p>
              <div class="point-grid">
                <div><h4>训练 Prefill（B/S，48 点）</h4>{_point_groups_html(sparse["document"]["shapes"], "prefill")}</div>
                <div><h4>训练 Decode（B/P，48 点）</h4>{_point_groups_html(sparse["document"]["shapes"], "decode")}</div>
                <div><h4>Held-out Prefill</h4>{_point_groups_html(heldout["document"]["shapes"], "prefill")}</div>
                <div><h4>Held-out Decode</h4>{_point_groups_html(heldout["document"]["shapes"], "decode")}</div>
              </div>
              <h4>容量过滤后的补点</h4>
              {_table(["原角色", "被过滤坐标", "替补坐标", "归一化距离"], replacement_rows) if replacement_rows else "<p>没有需要补的点。</p>"}
            </details>
            """
        )

    dep_gate_path = root / "manifests/runtime_capacity_gates/glm52_nvfp4_dep_w4.json"
    dep_gate = load_json(dep_gate_path)
    dep_rows = []
    for backend in dep_gate["tested_moe_backends"]:
        dep_rows.append(
            [
                backend["backend"],
                f"{backend['requested_workspace_gib']:.2f} GiB",
                f"{backend['free_gib']:.2f} GiB",
                _status_badge("failed", "首个 FPM 点前 OOM"),
                _href(root, root / backend["evidence"]["path"], "failure evidence"),
            ]
        )

    failure_table_rows = []
    for failure in summary["failures"]:
        mode_match = W4_CANDIDATE_RE.match(failure["candidate_id"])
        mode = mode_match.group("mode").upper() if mode_match else "?"
        failure_table_rows.append(
            [
                mode,
                f"{html.escape(failure['stage'])}/{html.escape(failure['attempt'])}",
                html.escape(failure["classification"]),
                html.escape(_compact_root_cause(failure)),
                str(failure.get("gpu_pods_created", "—")),
                _href(root, failure["path"], "JSON"),
            ]
        )

    pp = next(
        item for item in candidates if item["configuration"]["parallel_mode"] == "PP"
    )
    pp_accuracy_paths = sorted(
        (root / "derived" / pp["candidate_id"] / "accuracy").glob("*/accuracy.json")
    )
    pp_strategy_rows = []
    for path in pp_accuracy_paths:
        item = load_json(path)
        name = path.parent.name
        if "partitioned" in name:
            attempts = {"attempt-2", "attempt-3", "attempt-4", "attempt-5"}
            strategy = "4 个新 Engine 分片（接受结果）"
        elif name.endswith("attempt8"):
            attempts = {"attempt-8"}
            strategy = "单 Engine + B8/S16384 预热（复验）"
        elif "single-engine-prewarm" in name:
            attempts = {"attempt-7"}
            strategy = "单 Engine + B8/S16384 预热"
        else:
            continue
        timing_items = [
            timing
            for timing in pp["attempt_timings"]
            if timing["stage"] == "aligned_validation" and timing["attempt"] in attempts
        ]
        primary = item["primary"]
        pp_strategy_rows.append(
            [
                strategy,
                str(sum(row["measured"] for row in timing_items)),
                _seconds(sum(float(row["job_seconds"] or 0) for row in timing_items)),
                _seconds(sum(float(row["sweep_seconds"] or 0) for row in timing_items)),
                f"{_pct(primary['by_phase']['prefill']['mape_pct'])} / {_pct(primary['by_phase']['prefill']['p95_ape_pct'])}",
                f"{_pct(primary['by_phase']['decode']['mape_pct'])} / {_pct(primary['by_phase']['decode']['p95_ape_pct'])}",
                str(item["measurement_quality"]["validation"]["high_cv_point_count"]),
                _status_badge(
                    "passed"
                    if primary["overall_pass"]
                    else "accuracy_pass_quality_fail",
                    "整体通过" if primary["overall_pass"] else "精度过线，质量未过",
                ),
            ]
        )

    canonical_sparse_job = 0.0
    canonical_sparse_sweep = 0.0
    for candidate in candidates:
        sparse_timings = [
            item for item in candidate["attempt_timings"] if item["stage"] == "sparse"
        ]
        if sparse_timings:
            canonical_sparse_job += float(sparse_timings[-1]["job_seconds"] or 0)
            canonical_sparse_sweep += float(sparse_timings[-1]["sweep_seconds"] or 0)

    cleanup_proofs = sorted(
        (root / "inventory/cleanup").glob("campaign-zero-residue-*.txt")
    )
    if not cleanup_proofs:
        raise RuntimeError("campaign cleanup proof is missing")
    evidence_rows = [
        [
            "AIC 点位与无标签采样冻结",
            _href(root, root / "manifests/sampling_design.json"),
        ],
        ["held-out 冻结", _href(root, root / "manifests/validation_design.json")],
        [
            "插值方法冻结",
            _href(root, root / "manifests/interpolation_method_freeze.json"),
        ],
        ["四卡矩阵与显存门禁", _href(root, root / "manifests/matrix.json")],
        ["执行队列", _href(root, root / "manifests/execution_queue.json")],
        ["DEP4 runtime gate", _href(root, dep_gate_path)],
        [
            "Decode-only DEP4 / TP2PP2 报告",
            _href(root, root / "reports/glm52-decode-dep4-tp2pp2-report.html"),
        ],
        ["Decode-only 机器摘要", _href(root, decode_experiment["_path"])],
        [
            "Decode-only 实验 manifest",
            _href(
                root,
                root
                / "manifests/phase_experiments/glm52_nvfp4_decode_only_dep4_vs_tp2pp2.json",
            ),
        ],
        ["完整 campaign 报告", _href(root, root / "reports/campaign-report.html")],
        ["资产清单", _href(root, root / "inventory/inventory-summary.json")],
        ["集群零残留证明", _href(root, cleanup_proofs[-1])],
    ]

    unrun_axis = ", ".join(
        f"{axis}={count}" for axis, count in matrix["nvfp4_unrun_by_axis"].items()
    )
    fp8_modes = ", ".join(
        f"{mode.upper()}={count}" for mode, count in matrix["fp8_by_mode"].items()
    )
    candidate_domain_rows = [
        [
            "Prefill",
            "AIC context 的 (B,S,P) 坐标",
            "按 AIC 的 B×S 容量约束生成后，将 past-KV 轴投影为 P=0，对 (B,S) 去重",
            "122",
        ],
        [
            "Decode",
            "AIC generation 的 (B,P) 坐标",
            "仅保留满足 AIC generation B×P 容量约束的真实坐标",
            "184",
        ],
    ]
    anchor_rule_rows = [
        [
            "全局四角",
            "强制加入 (Bmin,Lmin@Bmin)、(Bmax,Lmin@Bmax)、"
            "(Bmin,Lmax@Bmin)、(Bmax,Lmax@Bmax)",
        ],
        [
            "Bmin 长度地标·Prefill",
            "在最小 Batch 上，保留最小长度以及 AIC 候选中实际存在的所有 2 的幂长度",
        ],
        [
            "Bmin 长度地标·Decode",
            "保留最小/最大长度；从最小长度的指数 +3 开始，"
            "每隔 2 个 2 的幂指数取一个，且只能取 AIC 已有坐标",
        ],
        [
            "Batch 边界链",
            "对排序后的 AIC Batch 列表取索引 0,2,4,…，并额外保留最后一个 Batch；"
            "每个选中 Batch 都强制加入该 Batch 的最小和最大合法长度",
        ],
        [
            "去重与角色",
            "同一坐标可同时承担多个 Anchor 角色，但训练预算中只计一点；"
            "任何 Anchor 都必须是真实 AIC 候选点",
        ],
    ]
    interpolation_definition_rows = [
        [
            "候选邻点",
            "仅使用当前 topology/backend 的稀疏实测点，且 Prefill/Decode 严格分开",
        ],
        [
            "插值坐标",
            "vB=log2(B)/log2(Bmax)，vL=log2(L)/log2(Lmax)，"
            "vW=log2(B×L)/log2(Wmax)；此处长度轴不做 sqrt 变换",
        ],
        [
            "邻域",
            "按 (vB,vL,vW) 欧氏距离选取最近 12 点",
        ],
        [
            "局部模型",
            "目标点中心化特征 [1,ΔB,ΔL,ΔB²,ΔB×ΔL,ΔL²]，拟合 log(latency)",
        ],
        [
            "权重与正则",
            "逆距离权重 1/d；对非截距系数施加固定 ridge=0.001",
        ],
        [
            "输出",
            "因特征以目标点为中心，目标预测为 exp(β0)",
        ],
    ]
    generated = html.escape(summary["generated_at"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLM-5.2 四卡 FPM 实验结果</title>
<style>
:root{{--bg:#f5f7fb;--card:#fff;--text:#172033;--muted:#637083;--line:#dfe5ef;--blue:#2855d9;--ok:#087f5b;--warn:#b36b00;--bad:#c92a2a;--pending:#5f6877}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}}
main{{max-width:1440px;margin:auto;padding:30px}} h1{{font-size:34px;margin:0 0 8px}} h2{{font-size:24px;margin:34px 0 12px}} h3{{font-size:18px}} h4{{margin:14px 0 8px}} p{{margin:8px 0}} a{{color:var(--blue);text-decoration:none}} a:hover{{text-decoration:underline}}
.hero{{background:linear-gradient(135deg,#172554,#2855d9);color:white;border-radius:18px;padding:28px 32px;box-shadow:0 14px 36px #16388b2b}} .hero .muted{{color:#dbe4ff}}
.cards{{display:grid;grid-template-columns:repeat(4,minmax(180px,1fr));gap:12px;margin:16px 0}} .card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;box-shadow:0 4px 14px #1c28440c}} .card b{{display:block;font-size:27px}} .card span{{color:var(--muted)}}
.callout{{background:#fff8e6;border-left:5px solid #f59f00;padding:14px 16px;border-radius:8px;margin:14px 0}} .callout.bad{{background:#fff5f5;border-color:var(--bad)}} .callout.ok{{background:#ebfbee;border-color:var(--ok)}}
.table-wrap{{overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:12px}} table{{border-collapse:collapse;width:100%;min-width:860px}} th,td{{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}} th{{position:sticky;top:0;background:#eef2f9;font-size:13px;white-space:nowrap}} tr:last-child td{{border-bottom:0}}
.badge{{display:inline-block;border-radius:999px;padding:3px 8px;font-size:12px;font-weight:700;white-space:nowrap}} .badge.ok{{color:var(--ok);background:#d3f9d8}} .badge.warn{{color:var(--warn);background:#fff3bf}} .badge.bad{{color:var(--bad);background:#ffe3e3}} .badge.pending{{color:var(--pending);background:#e9ecef}}
.flow{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:14px 0}} .flow div{{background:white;border:1px solid var(--line);border-radius:12px;padding:14px}} .flow b{{display:block;color:var(--blue);font-size:18px}}
details{{background:white;border:1px solid var(--line);border-radius:12px;margin:10px 0;padding:11px 14px}} summary{{cursor:pointer;font-weight:700}} .point-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .point-row{{display:grid;grid-template-columns:70px 1fr;gap:8px;padding:4px 0;border-bottom:1px dotted var(--line)}} .point-row span{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;word-break:break-word}} .evidence{{font-size:12px;color:var(--muted);word-break:break-all}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} code{{background:#eef2f9;padding:2px 5px;border-radius:4px}} ul{{padding-left:20px}} footer{{color:var(--muted);margin:34px 0 10px;font-size:12px}}
@media(max-width:900px){{main{{padding:14px}}.cards,.flow,.two,.point-grid{{grid-template-columns:1fr}}h1{{font-size:27px}}}}
</style>
</head>
<body><main>
<section class="hero"><h1>GLM-5.2 · B200 四卡 FPM 实验结果</h1><p class="muted">截至 {generated}。只汇报有代码、配置、日志或测量资产支持的结果。</p></section>

<div class="cards">
  <div class="card"><b>3</b><span>NVFP4 baseline 完成：TP / TEP / PP</span></div>
  <div class="card"><b>96</b><span>每种 topology 的稀疏采集点（48 prefill + 48 decode）</span></div>
  <div class="card"><b>3 / 3</b><span>primary 插值在两阶段均满足 MAPE&lt;10%、P95&lt;30%</span></div>
  <div class="card"><b>1 / 3</b><span>同时满足测量质量门禁：仅 PP 分片结果</span></div>
  <div class="card"><b>2 / 2</b><span>新增 Decode-only：DEP4 与 TP2PP2 均通过精度门禁</span></div>
</div>

<div class="callout bad"><b>本轮仍不能写成“4 卡已完整验证”。</b> FP8 的 {matrix["fp8_static_cancelled"]} 个四卡候选全部在启动前被显存下界门禁取消；NVFP4 DEP 的 mixed Prefill+Decode、131072-forward-token Engine 在 3 个 MoE backend 下均于首个 FPM 点之前 OOM。新增实验只证明 Decode-only DEP4 与 TP2PP2 可运行且精度通过；另有 {matrix["nvfp4_runtime_eligible_not_run"]} 个 runtime-eligible NVFP4 backend 变体尚未启动（{html.escape(unrun_axis)}）。</div>

<h2>1. 完成状态</h2>
{_table(["并行方式", "拓扑", "权重 / KV / MoE 精度", "最终状态", "主证据"], candidate_rows)}
<p>这里“精度过线，质量未过”表示 held-out 的 MAPE/P95 已过阈值，但高 CV 点比例没有通过测量质量门禁；不能标成整体通过。</p>

<h2>2. 运行环境与实际 Backend</h2>
<div class="two"><div class="card"><b>模型与运行时</b><p>模型：<code>zai-org/GLM-5.2-NVFP4</code><br>架构：<code>GlmMoeDsaForCausalLM</code><br>GPU：4× NVIDIA B200<br>vLLM：0.24.0<br>镜像：固定 digest，见 run-spec</p></div><div class="card"><b>长度与 CUDA Graph</b><p><code>max_model_len=131074</code> 来自 AIC 最大输入 131073 + 输出 1；模型能力字段为 1048576。<code>8192</code> 只是 piece-wise CUDA Graph 最大 capture size，不是模型 context 上限，也没有截掉 AIC 的 32768/131072 点。</p></div></div>
{_table(["并行方式", "Prefill Attention", "Decode Attention", "MoE", "通信 dispatch", "通信库", "证据级别"], backend_rows)}
<div class="callout"><b>Backend 结论边界：</b>上表证明这些 backend 被真实 Engine 选中，并成功完成综合 FPM forward；它不是 Attention/MoE/通信的独立 microbenchmark，也没有用 profiler 证明单个 kernel 边界。FPM latency 是整个 forward 的 schedule→update_from_output wall time，不是纯 GPU kernel 时间。</div>

<h2>3. 点位如何产生</h2>
<div class="flow"><div><b>306</b>AIC GLM-5.2 DSA Attention 坐标<br>Prefill 122 / Decode 184</div><div><b>Anchor</b>保留边界、B=1 长度地标和容量边缘</div><div><b>Halton</b>在无 latency 标签前提下覆盖二维空间</div><div><b>Maximin</b>在 workload 坐标中补最远空洞</div><div><b>Backfill</b>容量过滤后按角色与几何距离补满 96 点</div></div>
<p>统一预算上限为 AIC 候选的 1/2，即最多 153 点；本轮固定使用 96 点。选择阶段没有读取当前模型或旧模型的 latency 标签。初始角色数：Prefill anchor/Halton/maximin = 21/12/15；Decode = 19/12/17。</p>
{_table(["Topology", "AIC 候选", "容量合法", "容量取消", "实际训练", "Held-out", "原训练点被过滤", "补点"], capacity_rows)}
<p>容量取消全部发生在正式采集点集生成之前；它们不是“跑到一半崩溃的 held-out”。正式训练和 held-out 是容量合法集合的互斥分区。</p>
{"".join(point_sections)}

<h2>4. 选点与插值方法论（可复现定义）</h2>
<div class="callout"><b>方法边界：</b>这是“AIC 定义有限候选域，统计/几何方法从中选点”，不是在连续空间凭空生成 shape。选点和补点均不读取 latency 标签，方法在 held-out latency 读取前冻结。</div>

<h3>4.1 AIC 候选域与预算</h3>
{_table(["阶段", "AIC 输入", "投影/合法性规则", "本轮候选数"], candidate_domain_rows)}
<p>总候选数为 306；采样预算不得超过候选数的 1/2。本轮使用 Prefill 48 + Decode 48 = 96 点。该预算是实验设计参数，不是由完整 latency 结果反推得到。</p>

<h3>4.2 强制 Anchor</h3>
{_table(["Anchor 类型", "精确规则"], anchor_rule_rows)}
<p><b>“强制”的含义</b>：Anchor 在 Halton/Maximin 之前加入训练集，并从剩余候选池移除；但它不能绕过真实 Engine 容量门禁。如果 Anchor 容量不合法，后续必须用尽量保持相同边界角色的合法 AIC 点替换。</p>
<div class="callout"><b>透明性说明：</b>最大长度和具体 Anchor 坐标没有硬编码为 GLM-5.2 的某个数，它们来自 AIC 候选。但“Batch 索引步长=2”、“Prefill 取 2 的幂”、“Decode 指数起点 +3/步长 2”是当前实现中固定的采样策略参数，跨模型复用时需要重新验证。</div>

<h3>4.3 Halton 与 workload Maximin</h3>
<p>采样几何坐标为 <code>uB=norm(log2(B))</code>、<code>uL=sqrt(norm(log2(L)))</code>、<code>uW=norm(log2(B×L))</code>。长度轴的 sqrt 使短长度区域在几何距离中获得更高分辨率。</p>
<ol>
  <li>先加入全部 Anchor。</li>
  <li>Halton 用基数 2 和 3 生成二维低差异目标 <code>(uB,uL)</code>，每次投影到距离目标最近的未选 AIC 点；Prefill/Decode 各取 12 点。</li>
  <li>Maximin 在三维 <code>(uB,uL,uW)</code> 中计算每个剩余点到已选集合的最近距离，每次选这个最近距离最大的点，直到填满 48 点。</li>
</ol>
<p>因此选择顺序是 <code>Anchor → Halton → Maximin</code>，而不是三种方法独立生成后再合并。</p>

<h3>4.4 真实 Engine 容量过滤与补点</h3>
<p>每个 topology 都使用自己 Engine 的 KV cache/CUDAGraph 容量扫描获得合法集 <code>E</code>。对 DP/DEP，一个点只有在每个已观测 DP rank 上都合法才进入 <code>E</code>。初始已选集与 <code>E</code> 取交集后，按原角色补齐：</p>
<ul>
  <li><b>Anchor：</b>先最大化保留的边界角色数，再最小化与被过滤 Anchor 的采样几何距离，全局覆盖仅用作 tie-breaker。</li>
  <li><b>Halton：</b>在合法未选点中，选距原 Halton 目标最近的点。</li>
  <li><b>Maximin：</b>基于当前幸存点重新计算 Maximin，选覆盖空洞最大的合法点。</li>
</ul>
<p>替补点必须来自同一 AIC 候选域、通过当前 Engine 容量门禁、尚未被选中，且不能读取 latency。如果 <code>|E| &lt; budget</code>，流程直接失败，不静默缩减点数。修复后的正式 case 关闭 runtime 静默过滤，仍有非法点时任务必须报错。</p>

<h3>4.5 Held-out 构造</h3>
<p>对每个 topology，容量修复后的 96 点为训练集 <code>T</code>，验证集为合法集与训练集的集合差 <code>H=E−T</code>。Decode-only 实验同理，但 <code>T</code> 只包含 Decode 48 点。因为各 topology 的 <code>E</code> 不同，最终训练坐标和 held-out 数量可以不同；训练与 held-out 始终互斥。</p>

<h3>4.6 统一主插值器</h3>
<p>所有接受结果的主插值器均为 <code>workload_log_latency_local_quadratic12</code>，但每个 topology/backend 和每个 phase 都独立拟合，不共享 latency 标签或回归系数。</p>
{_table(["步骤", "可复现定义"], interpolation_definition_rows)}
<div class="callout"><b>坐标区别：</b>采样阶段的长度轴是 <code>sqrt(norm(log2(L)))</code>，主插值器的长度轴是 <code>log2(L)/log2(Lmax)</code>。这是当前代码的真实行为，不应将二者写成完全相同的几何变换。</div>

<h3>4.7 评估指标与数据隔离</h3>
<p>对每个 held-out 点计算 <code>APE=|prediction-observation|/observation×100%</code>；报告使用 APE 均值（MAPE）和 APE 的 95 分位数（P95 APE）。交付门禁为 <code>MAPE&lt;10%</code>、<code>P95&lt;30%</code>。采样设计、容量补点和主插值方法都在 held-out latency 读取前冻结；完整点仅用于验证，不参与选点或补点。</p>
<p class="evidence">实现证据：{_href(root, root / "scripts/propose_aic_attention_sampling.py")}（候选域/Anchor/Halton/Maximin）；{_href(root, root / "src/fpm_campaign/capacity_repair.py")}（容量过滤与补点）；{_href(root, root / "src/fpm_campaign/analysis.py")}（插值与精度统计）。</p>

<h2>5. Primary 精度</h2>
<p>Primary predictor：<code>workload_log_latency_local_quadratic12</code>。坐标为归一化 log(B)、log(L)、log(B×L)，对最近 12 点做 target-centered 的 log-latency 局部二次拟合，并使用逆距离权重与非截距 ridge=0.001。</p>
{_table(["并行方式", "阶段", "Held-out 点", "MAPE", "P95 APE", "最大 APE", "高 CV", "精度门禁"], accuracy_rows)}

<h2>6. 四种插值方法对比</h2>
{_table(["并行方式", "方法", "阶段", "MAPE", "P95 APE", "结果"], interpolation_rows)}
<div class="callout ok"><b>清楚的结论：</b>原始 B/S 或 B/P 几何上的 IDW-4 在 Prefill 上 consistently 失败；引入 workload 维度仍不够稳定。最终的 12 邻点局部二次 log-latency 方法，在 TP、TEP、PP 的 Prefill/Decode 六个验证面全部达到 MAPE&lt;10%、P95&lt;30%。</div>

<h2>7. PP：分片与单 Engine 方案</h2>
{_table(["方案", "验证点", "Job wall", "Case sweep", "Prefill MAPE/P95", "Decode MAPE/P95", "高 CV", "整体"], pp_strategy_rows)}
<p>单 Engine 方案先做一次未计入结果的 <code>prefill B=8,S=16384</code> 预热，177 个点全部完成，没有 OOM；Job 时间约减半。但两个独立节点上的复验仍出现 13 个重合的高 CV Decode 点，因此当前只能说“精度通过、质量不通过”。接受结果仍是 4 个新 Engine 分片的 PP 验证。</p>

<h2>8. 耗时</h2>
{_table(["并行方式", "纳入 canonical 的阶段", "Job 时间", "Case sweep", "计时口径"], timing_rows)}
<div class="cards"><div class="card"><b>{_seconds(canonical_sparse_job)}</b><span>三种 topology 的 96 点稀疏采集 Job 合计</span></div><div class="card"><b>{_seconds(canonical_sparse_sweep)}</b><span>三种 topology 的稀疏 case sweep 合计</span></div><div class="card"><b>{_seconds(canonical_total)}</b><span>canonical 工作流（含 probe/验证/TP CV rerun）</span></div><div class="card"><b>{_seconds(decode_experiment["timing"]["formal_collection_total_seconds"])}</b><span>新增 Decode-only DEP4 + TP2PP2 正式流程</span></div><div class="card"><b>≥ {_seconds(summary["timing"]["completed_gpu_time_lower_bound_seconds"])}</b><span>本轮所有可核验完成作业累计（含 Decode-only）；未含无 wall artifact 的失败尝试</span></div></div>
<p>Job wall 口径是 LeaderWorkerSet 创建到最后 result writer 成功；case sweep 是第一个 case 开始到结果写出。两者不能混算。TEP audit 因 artifact 传输失败缺 LWS wall，只能使用 752.7s 的 node-process timing，因此总时间写成下界。Decode-only 的 {_seconds(decode_experiment["timing"]["formal_collection_total_seconds"])} 使用完整 resource-wall-clock，定义为两个 case 各自的 11-bucket capacity probe + sparse + held-out。</p>

<h2>9. DEP、Decode-only 新实验与 FP8</h2>
<h3>9.1 Mixed Prefill+Decode DEP4（TP1/PP1/DP4/EP on）</h3>
{_table(["MoE backend", "额外 workspace 请求", "当时空闲显存", "结果", "证据"], dep_rows)}
<p>共同状态：模型加载后每卡约 131.08 GiB；失败发生在 MoE backend preparation，早于 KV cache 初始化，也早于任何 FPM 点。因此这里没有 mixed Prefill+Decode DEP 插值准确率。这个结论不能外推到更小 forward-token envelope 的 Decode-only Engine。</p>
<h3>9.2 Decode-only DEP4 与 TP2PP2</h3>
<div class="callout ok"><b>新增正式结果：</b>Engine envelope 为 <code>max_num_batched_tokens=1024</code>、<code>max_num_seqs=1024</code>、<code>max_model_len=131074</code>，CUDAGraph buckets 为 1–1024 的 11 个 batch 桶。候选域仍来自 184 个 AIC Decode 坐标；48 点由 anchor + Halton + workload maximin 选择，容量过滤后不读取 latency 地补点。</div>
{_table(["Case", "拓扑", "Variant", "Decode Attention", "MoE", "容量合法 / AIC", "训练 / Held-out", "MAPE", "P95 APE", "最大 APE", "正式耗时", "结果"], decode_result_rows)}
<p>统一插值器为 <code>workload_log_latency_local_quadratic12</code>，在 held-out latency 读取前冻结。正式耗时定义为 11-bucket capacity probe + sparse + held-out：合计 {_seconds(decode_experiment["timing"]["formal_collection_total_seconds"])}。两组正式 sparse/held-out 均无取消；DEP4 高 CV 为 0/48，TP2PP2 为 1/48（2.08%）。</p>
{"".join(decode_point_sections)}
<h4>Decode-only attempt 与修正记录</h4>
{_table(["Case", "Stage", "Attempt", "结果", "边界", "发现", "清理"], decode_attempt_rows)}
<p>第一次 Decode probe 失败是 <code>max_cudagraph_capture_size</code> 与显式 capture 列表不一致，不是 OOM。第一次 DEP sparse 失败是 3-bucket smoke probe 高估 KV capacity；改为与正式采集一致的 11-bucket capacity probe 后，DEP4 得到 148/184 个合法点并完成 48+100，TP2PP2 得到 159/184 个合法点并完成 48+111。</p>
<h3>9.3 FP8 四卡</h3>
<p>矩阵中的 {matrix["fp8_static_cancelled"]} 个 FP8 候选（{html.escape(fp8_modes)}）全部在 Pod 启动前取消。TP/TEP 的专家感知每卡 tensor residency 下界为 188,904,285,104 bytes，超过 179,744,381,337 bytes 的静态可用门槛；DEP 更高。没有 GPU 作业，也没有 FPM 精度结果。本轮矩阵没有 FP8 PP4 候选。</p>

<h2>10. 异常与恢复记录</h2>
{_table(["模式", "阶段/尝试", "分类", "发生了什么", "GPU Pods", "证据"], failure_table_rows)}
<ul><li>TP/PP 首轮 probe 的大点触发 OOM；重新进行容量探测后，正式点集先过滤非法 Decode 点，再补点。</li><li>TEP audit 的 benchmark 本身 168/168 完成；失败在下载大 artifact 的 tar 流，后续从 Pod 日志恢复 benchmark 并生成 accuracy。</li><li>PP 原始 177 点单 Engine 顺序触发 runtime OOM；分片方案完成并通过。随后“预热一次、同 Engine 全跑”两次都不 OOM，但测量质量仍未过。</li><li>新增 Decode-only DEP4：第一次 probe 是 CUDAGraph 参数一致性错误；第一次 sparse 是 capacity probe 与正式 CUDAGraph bucket 不对齐。两次都发生在正式测量前，均保存日志并清理资源；11-bucket 修正后完成全部实验。</li></ul>

<h2>11. 尚未完成的 Backend 覆盖</h2>
<div class="callout bad"><b>尚缺 {matrix["nvfp4_runtime_eligible_not_run"]} 个 NVFP4 四卡 backend 变体：</b>{html.escape(unrun_axis)}。当前报告只证明默认组合的综合 forward；不能据此声称 FLASHINFER/FLASHMLA/TokenSpeed/TRTLLM ragged、不同 MoE、不同 TP/EP 通信变体都已完成精度验证。</div>
<p>另有 {matrix["nvfp4_static_cancelled"]} 个 NVFP4 EP 变体静态取消：vLLM 0.24.0 会把 <code>naive</code>/<code>pplx</code> 静默回退到 allgather_reducescatter，且 pplx kernel 缺失，因此不应作为独立 backend 结果。</p>

<h2>12. 证据索引</h2>
{_table(["资产", "位置"], evidence_rows)}
<footer>本报告由 <code>scripts/generate_4gpu_report.py</code> 从只读 raw evidence、derived result 和 frozen manifest 重新生成。HTML 是派生资产，不修改原始实验数据。</footer>
</main></body></html>"""


def generate(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    summary = _build_summary(root)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports / "glm52-4gpu-summary.json", _json_safe(summary))
    (reports / "glm52-4gpu-experiment-report.html").write_text(
        _render(root, summary), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    args = parser.parse_args()
    summary = generate(args.root)
    print(
        json.dumps(
            {
                "report": str(args.root / "reports/glm52-4gpu-experiment-report.html"),
                "summary": str(args.root / "reports/glm52-4gpu-summary.json"),
                "completed_candidates": summary["matrix_status"]["nvfp4_completed"],
                "runtime_eligible_not_run": summary["matrix_status"][
                    "nvfp4_runtime_eligible_not_run"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
