from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, utc_now, write_json


CANDIDATE_RE = re.compile(
    r"^(?P<model>glm52_(?:nvfp4|fp8)(?:_bf16kv)?)__"
    r"(?P<mode>[a-z0-9]+)__w(?P<world>\d+)__"
    r"tp(?P<tp>\d+)_pp(?P<pp>\d+)_dp(?P<dp>\d+)_ep(?P<ep>[01])__"
    r"phase_(?P<phase>prefill|decode)__be_(?P<backend>.+)$"
)


def parse_candidate_id(candidate_id: str) -> dict[str, Any]:
    match = CANDIDATE_RE.match(candidate_id)
    if not match:
        raise ValueError(f"unsupported modeling-v2 candidate id: {candidate_id}")
    item: dict[str, Any] = match.groupdict()
    for key in ("world", "tp", "pp", "dp", "ep"):
        item[key] = int(item[key])
    return item


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root))


def _href(root: Path, path: Path | str, label: str | None = None) -> str:
    path = Path(path)
    relative = _relative(root, path) if path.is_absolute() else str(path)
    return (
        f'<a href="../{html.escape(relative, quote=True)}">'
        f"{html.escape(label or relative)}</a>"
    )


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{float(value):.2f}%"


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


def _badge(status: str, label: str | None = None) -> str:
    css = {
        "passed": "ok",
        "recovered": "ok",
        "in_progress": "warn",
        "blocked": "pending",
        "failed": "bad",
        "missing": "pending",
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


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and (
        value != value or value in (float("inf"), float("-inf"))
    ):
        return None
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _matrix_index(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    path = root / "manifests/fpm_modeling_v2_matrix.json"
    document = load_json(path)
    return {item["candidate_id"]: item for item in document["candidates"]}, document


def _capacity_index(root: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    base = root / "config/experiments/fpm_modeling_v2/runtime_capacity"
    for path in sorted(base.glob("**/capacity-repair.json")):
        item = load_json(path)
        candidate_id = item.get("candidate_id")
        if candidate_id:
            item["_path"] = path
            index[candidate_id] = item
    return index


def _latest_passed_capability(root: Path, candidate_id: str) -> dict[str, Any] | None:
    paths = sorted(
        (root / "derived" / candidate_id / "probe").glob("attempt-*/capability.json")
    )
    passed = []
    for path in paths:
        item = load_json(path)
        if item.get("status") == "passed":
            item["_path"] = path
            passed.append(item)
    return passed[-1] if passed else None


def _parse_backend_log(root: Path, candidate_id: str) -> dict[str, Any]:
    logs = sorted((root / "runs" / candidate_id).glob("**/raw/pod-logs/*.log"))
    prefill = None
    decode = None
    moe = None
    nccl = None
    groups: dict[str, list[str]] = {}
    evidence = None
    for path in reversed(logs):
        text = path.read_text(encoding="utf-8", errors="replace")
        if prefill is None:
            matches = re.findall(r"Using ([A-Z0-9_]+) MLA prefill backend", text)
            prefill = matches[-1] if matches else None
        if decode is None:
            matches = re.findall(r"Using ([A-Z0-9_]+) attention backend", text)
            if not matches:
                matches = re.findall(
                    r"Using AttentionBackendEnum\.([A-Z0-9_]+) backend", text
                )
            decode = matches[-1] if matches else None
        if moe is None:
            matches = re.findall(r"Using '([^']+)' [^\n]* MoE backend", text)
            moe = matches[-1] if matches else None
        if nccl is None:
            matches = re.findall(r"NCCL version ([^\s]+)", text)
            nccl = matches[-1] if matches else None
        for order, group in re.findall(
            r"Using \[([^\]]+)\] all-reduce backends .*? group '([^:']+):", text
        ):
            groups[group] = re.findall(r"'([^']+)'", order)
        if any((prefill, decode, moe, nccl)) and evidence is None:
            evidence = path
    return {
        "attention": {
            "prefill": {
                "backend": prefill or "not_observed",
                "source": "runtime_log_marker",
            },
            "decode": {
                "backend": decode or "not_observed",
                "source": "runtime_log_marker",
            },
        },
        "moe": {"backend": moe or "not_observed", "source": "runtime_log_marker"},
        "communication": {
            "library": "NCCL" if nccl else "not_observed",
            "versions": [nccl] if nccl else [],
            "group_dispatch_order": groups,
        },
        "_path": evidence,
    }


def _wall_item(path: Path, stage: str) -> dict[str, Any]:
    item = load_json(path)
    node_seconds = None
    timings = item.get("validated_run_timings") or []
    if timings:
        node_seconds = max(float(row["elapsed_seconds"]) for row in timings)
    benchmark_path = path.parent / "artifacts/benchmark.json"
    sweep_seconds = None
    if benchmark_path.exists():
        benchmark = load_json(benchmark_path)
        sweep = benchmark.get("case_sweep_timing") or {}
        if sweep.get("elapsed_seconds") is not None:
            sweep_seconds = float(sweep["elapsed_seconds"])
    return {
        "stage": stage,
        "attempt": path.parent.parent.name
        if path.parent.name == "raw"
        else path.parent.name,
        "path": path,
        "elapsed_seconds": float(item["elapsed_seconds"]),
        "node_seconds": node_seconds,
        "case_sweep_seconds": sweep_seconds,
        "scope": item.get("scope"),
        "started_at_utc": item.get("started_at_utc"),
        "finished_at_utc": item.get("finished_at_utc"),
    }


def _latest_wall(root: Path, candidate_id: str, stage: str) -> dict[str, Any] | None:
    paths = sorted(
        (root / "runs" / candidate_id / stage).glob(
            "attempt-*/raw/resource-wall-clock.json"
        )
    )
    if paths:
        return _wall_item(paths[-1], stage)
    # A completed run can outlive its CRI log.  Recovery is accepted only after
    # extract_artifacts.py validates every node timing and every expected
    # benchmark artifact against the frozen run spec.  Keep that reconstructed
    # wall clock outside the immutable raw attempt and expose it explicitly in
    # the report instead of silently dropping collection time.
    recovered = sorted(
        (root / "derived" / candidate_id / stage).glob(
            "attempt-*/resource-wall-clock-recovered.json"
        )
    )
    return _wall_item(recovered[-1], stage) if recovered else None


def formal_timing(root: Path, candidate_id: str) -> dict[str, Any]:
    full = _latest_wall(root, candidate_id, "full")
    if full:
        formal = [full]
    else:
        formal = [
            item
            for item in (
                _latest_wall(root, candidate_id, "sparse"),
                _latest_wall(root, candidate_id, "audit"),
            )
            if item is not None
        ]
    probe = _latest_wall(root, candidate_id, "probe")
    return {
        "formal_jobs": formal,
        "formal_wall_seconds": sum(item["elapsed_seconds"] for item in formal) or None,
        "formal_node_seconds": (
            sum(
                float(item["node_seconds"])
                for item in formal
                if item["node_seconds"] is not None
            )
            or None
        ),
        "formal_case_sweep_seconds": (
            sum(
                float(item["case_sweep_seconds"])
                for item in formal
                if item["case_sweep_seconds"] is not None
            )
            or None
        ),
        "probe": probe,
        "successful_workflow_wall_seconds": (
            sum(item["elapsed_seconds"] for item in formal)
            + (float(probe["elapsed_seconds"]) if probe else 0.0)
        )
        or None,
    }


def _subdomain_capacity(
    root: Path, candidate_id: str, phase: str, accuracy: dict[str, Any]
) -> dict[str, Any]:
    metric = accuracy["primary"]["by_phase"][phase]
    training = accuracy["measurement_quality"]["training"][
        accuracy["primary"]["sampler"]
    ]["by_phase"][phase]["points"]
    retained = int(training) + int(metric["heldout_count"])
    if "subdomain-workload65536" in accuracy["_path"].parent.name:
        manifest = (
            root
            / "config/experiments/fpm_modeling_v2/runtime_subdomains/glm52_nvfp4/pp4/w4/"
            "prefill/baseline_auto/workload_65536/manifest.json"
        )
        return {
            "status": "passed",
            "method": "runtime-safe workload subdomain, then the same label-free sampler",
            "latency_labels_used": False,
            "counts": {
                "aic_candidate": 122,
                "capacity_eligible": retained,
                "capacity_cancelled": 122 - retained,
                "sparse_budget": int(training),
                "heldout": int(metric["heldout_count"]),
            },
            "domain_note": "PP4 Prefill 子域：B×S≤65536；不是完整 122 点域",
            "_path": manifest,
        }
    return {
        "status": "derived_from_accuracy",
        "method": "counts reconstructed from frozen train/held-out artifacts",
        "latency_labels_used": False,
        "counts": {
            "aic_candidate": retained,
            "capacity_eligible": retained,
            "capacity_cancelled": 0,
            "sparse_budget": int(training),
            "heldout": int(metric["heldout_count"]),
        },
        "domain_note": "容量修复文档未找到；只报告冻结 train/held-out 计数",
        "_path": accuracy["_path"],
    }


def _precision_from_model(model_id: str) -> dict[str, str]:
    return {
        "weights": "FP8" if model_id.startswith("glm52_fp8") else "NVFP4",
        "kv_cache": "bfloat16" if model_id.endswith("_bf16kv") else "fp8_e4m3",
        "moe": "FP8" if model_id.startswith("glm52_fp8") else "NVFP4",
    }


def _completed_results(root: Path) -> list[dict[str, Any]]:
    matrix, _ = _matrix_index(root)
    capacities = _capacity_index(root)
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "derived").glob("*__phase_*/accuracy/*/accuracy.json")):
        accuracy = load_json(path)
        accuracy["_path"] = path
        candidate_id = accuracy["candidate_id"]
        parsed = parse_candidate_id(candidate_id)
        phase = parsed["phase"]
        primary = accuracy["primary"]
        metric = primary["by_phase"][phase]
        matrix_row = matrix.get(candidate_id, {})
        capability = _latest_passed_capability(root, candidate_id)
        if capability:
            runtime = capability["runtime_evidence"]
            configuration = runtime["configuration"]
            backends = runtime["backends"]
            validation_scope = runtime["validation_scope"]
            direct_log_backends = _parse_backend_log(root, candidate_id)
            observed_attn = (backends.get("attention") or {}).get(phase) or {}
            direct_attn = (direct_log_backends.get("attention") or {}).get(phase) or {}
            if observed_attn.get("backend") in {
                None,
                "not_observed",
            } and direct_attn.get("backend") not in {None, "not_observed"}:
                backends = dict(backends)
                backends["attention"] = dict(backends.get("attention") or {})
                backends["attention"][phase] = direct_attn
                capability["_backend_evidence_path"] = direct_log_backends.get("_path")
        else:
            backends = _parse_backend_log(root, candidate_id)
            configuration = {
                "architecture": "GlmMoeDsaForCausalLM",
                "parallel_mode": parsed["mode"].upper(),
                "topology": {
                    "world_size": parsed["world"],
                    "tensor_parallel_size": parsed["tp"],
                    "pipeline_parallel_size": parsed["pp"],
                    "data_parallel_size": parsed["dp"],
                    "expert_parallel_enabled": bool(parsed["ep"]),
                },
                "precision": _precision_from_model(parsed["model"]),
            }
            validation_scope = {
                "level": "integrated FPM forward plus direct runtime log markers",
                "isolated_backend_microbenchmark": False,
                "profiler_kernel_boundary_verified": False,
            }
        capacity = capacities.get(candidate_id)
        if capacity is None:
            capacity = _subdomain_capacity(root, candidate_id, phase, accuracy)
        else:
            capacity = dict(capacity)
            capacity["domain_note"] = "完整 AIC phase 候选经当前 Engine 容量过滤"
        quality = accuracy["measurement_quality"]["validation"]["by_phase"][phase]
        rows.append(
            {
                "candidate_id": candidate_id,
                "model_id": parsed["model"],
                "mode": parsed["mode"],
                "world_size": parsed["world"],
                "phase": phase,
                "backend_variant": parsed["backend"],
                "backend_axis": (matrix_row.get("backend_variant") or {}).get(
                    "axis", "unknown"
                ),
                "configuration": configuration,
                "backends": backends,
                "validation_scope": validation_scope,
                "capacity": capacity,
                "accuracy": {
                    "sampler": primary["sampler"],
                    "predictor": primary["predictor"],
                    "heldout_count": int(metric["heldout_count"]),
                    "mape_pct": float(metric["mape_pct"]),
                    "median_ape_pct": float(metric["median_ape_pct"]),
                    "p95_ape_pct": float(metric["p95_ape_pct"]),
                    "max_ape_pct": float(metric["max_ape_pct"]),
                    "acceptance_status": metric["acceptance_status"],
                    "overall_pass": bool(primary["overall_pass"]),
                    "high_cv_points": int(quality["high_cv_points"]),
                    "validation_points": int(quality["points"]),
                },
                "timing": formal_timing(root, candidate_id),
                "evidence": {
                    "accuracy": path,
                    "capability": (
                        capability.get("_backend_evidence_path", capability["_path"])
                        if capability
                        else backends.get("_path")
                    ),
                    "capacity": capacity["_path"],
                },
            }
        )
    world_order = {8: 0, 4: 1, 16: 2}
    model_order = {
        "glm52_nvfp4": 0,
        "glm52_nvfp4_bf16kv": 1,
        "glm52_fp8": 2,
        "glm52_fp8_bf16kv": 3,
    }
    mode_order = {
        "tp4": 0,
        "tp8": 0,
        "tep4": 1,
        "tep8": 1,
        "dep4": 2,
        "dep8": 2,
        "pp4": 3,
        "tp2pp2": 4,
    }
    rows.sort(
        key=lambda item: (
            world_order.get(item["world_size"], 99),
            model_order.get(item["model_id"], 99),
            mode_order.get(item["mode"], 99),
            0 if item["phase"] == "prefill" else 1,
            0 if item["backend_variant"] == "baseline_auto" else 1,
            item["backend_variant"],
        )
    )
    return rows


def _attempts_without_terminal_result(
    root: Path, completed: set[str]
) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(
        (root / "runs").glob("*__phase_*/probe/attempt-*/control/run-spec.json")
    ):
        candidate_id = path.parents[3].name
        if candidate_id in completed:
            continue
        attempt_dir = path.parents[1]
        has_terminal = (attempt_dir / "failure-classification-v2.json").exists() or (
            root
            / "derived"
            / candidate_id
            / "probe"
            / attempt_dir.name
            / "capability.json"
        ).exists()
        if not has_terminal:
            parsed = parse_candidate_id(candidate_id)
            controller_log = attempt_dir / "control/controller.log"
            controller_started = (
                controller_log.exists() and controller_log.stat().st_size > 0
            )
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "world_size": parsed["world"],
                    "mode": parsed["mode"],
                    "phase": parsed["phase"],
                    "model_id": parsed["model"],
                    "backend_variant": parsed["backend"],
                    "status": "in_progress" if controller_started else "prepared",
                    "status_note": (
                        "controller 已启动，但尚无 capability、accuracy 或 failure terminal artifact"
                        if controller_started
                        else "仅生成 run-spec；controller 未启动，未创建 GPU Pod"
                    ),
                    "run_spec": path,
                    "controller_log": controller_log,
                }
            )
    return rows


def _failures(root: Path, completed: set[str]) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(
        (root / "runs").glob("*__phase_*/**/failure-classification-v2.json")
    ):
        item = load_json(path)
        candidate_id = item["candidate_id"]
        parsed = parse_candidate_id(candidate_id)
        if parsed["world"] not in {8, 16}:
            continue
        item["world_size"] = parsed["world"]
        item["_path"] = path
        item["evidence_path"] = path
        diagnosis_path = (
            root
            / "derived"
            / candidate_id
            / item["stage"]
            / item["attempt_id"]
            / "multinode-launch-diagnosis.json"
        )
        if diagnosis_path.exists():
            diagnosis = load_json(diagnosis_path)
            item["_failure_path"] = path
            item["_path"] = diagnosis_path
            item["failure_evidence_path"] = path
            item["evidence_path"] = diagnosis_path
            item["failure_classification"] = item["classification"]
            item["classification"] = diagnosis["classification"]
            item["root_cause"] = diagnosis["root_cause"]
            item["diagnosis_status"] = diagnosis["status"]
        item["recovered_by_later_success"] = candidate_id in completed
        rows.append(item)
    return rows


def _execution_state(root: Path) -> dict[str, Any] | None:
    path = root / "execution/fpm_modeling_v2/w16/status.json"
    if not path.exists():
        return None
    state = load_json(path)
    state["_path"] = path
    state["evidence_path"] = path
    return state


def build_summary(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    results = _completed_results(root)
    completed = {item["candidate_id"] for item in results}
    _, matrix = _matrix_index(root)
    by_world = Counter(item["world_size"] for item in results)
    by_precision = Counter(
        f"{item['configuration']['precision']['weights']} weights + "
        f"{item['configuration']['precision']['kv_cache']} KV"
        for item in results
    )
    by_axis = Counter(item["backend_axis"] for item in results)
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "scope": {
            "model": "GLM-5.2",
            "gpu": "NVIDIA B200",
            "cluster": "dynamo-nscale-dev-cluster",
            "namespace": "yuanli-aic",
            "world_sizes": [4, 8, 16],
            "prefill_past_kv_policy": matrix["prefill_past_kv_policy"],
            "scheduler_policy": matrix["scheduler_policy"],
            "scheduler_sha256": matrix["scheduler_sha256"],
            "quality_gate_policy": matrix["quality_gate_policy"],
        },
        "method": matrix["case_policy"],
        "acceptance": matrix["case_policy"]["accuracy_thresholds_pct"],
        "counts": {
            "completed_phase_results": len(results),
            "passed_phase_results": sum(
                item["accuracy"]["overall_pass"] for item in results
            ),
            "by_world_size": dict(sorted(by_world.items())),
            "by_precision": dict(sorted(by_precision.items())),
            "by_backend_axis": dict(sorted(by_axis.items())),
            "formal_collection_wall_seconds_sum": sum(
                float(item["timing"]["formal_wall_seconds"] or 0) for item in results
            ),
            "formal_collection_node_seconds_sum": sum(
                float(item["timing"]["formal_node_seconds"] or 0) for item in results
            ),
        },
        "results": results,
        "in_progress": _attempts_without_terminal_result(root, completed),
        "failures": _failures(root, completed),
        "execution_state": _execution_state(root),
        "evidence": {
            "matrix": root / "manifests/fpm_modeling_v2_matrix.json",
            "sampling_design": root / "manifests/sampling_design.json",
            "interpolation_freeze": root / "manifests/interpolation_method_freeze.json",
            "previous_report": root / "reports/glm52-4gpu-experiment-report.html",
        },
    }


def _backend_text(result: dict[str, Any]) -> tuple[str, str, str]:
    backends = result["backends"]
    attention = backends.get("attention") or {}
    phase = result["phase"]
    attn = (attention.get(phase) or {}).get("backend", "not_observed")
    if phase == "prefill" and (attention.get(phase) or {}).get("implementation"):
        attn += f" ({attention[phase]['implementation']})"
    moe = (backends.get("moe") or {}).get("backend", "not_observed")
    communication = backends.get("communication") or {}
    groups = communication.get("group_dispatch_order") or {}
    parts = [
        f"{group.upper()}: {' → '.join(order)}"
        for group, order in sorted(groups.items())
        if order and group in {"tp", "pp", "ep", "dp"}
    ]
    versions = communication.get("versions") or []
    library = communication.get("library", "not_observed")
    if versions:
        parts.append(f"{library} {', '.join(versions)}")
    elif library:
        parts.append(str(library))
    return str(attn), str(moe), "; ".join(parts) or "not_observed"


def _compact_failure(item: dict[str, Any]) -> str:
    cause = (
        item.get("root_cause") or "没有结构化 root_cause；见 controller/log evidence"
    )
    cause = re.sub(r"\s+", " ", cause).strip()
    return cause if len(cause) <= 190 else cause[:187] + "…"


def render(root: Path, summary: dict[str, Any]) -> str:
    results = summary["results"]
    result_rows = []
    backend_rows = []
    timing_rows = []
    for item in results:
        config = item["configuration"]
        topology = config["topology"]
        precision = config["precision"]
        capacity = item["capacity"]["counts"]
        accuracy = item["accuracy"]
        timing = item["timing"]
        topology_text = (
            f"TP{topology['tensor_parallel_size']} / PP{topology['pipeline_parallel_size']} / "
            f"DP{topology['data_parallel_size']} / EP={'on' if topology['expert_parallel_enabled'] else 'off'}"
        )
        result_rows.append(
            [
                str(item["world_size"]),
                html.escape(item["mode"].upper()),
                html.escape(item["phase"]),
                f"{html.escape(str(precision['weights']))} / {html.escape(str(precision['kv_cache']))}",
                html.escape(item["backend_variant"]),
                html.escape(topology_text),
                f"{capacity['capacity_eligible']} / {capacity['aic_candidate']}",
                f"{capacity['sparse_budget']} / {capacity['heldout']}",
                _pct(accuracy["mape_pct"]),
                _pct(accuracy["p95_ape_pct"]),
                _pct(accuracy["max_ape_pct"]),
                f"{accuracy['high_cv_points']}/{accuracy['validation_points']}",
                _seconds(timing["formal_wall_seconds"]),
                _badge(
                    "passed" if accuracy["overall_pass"] else "failed",
                    "通过" if accuracy["overall_pass"] else "失败",
                ),
                _href(root, item["evidence"]["accuracy"], "accuracy.json"),
            ]
        )
        attn, moe, communication = _backend_text(item)
        backend_rows.append(
            [
                str(item["world_size"]),
                html.escape(item["mode"].upper()),
                html.escape(item["phase"]),
                html.escape(item["backend_variant"]),
                html.escape(attn),
                html.escape(moe),
                html.escape(communication),
                _href(root, item["evidence"]["capability"], "runtime evidence")
                if item["evidence"]["capability"]
                else "—",
            ]
        )
        formal_jobs = (
            " + ".join(
                f"{row['stage']}/{row['attempt']}" for row in timing["formal_jobs"]
            )
            or "—"
        )
        timing_rows.append(
            [
                str(item["world_size"]),
                html.escape(item["mode"].upper()),
                html.escape(item["phase"]),
                html.escape(item["backend_variant"]),
                html.escape(formal_jobs),
                _seconds(timing["formal_wall_seconds"]),
                _seconds(timing["formal_node_seconds"]),
                _seconds(timing["formal_case_sweep_seconds"]),
                _seconds(
                    timing["probe"]["elapsed_seconds"] if timing["probe"] else None
                ),
            ]
        )

    in_progress_rows = [
        [
            str(item["world_size"]),
            html.escape(item["model_id"]),
            html.escape(item["mode"].upper()),
            html.escape(item["phase"]),
            html.escape(item["backend_variant"]),
            _badge(
                item["status"],
                "controller 已启动"
                if item["status"] == "in_progress"
                else "已准备、未启动",
            ),
            html.escape(item["status_note"]),
            _href(root, item["run_spec"], "run-spec"),
        ]
        for item in summary["in_progress"]
    ]
    if not in_progress_rows:
        in_progress_rows = [
            ["—", "—", "—", "—", "—", _badge("missing", "无未完成 artifact"), "—", "—"]
        ]

    # Keep the global report readable: show the latest unresolved terminal
    # artifact per candidate. Earlier failed attempts that have a later frozen
    # accuracy result remain in the machine-readable summary, not as a ledger
    # of every retry in the HTML.
    unresolved_by_candidate: dict[str, dict[str, Any]] = {}
    for item in summary["failures"]:
        if not item["recovered_by_later_success"]:
            unresolved_by_candidate[item["candidate_id"]] = item
    displayed_failures = list(unresolved_by_candidate.values())
    recovered_attempts = sum(
        bool(item["recovered_by_later_success"]) for item in summary["failures"]
    )
    unresolved_attempts = len(summary["failures"]) - recovered_attempts
    failure_rows = []
    for item in displayed_failures:
        failure_rows.append(
            [
                str(item["world_size"]),
                html.escape(item["candidate_id"]),
                f"{html.escape(item['stage'])}/{html.escape(item['attempt_id'])}",
                html.escape(item["classification"]),
                html.escape(_compact_failure(item)),
                str(item.get("gpu_pods_created", "—")),
                _badge("recovered", "后续已成功")
                if item["recovered_by_later_success"]
                else _badge(item.get("status", "failed"), item.get("status", "failed")),
                _href(
                    root,
                    item["evidence_path"],
                    "diagnosis JSON"
                    if item.get("diagnosis_status")
                    else "failure JSON",
                ),
            ]
        )

    coverage = defaultdict(lambda: defaultdict(list))
    for item in results:
        precision = item["configuration"]["precision"]
        key = f"{precision['weights']} / {precision['kv_cache']}"
        coverage[item["world_size"]][key].append(item)
    coverage_rows = []
    for world in (4, 8, 16):
        if world not in coverage:
            coverage_rows.append(
                [str(world), "—", "—", _badge("missing", "尚无正式精度结果")]
            )
            continue
        for precision, items in sorted(coverage[world].items()):
            passed = sum(item["accuracy"]["overall_pass"] for item in items)
            labels = [
                f"{item['mode'].upper()}-{item['phase']}-{item['backend_variant']}"
                for item in items
            ]
            coverage_rows.append(
                [
                    str(world),
                    html.escape(precision),
                    "<br>".join(html.escape(x) for x in sorted(labels)),
                    _badge(
                        "passed" if passed == len(items) else "failed",
                        f"{passed}/{len(items)} 通过",
                    ),
                ]
            )

    capacity_rows = []
    for item in results:
        counts = item["capacity"]["counts"]
        capacity_rows.append(
            [
                str(item["world_size"]),
                html.escape(item["mode"].upper()),
                html.escape(item["phase"]),
                html.escape(item["backend_variant"]),
                str(counts["aic_candidate"]),
                str(counts["capacity_eligible"]),
                str(counts["capacity_cancelled"]),
                str(counts["sparse_budget"]),
                str(counts["heldout"]),
                html.escape(item["capacity"].get("domain_note", "")),
                _href(root, item["evidence"]["capacity"], "capacity/domain evidence"),
            ]
        )

    generated = html.escape(summary["generated_at"])
    counts = summary["counts"]
    w4 = counts["by_world_size"].get(4, counts["by_world_size"].get("4", 0))
    w8 = counts["by_world_size"].get(8, counts["by_world_size"].get("8", 0))
    w16 = counts["by_world_size"].get(16, counts["by_world_size"].get("16", 0))
    pass_by_world = Counter(
        item["world_size"] for item in results if item["accuracy"]["overall_pass"]
    )
    failed_results = [item for item in results if not item["accuracy"]["overall_pass"]]
    failed_result_text = (
        "；".join(
            f"{item['model_id']} {item['mode'].upper()} {item['phase']} "
            f"MAPE={_pct(item['accuracy']['mape_pct'])}、P95={_pct(item['accuracy']['p95_ape_pct'])}"
            for item in failed_results
        )
        or "无"
    )
    execution_state = summary.get("execution_state")
    w16_paused = bool(execution_state and execution_state.get("status") == "paused")
    w16_failures = [item for item in summary["failures"] if item["world_size"] == 16]
    w16_prepared = [item for item in summary["in_progress"] if item["world_size"] == 16]
    w16_state_evidence = (
        _href(root, execution_state["evidence_path"], "16卡执行状态")
        if execution_state
        else "—"
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLM-5.2 B200 FPM 阶段实验报告</title>
<style>
:root{{--bg:#f5f7fb;--card:#fff;--text:#172033;--muted:#637083;--line:#dfe5ef;--blue:#2855d9;--ok:#087f5b;--warn:#b36b00;--bad:#c92a2a;--pending:#5f6877}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}}main{{max-width:1560px;margin:auto;padding:30px}}h1{{font-size:34px;margin:0 0 8px}}h2{{font-size:24px;margin:34px 0 12px}}h3{{font-size:18px;margin:22px 0 8px}}p{{margin:8px 0}}a{{color:var(--blue);text-decoration:none}}a:hover{{text-decoration:underline}}code{{background:#eef2f9;padding:2px 5px;border-radius:4px}}
.hero{{background:linear-gradient(135deg,#172554,#2855d9);color:white;border-radius:18px;padding:28px 32px;box-shadow:0 14px 36px #16388b2b}}.hero .muted{{color:#dbe4ff}}.cards{{display:grid;grid-template-columns:repeat(5,minmax(160px,1fr));gap:12px;margin:16px 0}}.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;box-shadow:0 4px 14px #1c28440c}}.card b{{display:block;font-size:27px}}.card span{{color:var(--muted)}}
.callout{{background:#fff8e6;border-left:5px solid #f59f00;padding:14px 16px;border-radius:8px;margin:14px 0}}.callout.ok{{background:#ebfbee;border-color:var(--ok)}}.callout.bad{{background:#fff5f5;border-color:var(--bad)}}.table-wrap{{overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:12px}}table{{border-collapse:collapse;width:100%;min-width:980px}}th,td{{padding:9px 11px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}}th{{position:sticky;top:0;background:#eef2f9;font-size:13px;white-space:nowrap}}tr:last-child td{{border-bottom:0}}.badge{{display:inline-block;border-radius:999px;padding:3px 8px;font-size:12px;font-weight:700;white-space:nowrap}}.badge.ok{{color:var(--ok);background:#d3f9d8}}.badge.warn{{color:var(--warn);background:#fff3bf}}.badge.bad{{color:var(--bad);background:#ffe3e3}}.badge.pending{{color:var(--pending);background:#e9ecef}}.flow{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:14px 0}}.flow div{{background:white;border:1px solid var(--line);border-radius:12px;padding:14px}}.flow b{{display:block;color:var(--blue);font-size:18px}}.evidence{{font-size:12px;color:var(--muted);word-break:break-all}}footer{{color:var(--muted);margin:34px 0 10px;font-size:12px}}ul,ol{{padding-left:22px}}@media(max-width:900px){{main{{padding:14px}}.cards,.flow{{grid-template-columns:1fr}}h1{{font-size:27px}}}}
</style></head><body><main>
<section class="hero"><h1>GLM-5.2 · B200 FPM 阶段实验报告</h1><p class="muted">截至 {
        generated
    }。实验仍在继续；本页只把已经有 frozen accuracy、运行日志、配置和计时证据的结果写成结论。</p></section>
<div class="cards">
  <div class="card"><b>{
        counts["completed_phase_results"]
    }</b><span>已完成 phase-level 精度面</span></div>
  <div class="card"><b>{w4} / {w8} / {
        w16
    }</b><span>4 卡 / 8 卡 / 16 卡已完成精度面</span></div>
  <div class="card"><b>{counts["passed_phase_results"]} / {
        counts["completed_phase_results"]
    }</b><span>满足 MAPE&lt;10%、P95&lt;30%</span></div>
  <div class="card"><b>{
        len(summary["in_progress"])
    }</b><span>已有 attempt、无 terminal artifact</span></div>
  <div class="card"><b>{
        _seconds(counts["formal_collection_wall_seconds_sum"])
    }</b><span>正式采集 Job wall 求和，不是 campaign 墙钟</span></div>
</div>
<div class="callout bad"><b>不能写成“GLM-5.2 全部完成”。</b>当前共有 {
        counts["completed_phase_results"]
    } 个正式 phase-level 精度面，{counts["passed_phase_results"]} 个通过。4 卡为 {
        pass_by_world.get(4, 0)
    }/{w4}，8 卡为 {pass_by_world.get(8, 0)}/{w8}，16 卡为 {pass_by_world.get(16, 0)}/{
        w16
    }。不达标结果：{html.escape(failed_result_text)}。16 卡尚无正式精度结果，{
        "并已按当前安排暂停新任务。" if w16_paused else "仍待执行。"
    }</div>

<h2>1. 当前结果总表</h2>
{
        _table(
            [
                "GPU",
                "模式",
                "阶段",
                "权重 / KV",
                "Backend variant",
                "拓扑",
                "合法 / AIC",
                "采样 / Held-out",
                "MAPE",
                "P95",
                "Max",
                "高 CV",
                "正式 Job wall",
                "结果",
                "证据",
            ],
            result_rows,
        )
    }
<p>所有数值直接来自每个 candidate 的 frozen <code>accuracy.json</code>。质量 CV 按当前要求只记录、不作为硬门禁。PP4 Prefill 结果只适用于 <code>B×S≤65536</code> 的 110 点可运行子域。</p>

<h2>2. 覆盖面一览</h2>
{_table(["GPU", "权重 / KV", "已完成的模式-阶段-variant", "状态"], coverage_rows)}
<div class="callout"><b>精度与 backend 是两个不同维度。</b>上表的“通过”表示该 candidate 的稀疏插值精度通过；只有下一节 runtime evidence 明确观测到的 backend 才能写成已验证。尤其 FP8 MoE 日志当前为 <code>not_observed</code>，不能从“FP8 权重”反推实际 MoE backend。</div>

<h2>3. 实际运行 Backend</h2>
{
        _table(
            ["GPU", "模式", "阶段", "Variant", "Attention", "MoE", "通信", "证据"],
            backend_rows,
        )
    }
<p>证据级别是 integrated FPM forward + resolved config + runtime log marker；不是独立 Attention/MoE/通信 microbenchmark，也没有 profiler kernel-boundary 证明。通信 dispatch 是 vLLM 的候选顺序记录，不等价于每个 forward 的单 kernel 归因。</p>

<h2>4. 选点与插值方法（与上一份报告保持一致）</h2>
<div class="flow"><div><b>AIC 候选域</b>Prefill 122 / Decode 184<br>Prefill 固定 P=0</div><div><b>Anchor</b>先保留边界、Bmin 长度地标和 Batch 边界链</div><div><b>Halton</b>基数 2/3 的二维低差异目标投影到真实 AIC 点</div><div><b>Maximin</b>在 (uB,uL,uW) 里逐次补最大空洞</div><div><b>Capacity backfill</b>被过滤点按角色在合法 AIC 域无标签补齐</div></div>
<h3>4.1 候选、预算与 Anchor</h3>
<p>候选不是任意生成的 shape，而是 AIC Attention 的有限坐标域。Prefill 将 AIC context 坐标投影为 <code>P=0</code> 后对 <code>(B,S)</code> 去重；Decode 使用 AIC generation 的 <code>(B,P)</code> 坐标。每个 phase 的预算为 48，且不超过候选数的一半。</p>
<ul><li>全局四角：最小/最大 Batch 各自的最小/最大合法长度。</li><li>最小 Batch 长度地标：Prefill 保留 AIC 中实际存在的 2 的幂；Decode 使用既定指数步长地标。</li><li>Batch 边界链：排序后每隔一个 Batch 取一个，并保留最后一个 Batch；每个 Batch 取最小/最大合法长度。</li><li>同一点可承担多个 Anchor 角色，但预算只计一次；Anchor 必须来自真实 AIC 候选，不能绕过 Engine 容量。</li></ul>
<h3>4.2 Halton、Maximin 与补点</h3>
<p>采样几何是 <code>uB=norm(log2(B))</code>、<code>uL=sqrt(norm(log2(L)))</code>、<code>uW=norm(log2(B×L))</code>。短长度因 sqrt 变换获得更高分辨率。顺序固定为 <code>Anchor → Halton → Maximin</code>：Halton 的 (2,3) 低差异目标投影到最近未选 AIC 点；Maximin 每次选择距当前集合最远的合法点。</p>
<p>真实 Engine capacity 扫描后，Anchor 先按角色覆盖和几何距离补，Halton 按原目标最近点补，Maximin 重新计算覆盖空洞。补点只能来自同一 AIC 候选域、容量合法且尚未选择的点，不能读取 latency；合法点不足预算时必须失败，不能静默缩减。</p>
<h3>4.3 Held-out 与统一插值</h3>
<p>容量合法集为 <code>E</code>、修复后的训练点为 <code>T</code>，验证集为 <code>H=E−T</code>。主插值器统一为 <code>workload_log_latency_local_quadratic12</code>，但每个 topology/backend/phase 独立拟合。插值坐标为归一化 log(B)、log(L)、log(B×L)，在最近 12 个训练点上，以目标点为中心使用特征 <code>[1,ΔB,ΔL,ΔB²,ΔB×ΔL,ΔL²]</code> 拟合 log-latency；逆距离加权，非截距 ridge=0.001，输出为 <code>exp(β0)</code>。</p>
<div class="callout"><b>数据隔离：</b>Anchor/Halton/Maximin、capacity 补点和主插值器均在 held-out latency 读取前冻结。完整点只用于验证，不参与选点或补点。</div>

<h2>5. 候选、容量过滤和正式点数</h2>
{
        _table(
            [
                "GPU",
                "模式",
                "阶段",
                "Variant",
                "AIC 候选",
                "合法/保留域",
                "过滤",
                "采样",
                "Held-out",
                "边界",
                "证据",
            ],
            capacity_rows,
        )
    }
<p>容量过滤发生在正式 train/held-out 切分之前。正式 case 关闭静默容量过滤；如果冻结点仍非法，任务应报错而不是少测一个点。</p>

<h2>6. 耗时</h2>
{
        _table(
            [
                "GPU",
                "模式",
                "阶段",
                "Variant",
                "正式阶段",
                "Job wall",
                "Node process",
                "Case sweep",
                "成功 probe wall",
            ],
            timing_rows,
        )
    }
<p><b>口径：</b>Job wall 是 LWS 创建到最后 result writer 成功；Node process 是 worker 内部 validated timing；Case sweep 仅覆盖 case 循环。三者不能混算。表中正式耗时：8 卡 combined full 是一次 Engine 内完成 sparse+held-out；4 卡通常是 sparse + audit 两个 Job。TEP8 Decode 的 Job wall 包含长时间 Pending，因此 29m 09.6s 与 5m 07.4s 的 node process 差异是排队时间，不是 FPM case 本身变慢。</p>

<h2>7. 已准备但尚未形成 terminal 结果的 attempt</h2>
{
        _table(
            ["GPU", "模型", "模式", "阶段", "Variant", "状态", "解释", "证据"],
            in_progress_rows,
        )
    }
<p>这一节是文件系统快照：只有 run-spec 已创建但尚无 capability、accuracy 或 failure terminal artifact 时才列入。空 controller log 表示尚未启动，不能写成运行中；它也不替代 Kubernetes 实时状态。</p>

<h2>8. 8/16 卡异常、阻塞与恢复</h2>
{
        _table(
            [
                "GPU",
                "Candidate",
                "阶段/Attempt",
                "分类",
                "原因",
                "GPU Pods",
                "当前结论",
                "证据",
            ],
            failure_rows,
        )
        if failure_rows
        else "<p>没有 8/16 卡 failure artifact。</p>"
    }
<p>为避免把报告写成重试流水账，表格只展示每个尚无正式结果 candidate 的最新 terminal artifact。机器可读摘要保留全部 {
        len(summary["failures"])
    } 个 8/16 卡 failure artifact，其中 {recovered_attempts} 个已被后续正式结果恢复，{
        unresolved_attempts
    } 个分布在 {len(displayed_failures)} 个尚无正式结果的 candidate 上。</p>
<ul><li>FP8 模型路径最初指向不存在的 <code>/model-cache/glm-5.2-fp8</code>，404 后改为已缓存 snapshot；这是资产错误，不是模型不支持。</li><li>FP8 TP8 Prefill 在 <code>gpu_memory_utilization=0.94</code> 的 MoE prepare 阶段申请 12.37 GiB 时 OOM；phase-specific 降到 0.90 后，probe 3/3、full 122/122 完成，精度通过。</li><li>cluster preflight blocked 的 attempt 没有创建 GPU Pod，不计作运行失败；后续有成功 result 的行标记为“后续已成功”。</li></ul>
<div class="callout"><b>16 卡状态不是模型结论。</b>已记录 {
        len(w16_failures)
    } 个 terminal attempt：DEP16 Decode 在第二个 worker 创建前因 LeaderWorkerSet 派生 label 超过 Kubernetes 63 字符限制而停止，run-id 上限已从 52 修到 50，scheduler 未修改；DEP16 Prefill 在 cluster preflight 被阻塞且创建 0 个 GPU Pod。另有 {
        len(w16_prepared)
    } 个仅生成 run-spec、controller 未启动的 attempt。当前不启动新的 16 卡任务。证据：{
        w16_state_evidence
    }。</div>

<h2>9. 当前结论与剩余工作</h2>
<div class="callout ok"><b>已经成立：</b>同一套 AIC candidate → Anchor/Halton/Maximin → capacity backfill → local quadratic-12 方法已在 {
        counts["completed_phase_results"]
    } 个 GLM-5.2 phase 验证面上复用，{
        counts["passed_phase_results"]
    } 个达到 MAPE&lt;10%、P95&lt;30%。4 卡 {pass_by_world.get(4, 0)}/{
        w4
    } 全部通过；8 卡在 NVFP4/FP8、FP8/BF16 KV、TP/TEP/DEP 与可行 Prefill PP 组合上形成 {
        w8
    } 个结果，其中 {pass_by_world.get(8, 0)} 个通过。</div>
<div class="callout bad"><b>尚未成立：</b>8 卡仍有两个 BF16-KV Prefill 面未达到门槛：{
        html.escape(failed_result_text)
    }。这说明当前固定预算与统一插值方法尚不能宣称对所有配置普适；需要重新检查这些 held-out 高误差区域及选点覆盖。8 卡按并行/phase 逐组切换 Attention、MoE、通信 backend 的覆盖仍不完整；16 卡目前暂停且没有正式精度结果。PP4 当前只证明小 workload 子域，不代表完整 122 个 Prefill AIC 点。</div>

<h2>10. 证据与复现入口</h2>
{
        _table(
            ["资产", "位置"],
            [
                [
                    "本阶段机器可读摘要",
                    _href(root, root / "reports/glm52-modeling-progress-summary.json"),
                ],
                ["Modeling-v2 候选矩阵", _href(root, summary["evidence"]["matrix"])],
                ["AIC 采样冻结", _href(root, summary["evidence"]["sampling_design"])],
                [
                    "插值方法冻结",
                    _href(root, summary["evidence"]["interpolation_freeze"]),
                ],
                [
                    "上一份 4 卡详细报告",
                    _href(root, summary["evidence"]["previous_report"]),
                ],
                ["16 卡执行状态", w16_state_evidence],
                [
                    "本报告生成器",
                    _href(root, root / "src/fpm_campaign/report_progress.py"),
                ],
                [
                    "生成命令入口",
                    _href(root, root / "scripts/generate_progress_report.py"),
                ],
            ],
        )
    }
<p class="evidence">Scheduler policy: {
        html.escape(summary["scope"]["scheduler_policy"])
    }; SHA256: {
        html.escape(summary["scope"]["scheduler_sha256"])
    }。本报告只读取 raw/derived/config/manifest，写入 reports，不修改 scheduler 或原始证据。</p>
<footer>由 <code>scripts/generate_progress_report.py</code> 可重复生成。阶段性 HTML 是派生资产；后续实验落盘后重新运行即可刷新结果。</footer>
</main></body></html>"""


def generate(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    summary = build_summary(root)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports / "glm52-modeling-progress-summary.json", _json_safe(summary))
    (reports / "glm52-modeling-progress-report.html").write_text(
        render(root, summary), encoding="utf-8"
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
                "report": str(
                    args.root / "reports/glm52-modeling-progress-report.html"
                ),
                "summary": str(
                    args.root / "reports/glm52-modeling-progress-summary.json"
                ),
                "completed_phase_results": summary["counts"]["completed_phase_results"],
                "passed_phase_results": summary["counts"]["passed_phase_results"],
                "in_progress": len(summary["in_progress"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
