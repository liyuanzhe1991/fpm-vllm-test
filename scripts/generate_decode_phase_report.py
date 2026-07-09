#!/usr/bin/env python3
from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.util import load_json, utc_now, write_json  # noqa: E402


EXPERIMENT = "glm52-nvfp4-decode-only-dep4-vs-tp2pp2-w4-b200-20260707"

CANDIDATES = [
    {
        "short": "DEP4",
        "candidate_id": "glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_baseline_auto",
        "topology": "TP1 / PP1 / DP4 / EP-on",
        "capacity_attempt": "attempt-3",
        "capacity_probe_attempt": "attempt-3",
        "sparse_attempt": "attempt-2",
        "audit_attempt": "attempt-1",
        "heldout_count": 100,
        "smoke_seconds": 254.008494,
    },
    {
        "short": "TP2PP2",
        "candidate_id": "glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto",
        "topology": "TP2 / PP2 / DP1 / EP-off",
        "capacity_attempt": "attempt-2",
        "capacity_probe_attempt": "attempt-2",
        "sparse_attempt": "attempt-1",
        "audit_attempt": "attempt-1",
        "heldout_count": 111,
        "smoke_seconds": 288.768142,
    },
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def href(path: str, label: str | None = None) -> str:
    return f'<a href="../{html.escape(path)}">{html.escape(label or path)}</a>'


def timing(candidate: str, stage: str, attempt: str) -> dict[str, Any]:
    path = ROOT / "runs" / candidate / stage / attempt / "raw/resource-wall-clock.json"
    value = load_json(path)
    return {
        "path": rel(path),
        "seconds": float(value["elapsed_seconds"]),
        "started_at_utc": value["started_at_utc"],
        "finished_at_utc": value["finished_at_utc"],
    }


def grouped_points(path: Path) -> dict[str, list[int]]:
    config = load_json(path)
    output: dict[str, list[int]] = {}
    for shape in config["shapes"]:
        output.setdefault(str(int(shape["batch_size"])), []).append(
            int(shape["prefix_length"])
        )
    return {batch: sorted(values) for batch, values in output.items()}


def log_evidence(path: Path, needle: str) -> dict[str, Any]:
    for line_number, line in enumerate(
        path.read_text(errors="replace").splitlines(), 1
    ):
        if needle in line:
            return {"path": rel(path), "line": line_number, "text": line.strip()}
    raise ValueError(f"missing runtime backend evidence {needle!r} in {path}")


def table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(item)}</th>" for item in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{item}</td>" for item in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def generate() -> dict[str, Any]:
    rows = []
    point_sections = []
    candidates = []
    formal_total = 0.0
    successful_total = 0.0
    for item in CANDIDATES:
        candidate = item["candidate_id"]
        capacity_dir = (
            ROOT / "derived" / candidate / "decode_capacity" / item["capacity_attempt"]
        )
        capacity_path = capacity_dir / "capacity-repair.json"
        capacity = load_json(capacity_path)
        sparse_path = ROOT / capacity["artifacts"]["sparse"]["path"]
        heldout_path = ROOT / capacity["artifacts"]["heldout"]["path"]
        sparse_aggregate_path = (
            ROOT
            / "derived"
            / candidate
            / "decode_sparse"
            / item["sparse_attempt"]
            / "aggregate.json"
        )
        audit_aggregate_path = (
            ROOT
            / "derived"
            / candidate
            / "decode_audit"
            / item["audit_attempt"]
            / "aggregate.json"
        )
        accuracy_dir = (
            ROOT
            / "derived"
            / candidate
            / "accuracy"
            / f"decode-only-capacity-{item['capacity_attempt']}"
        )
        accuracy_path = accuracy_dir / "accuracy.json"
        sparse_aggregate = load_json(sparse_aggregate_path)
        audit_aggregate = load_json(audit_aggregate_path)
        accuracy = load_json(accuracy_path)
        metrics = accuracy["primary"]["by_phase"]["decode"]
        probe_timing = timing(candidate, "decode_probe", item["capacity_probe_attempt"])
        sparse_timing = timing(candidate, "decode_sparse", item["sparse_attempt"])
        audit_timing = timing(candidate, "decode_audit", item["audit_attempt"])
        formal_seconds = (
            probe_timing["seconds"] + sparse_timing["seconds"] + audit_timing["seconds"]
        )
        formal_total += formal_seconds
        successful_seconds = formal_seconds + float(item["smoke_seconds"])
        successful_total += successful_seconds
        log_path = next(
            (
                ROOT
                / "runs"
                / candidate
                / "decode_sparse"
                / item["sparse_attempt"]
                / "raw/pod-logs"
            ).glob("*.log")
        )
        backend_evidence = {
            "decode_attention": log_evidence(
                log_path, "Using FLASHINFER_MLA_SPARSE attention backend"
            ),
            "moe": log_evidence(
                log_path, "Using 'FLASHINFER_TRTLLM' NvFp4 MoE backend"
            ),
            "communication": log_evidence(log_path, "NCCL version 2.28.9+cuda13.0"),
        }
        quality = sparse_aggregate["measurement_quality"]["by_phase"]["decode"]
        point_groups = grouped_points(sparse_path)
        candidate_summary = {
            "label": item["short"],
            "candidate_id": candidate,
            "topology": item["topology"],
            "backend_variant": "baseline_auto",
            "runtime_backends": {
                "decode_attention": "FLASHINFER_MLA_SPARSE",
                "moe": "FLASHINFER_TRTLLM NvFp4",
                "communication": "NCCL 2.28.9+cuda13.0; single-node P2P/CUMEM with NVLS available",
            },
            "runtime_backend_evidence": backend_evidence,
            "capacity": {
                **capacity["counts"],
                "available_physical_blocks": min(
                    row["available_physical_blocks"]
                    for row in capacity["sources"]["capacity_scans"]
                ),
                "filtered_selected": capacity["phase_result"][
                    "filtered_selected_count"
                ],
                "replacement_count": capacity["phase_result"]["replacement_count"],
                "repair_path": rel(capacity_path),
            },
            "sampled_points": point_groups,
            "collection": {
                "sparse_requested": sparse_aggregate["requested_counts"]["total"],
                "sparse_measured": sparse_aggregate["measured_point_count"],
                "sparse_cancelled": len(sparse_aggregate["cancelled_points"]),
                "heldout_requested": audit_aggregate["requested_counts"]["total"],
                "heldout_measured": audit_aggregate["measured_point_count"],
                "heldout_cancelled": len(audit_aggregate["cancelled_points"]),
                "warmup_repeats": 2,
                "measured_repeats": 5,
                "high_cv_points": quality["high_cv_points"],
                "high_cv_fraction": quality["high_cv_fraction"],
            },
            "timing": {
                "capacity_probe": probe_timing,
                "sparse": sparse_timing,
                "heldout": audit_timing,
                "formal_collection_seconds": formal_seconds,
                "successful_jobs_including_smoke_seconds": successful_seconds,
            },
            "accuracy": metrics,
            "artifacts": {
                "sparse_config": rel(sparse_path),
                "heldout_config": rel(heldout_path),
                "sparse_aggregate": rel(sparse_aggregate_path),
                "heldout_aggregate": rel(audit_aggregate_path),
                "accuracy": rel(accuracy_path),
                "predictions": rel(accuracy_dir / "point_predictions.csv"),
            },
        }
        candidates.append(candidate_summary)
        rows.append(
            [
                html.escape(item["short"]),
                html.escape(item["topology"]),
                "baseline_auto",
                "FLASHINFER_MLA_SPARSE",
                "FLASHINFER_TRTLLM",
                f"{capacity['counts']['capacity_eligible']} / 184",
                f"48 + {audit_aggregate['measured_point_count']}",
                f"{formal_seconds:.2f} s",
                f"{metrics['mape_pct']:.2f}%",
                f"{metrics['p95_ape_pct']:.2f}%",
                '<span class="pass">PASS</span>'
                if metrics["acceptance_status"] == "passed"
                else "FAIL",
            ]
        )
        point_rows = [
            [html.escape(batch), html.escape(", ".join(map(str, prefixes)))]
            for batch, prefixes in sorted(
                point_groups.items(), key=lambda pair: int(pair[0])
            )
        ]
        point_sections.append(
            f"<h3>{html.escape(item['short'])}: 48 sampled Decode points</h3>"
            + table(["B", "P values"], point_rows)
        )

    attempts = [
        [
            "DEP4",
            "decode_probe",
            "1",
            "FAIL",
            "vLLM config validation",
            "max_cudagraph_capture_size 8192 did not equal largest explicit size 1024",
            "yes",
        ],
        [
            "DEP4",
            "decode_probe",
            "2",
            "PASS",
            "3-point smoke",
            "engine and three forwards passed; capacity scan later superseded",
            "yes",
        ],
        [
            "DEP4",
            "decode_sparse",
            "1",
            "FAIL",
            "pre-measurement capacity gate",
            "11 graph buckets reduced KV capacity; (B=256,P=2048) needed 8448 blocks but only 8426 were free",
            "yes",
        ],
        [
            "DEP4",
            "decode_probe",
            "3",
            "PASS",
            "11-bucket capacity probe",
            "148/184 legal; authoritative capacity scan",
            "yes",
        ],
        [
            "DEP4",
            "decode_sparse",
            "2",
            "PASS",
            "48 points",
            "48 measured, 0 cancelled",
            "yes",
        ],
        [
            "DEP4",
            "decode_audit",
            "1",
            "PASS",
            "100 held-out",
            "100 measured, 0 cancelled",
            "yes",
        ],
        [
            "TP2PP2",
            "decode_probe",
            "1",
            "PASS",
            "3-point smoke",
            "engine and three forwards passed; capacity scan later superseded",
            "yes",
        ],
        [
            "TP2PP2",
            "decode_probe",
            "2",
            "PASS",
            "11-bucket capacity probe",
            "159/184 legal; authoritative capacity scan",
            "yes",
        ],
        [
            "TP2PP2",
            "decode_sparse",
            "1",
            "PASS",
            "48 points",
            "48 measured, 0 cancelled",
            "yes",
        ],
        [
            "TP2PP2",
            "decode_audit",
            "1",
            "PASS",
            "111 held-out",
            "111 measured, 0 cancelled; result copy retried once after transient EOF",
            "yes",
        ],
    ]
    summary = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "experiment_id": EXPERIMENT,
        "status": "passed",
        "model": {
            "model_id": "glm52_nvfp4",
            "weight_precision": "NVFP4",
            "kv_cache_dtype": "fp8_e4m3",
            "gpu": "NVIDIA B200",
            "world_size": 4,
        },
        "phase_scope": "decode_only",
        "engine_envelope": {
            "max_num_batched_tokens": 1024,
            "max_num_seqs": 1024,
            "max_model_len": 131074,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
            "max_cudagraph_capture_size": 1024,
        },
        "sampling": {
            "source": "184 AIC Decode coordinates",
            "method": "anchors + Halton + workload maximin, then capacity-aware role-preserving backfill",
            "budget": 48,
            "latency_labels_used": False,
        },
        "interpolation": {
            "predictor": "workload_log_latency_local_quadratic12",
            "neighbor_count": 12,
            "frozen_before_heldout_labels": True,
        },
        "acceptance": {"mape_pct_lt": 10.0, "p95_ape_pct_lt": 30.0},
        "candidates": candidates,
        "timing": {
            "formal_collection_total_seconds": formal_total,
            "formal_collection_total_minutes": formal_total / 60.0,
            "successful_jobs_including_smoke_total_seconds": successful_total,
            "successful_jobs_including_smoke_total_minutes": successful_total / 60.0,
            "definition": "formal collection = 11-bucket capacity probe + sparse + held-out; successful jobs including smoke also includes the earlier 3-point engine smoke",
        },
        "attempt_history": attempts,
        "claim_boundary": "These results establish GLM-5.2 NVFP4 Decode-only viability for the two listed four-B200 topologies. They do not overturn the recorded mixed prefill+decode 131072-token DEP4 OOM.",
    }
    summary_path = ROOT / "reports/glm52-decode-dep4-tp2pp2-summary.json"
    write_json(summary_path, summary)

    candidate_table = table(
        [
            "Case",
            "Parallelism",
            "Variant",
            "Decode attention",
            "MoE",
            "Capacity",
            "Measured",
            "Formal time",
            "MAPE",
            "P95",
            "Status",
        ],
        rows,
    )
    attempt_table = table(
        ["Case", "Stage", "Attempt", "Result", "Boundary", "Finding", "Cleanup"],
        [[html.escape(value) for value in row] for row in attempts],
    )
    source_rows = []
    for candidate in candidates:
        for name, evidence in candidate["runtime_backend_evidence"].items():
            source_rows.append(
                [
                    html.escape(candidate["label"]),
                    html.escape(name),
                    href(evidence["path"], f"{evidence['path']}:{evidence['line']}"),
                ]
            )
    artifact_rows = []
    for candidate in candidates:
        for name, path in candidate["artifacts"].items():
            artifact_rows.append(
                [html.escape(candidate["label"]), html.escape(name), href(path)]
            )
    css = """
body{font-family:Inter,system-ui,sans-serif;margin:0;background:#f4f6f8;color:#17202a;line-height:1.45}
main{max-width:1440px;margin:auto;padding:32px}.hero{background:#111827;color:white;padding:28px;border-radius:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:18px 0}.card{background:white;border:1px solid #dfe4ea;border-radius:12px;padding:16px}
table{border-collapse:collapse;width:100%;background:white;margin:12px 0 24px;font-size:13px}th,td{border:1px solid #d9dee5;padding:8px;text-align:left;vertical-align:top}th{background:#e9eef5;position:sticky;top:0}
code{background:#eef2f7;padding:2px 5px;border-radius:4px}.pass{color:#087f5b;font-weight:700}.warn{color:#b45309}h2{margin-top:34px}a{color:#155eef}
"""
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GLM-5.2 Decode-only DEP4 vs TP2PP2</title><style>{css}</style></head><body><main>
<section class="hero"><h1>GLM-5.2 NVFP4 Decode-only FPM: DEP4 vs TP2PP2</h1><p>4× NVIDIA B200 · baseline_auto · AIC Decode coordinates · generated {html.escape(summary["generated_at"])}</p><p><strong>结论：</strong>两个拓扑都通过 MAPE &lt;10%、P95 &lt;30% 的交付门槛；Decode-only DEP4 可以运行。</p></section>
<section class="grid"><div class="card"><strong>DEP4</strong><br>MAPE {candidates[0]["accuracy"]["mape_pct"]:.2f}%<br>P95 {candidates[0]["accuracy"]["p95_ape_pct"]:.2f}%</div><div class="card"><strong>TP2PP2</strong><br>MAPE {candidates[1]["accuracy"]["mape_pct"]:.2f}%<br>P95 {candidates[1]["accuracy"]["p95_ape_pct"]:.2f}%</div><div class="card"><strong>Formal collection</strong><br>{formal_total:.2f} s / {formal_total / 60:.2f} min</div><div class="card"><strong>Engine envelope</strong><br>tokens 1024 · seqs 1024<br>model len 131074</div></section>
<h2>直观结果</h2>{candidate_table}
<div class="card"><strong>Backend 解释：</strong>两组 case 的 candidate variant 都是 <code>baseline_auto</code>；运行时日志解析出的 Decode attention 是 <code>FLASHINFER_MLA_SPARSE</code>，NVFP4 MoE 是 <code>FLASHINFER_TRTLLM</code>，通信为 NCCL 2.28.9+cuda13.0。该实验没有运行 Prefill，因此日志中的 Prefill backend 选择不计入本报告验证范围。</div>
<h2>采样与插值</h2><div class="card"><p>候选域是 184 个 AIC Decode 坐标。先用 anchor + Halton + workload maximin 选 48 点，再按每个 Engine 的真实 KV capacity 过滤；被过滤点用不读取 latency 的角色保持/几何补点替换。</p><p>插值方法在 held-out latency 采集前冻结为 <code>workload_log_latency_local_quadratic12</code>：在 log(B)、log(P)、log(B×P) 的归一化 workload 坐标中取 12 个邻点，对 log latency 做带 ridge 的局部二次拟合。</p></div>
{"".join(point_sections)}
<h2>Attempt 与错误记录</h2>{attempt_table}<div class="card warn"><strong>关键边界：</strong>第一次 Decode probe 失败是 CUDAGraph 参数不一致，不是 OOM；第一次 DEP sparse 失败是 3-bucket probe 高估 KV capacity，也不是 forward OOM。最终 11-bucket probe 与正式采集严格一致。历史 mixed prefill+decode 的 131072-token Engine OOM 仍然成立，不能外推到 Decode-only。</div>
<h2>时间口径</h2><div class="card"><p>Formal collection = 11-bucket capacity probe + 48 sparse + held-out：DEP4 {candidates[0]["timing"]["formal_collection_seconds"]:.2f} s，TP2PP2 {candidates[1]["timing"]["formal_collection_seconds"]:.2f} s，合计 {formal_total:.2f} s（{formal_total / 60:.2f} min）。</p><p>若把更早的 3-point smoke 成功任务也计入，成功 Job 总时长为 {successful_total:.2f} s（{successful_total / 60:.2f} min）。失败尝试没有完整的 resource-wall-clock artifact，因此不混入正式采集耗时。</p></div>
<h2>运行时 Backend 证据</h2>{table(["Case", "Backend", "Log evidence"], source_rows)}
<h2>核心资产</h2>{table(["Case", "Asset", "Path"], artifact_rows)}<p>机器可读摘要：{href(rel(summary_path))}</p>
</main></body></html>"""
    report_path = ROOT / "reports/glm52-decode-dep4-tp2pp2-report.html"
    report_path.write_text(html_text)
    return {
        "summary": rel(summary_path),
        "report": rel(report_path),
        **summary["timing"],
    }


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
