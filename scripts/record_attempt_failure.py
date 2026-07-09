#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.util import load_json, utc_now, write_json  # noqa: E402


def _load_optional(path: Path) -> dict:
    try:
        return load_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--controller-log", type=Path, required=True)
    args = parser.parse_args()
    args.run_spec = args.run_spec.resolve()
    args.controller_log = args.controller_log.resolve()
    spec = load_json(args.run_spec)
    run_root = args.run_spec.parent.parent
    control = run_root / "control"
    raw = run_root / "raw"
    preflight = _load_optional(control / "cluster-preflight.json")
    pods = _load_optional(raw / "pods.json").get("items") or []
    phases = sorted({(pod.get("status") or {}).get("phase", "Unknown") for pod in pods})
    started = any((pod.get("status") or {}).get("containerStatuses") for pod in pods)
    log_paths = sorted((raw / "pod-logs").glob("*.log"))
    log_text = "\n".join(path.read_text(errors="replace") for path in log_paths)
    deterministic_patterns = [
        (
            "deterministic_model_asset_missing",
            r"ModelExpress download failed for model ['\"]([^'\"]+)['\"]:[^\n]*(?:404 Not Found|Is this a valid HuggingFace ID\?)",
            False,
        ),
        (
            "deterministic_backend_incompatible",
            r"Selected MLA prefill backend ([A-Z0-9_]+) is not valid for this configuration\. Reason: (\[[^\n]+\])",
            False,
        ),
        (
            "deterministic_backend_incompatible",
            r"Selected backend AttentionBackendEnum\.([A-Z0-9_]+) is not valid for this configuration\. Reason: (\[[^\n]+\])",
            False,
        ),
        (
            "deterministic_backend_incompatible",
            r"Requested MoE backend ['\"]?([A-Z0-9_]+)['\"]? is not supported[^\n]*",
            False,
        ),
        (
            "deterministic_backend_dependency_missing",
            r"(?:ModuleNotFoundError|ImportError): ([^\n]*(?:deep_ep|pplx_kernels|flashinfer|nixl|mori)[^\n]*)",
            False,
        ),
        (
            "deterministic_capacity_failure",
            r"(?:CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError)([^\n]*)",
            True,
        ),
    ]
    deterministic = None
    for candidate_classification, pattern, retry_recommended in deterministic_patterns:
        match = re.search(pattern, log_text)
        if match:
            deterministic = {
                "classification": candidate_classification,
                "root_cause": match.group(0),
                "retry_recommended": retry_recommended,
            }
            break

    if deterministic:
        if deterministic["classification"] == "deterministic_model_asset_missing":
            status = "blocked"
        elif deterministic["classification"] in {
            "deterministic_backend_incompatible",
            "deterministic_backend_dependency_missing",
        }:
            status = "unsupported"
        else:
            status = "failed"
        classification = deterministic["classification"]
    elif preflight and preflight.get("pass") is False:
        status = "blocked"
        classification = "cluster_capacity_preflight_blocked"
    elif args.exit_code == 124:
        status = "failed"
        classification = "controller_timeout"
    elif args.exit_code == 130:
        status = "failed"
        classification = "controller_interrupted_inconclusive"
    elif pods and not started and set(phases) <= {"Pending", "Unknown"}:
        status = "blocked"
        classification = "pod_scheduling_blocked"
    else:
        status = "failed"
        classification = "infrastructure_or_runtime_failure"
    output = {
        "schema_version": 2,
        "recorded_at": utc_now(),
        "status": status,
        "classification": classification,
        "root_cause": None if deterministic is None else deterministic["root_cause"],
        "retry_recommended": (
            deterministic["retry_recommended"]
            if deterministic is not None
            else classification
            in {
                "infrastructure_or_runtime_failure",
                "pod_scheduling_blocked",
                "cluster_capacity_preflight_blocked",
                "controller_interrupted_inconclusive",
            }
        ),
        "run_id": spec["run_id"],
        "candidate_id": spec["candidate_id"],
        "stage": spec["stage"],
        "attempt_id": spec["attempt_id"],
        "controller_exit_code": args.exit_code,
        "gpu_pods_created": len(pods),
        "pod_phase": ",".join(phases) if phases else "none",
        "container_started": started,
        "cluster_preflight_pass": preflight.get("pass"),
        "eligible_node_count": preflight.get("eligible_node_count"),
        "controller_log": str(args.controller_log.relative_to(ROOT)),
        "source_logs": [str(path.relative_to(ROOT)) for path in log_paths],
        "cleanup_contract": "execute_stage trap releases every run-labelled resource after evidence capture",
    }
    name = "failure-classification-v2.json"
    write_json(run_root / name, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
