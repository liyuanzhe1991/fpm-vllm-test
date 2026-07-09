#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.util import write_immutable  # noqa: E402


def parse(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def termination(status: dict) -> dict | None:
    current = (status.get("state") or {}).get("terminated")
    if current is not None:
        return current
    if int(status.get("restartCount", 0)):
        return (status.get("lastState") or {}).get("terminated")
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lws", type=Path, required=True)
    parser.add_argument("--pods", type=Path, required=True)
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lws = json.loads(args.lws.read_text())
    pods = json.loads(args.pods.read_text()).get("items") or []
    spec = json.loads(args.run_spec.read_text())
    run_id = spec["run_id"]
    if lws.get("metadata", {}).get("name") != run_id:
        raise ValueError("LWS timing evidence belongs to another run")
    created = lws.get("metadata", {}).get("creationTimestamp")
    if not created:
        raise ValueError("LWS creation time missing")
    dp = int(spec["topology"]["data_parallel_size"])
    pod_rows = []
    for pod in pods:
        metadata = pod.get("metadata") or {}
        index = int(
            (metadata.get("labels") or {}).get(
                "leaderworkerset.sigs.k8s.io/worker-index", -1
            )
        )
        if dp == 1 and index != 0:
            continue
        statuses = (pod.get("status") or {}).get("containerStatuses") or []
        pod_rows.append(
            {
                "pod": metadata.get("name"),
                "worker_index": index,
                "node": (pod.get("spec") or {}).get("nodeName"),
                "image": ((pod.get("spec") or {}).get("containers") or [{}])[0].get(
                    "image"
                ),
                "phase_at_capture": (pod.get("status") or {}).get("phase"),
                "restart_count_at_capture": (
                    int(statuses[0].get("restartCount", 0))
                    if len(statuses) == 1
                    else None
                ),
            }
        )
    expected = int(spec["topology"]["nodes"]) if dp > 1 else 1
    if len(pod_rows) != expected:
        raise ValueError(
            f"expected {expected} result-writer Pods, found {len(pod_rows)}"
        )
    timing_paths = (
        sorted((args.artifacts_dir or Path()).glob("run-timing-node*.json"))
        if args.artifacts_dir
        else []
    )
    timing_rows = []
    for path in timing_paths:
        item = json.loads(path.read_text())
        if item.get("run_id") != run_id or item.get("validation_status") != "passed":
            raise ValueError(f"invalid validated run timing: {path}")
        timing_rows.append(
            {
                "node_rank": int(item["node_rank"]),
                "finished_at_utc": item["finished_at_utc"],
                "elapsed_seconds": float(item["elapsed_seconds"]),
                "source_file": path.name,
            }
        )
    if (
        len(timing_rows) == expected
        and len({item["node_rank"] for item in timing_rows}) == expected
    ):
        finished = max(parse(item["finished_at_utc"]) for item in timing_rows)
        source = "captured_lws_and_validated_run_timing"
    else:
        terminal_rows = []
        for pod in pods:
            metadata = pod.get("metadata") or {}
            index = int(
                (metadata.get("labels") or {}).get(
                    "leaderworkerset.sigs.k8s.io/worker-index", -1
                )
            )
            if dp == 1 and index != 0:
                continue
            statuses = (pod.get("status") or {}).get("containerStatuses") or []
            ended = termination(statuses[0]) if len(statuses) == 1 else None
            if ended is None or int(ended.get("exitCode", -1)) != 0:
                raise ValueError(
                    f"validated timing and successful terminal status missing for {metadata.get('name')}"
                )
            terminal_rows.append(ended["finishedAt"])
        finished = max(parse(value) for value in terminal_rows)
        source = "captured_lws_and_terminal_pod_status_fallback"
    elapsed = (finished - parse(created)).total_seconds()
    if elapsed <= 0:
        raise ValueError("resource wall-clock duration is non-positive")
    output = {
        "schema_version": 1,
        "run_id": run_id,
        "candidate_id": spec["candidate_id"],
        "stage": spec["stage"],
        "attempt_id": spec["attempt_id"],
        "scope": "lws_creation_to_last_result_writer_success",
        "started_at_utc": created,
        "finished_at_utc": finished.isoformat(),
        "elapsed_seconds": elapsed,
        "source": source,
        "result_writer_pods": pod_rows,
        "validated_run_timings": timing_rows,
    }
    write_immutable(args.output, (json.dumps(output, indent=2) + "\n").encode())
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
