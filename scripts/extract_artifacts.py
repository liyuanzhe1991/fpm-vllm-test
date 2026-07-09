#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.aggregate import aggregate  # noqa: E402
from fpm_campaign.extraction import validated_timing_completion  # noqa: E402
from fpm_campaign.util import sha256_path, write_immutable, write_json  # noqa: E402


BEGIN = re.compile(r"^FPM_ARTIFACT_BEGIN ([A-Za-z0-9_.-]+) ([0-9a-f]{64}) gzip-base64$")


def extract_log(path: Path) -> list[tuple[str, str, bytes]]:
    lines = path.read_text(errors="replace").splitlines()
    output = []
    index = 0
    while index < len(lines):
        match = BEGIN.fullmatch(lines[index])
        if not match:
            index += 1
            continue
        name, expected_sha = match.groups()
        end = f"FPM_ARTIFACT_END {name}"
        payload = []
        index += 1
        while index < len(lines) and lines[index] != end:
            payload.append(lines[index].strip())
            index += 1
        if index >= len(lines):
            raise ValueError(f"unterminated artifact {name} in {path}")
        raw = gzip.decompress(base64.b64decode("".join(payload), validate=True))
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"artifact hash mismatch for {name} in {path}")
        output.append((name, actual_sha, raw))
        index += 1
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--aggregate-output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.run_spec.read_text())
    artifacts_dir = args.output_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: dict[str, dict[str, object]] = {}
    for artifact in sorted(artifacts_dir.glob("*.json")):
        digest = sha256_path(artifact)
        manifest_rows[artifact.name] = {
            "name": artifact.name,
            "sha256": digest,
            "bytes": artifact.stat().st_size,
            "source_log": "pod_exec_results_volume",
        }
    sentinels = []
    for log in sorted(args.logs_dir.glob("*.log")):
        text = log.read_text(errors="replace")
        if "FPM_CAMPAIGN_BENCH_COMPLETE" in text:
            sentinels.append(log.name)
        for name, digest, raw in extract_log(log):
            destination = artifacts_dir / name
            write_immutable(destination, raw)
            manifest_rows.setdefault(
                name,
                {
                    "name": name,
                    "sha256": digest,
                    "bytes": len(raw),
                    "source_log": log.name,
                },
            )
    benchmark_paths = sorted(artifacts_dir.glob("benchmark*.json"))
    expected_dp = int(spec["expected"]["dp_rank_count"])
    if len(benchmark_paths) != expected_dp:
        raise ValueError(
            f"expected {expected_dp} benchmark artifacts, found {len(benchmark_paths)}"
        )
    expected_sentinels = int(spec["topology"]["nodes"]) if expected_dp > 1 else 1
    validated_timings = validated_timing_completion(
        artifacts_dir,
        args.run_spec,
        args.config,
        args.capacity_config,
        benchmark_paths,
    )
    if len(sentinels) == expected_sentinels:
        completion_evidence = "pod_log_sentinel"
    elif validated_timings:
        completion_evidence = "validated_result_volume_timing"
    else:
        raise ValueError(
            f"expected {expected_sentinels} successful Pod sentinels, found {sentinels}; "
            "validated result-volume timing fallback also failed"
        )
    aggregate_result = aggregate(
        benchmark_paths,
        args.config,
        args.run_spec,
        args.capacity_config,
    )
    write_json(args.aggregate_output, aggregate_result)
    verdict = {
        "schema_version": 1,
        "status": "passed",
        "run_id": spec["run_id"],
        "candidate_id": spec["candidate_id"],
        "stage": spec["stage"],
        "benchmark_artifact_count": len(benchmark_paths),
        "success_sentinel_logs": sorted(sentinels),
        "validated_run_timing_files": validated_timings,
        "completion_evidence": completion_evidence,
        "artifacts": sorted(
            manifest_rows.values(),
            key=lambda item: (str(item["name"]), str(item["source_log"])),
        ),
        "aggregate": {
            "path": str(args.aggregate_output),
            "sha256": sha256_path(args.aggregate_output),
            "measured_point_count": aggregate_result["measured_point_count"],
            "cancelled_point_count": len(aggregate_result["cancelled_points"]),
        },
    }
    write_json(args.output_dir / "extraction-verdict.json", verdict)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
