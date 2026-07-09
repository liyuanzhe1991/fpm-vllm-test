from __future__ import annotations

from pathlib import Path
from typing import Any

from .util import load_json, sha256_path


def validated_timing_completion(
    artifacts_dir: Path,
    run_spec_path: Path,
    config_path: Path,
    capacity_config_path: Path,
    benchmark_paths: list[Path],
) -> list[str]:
    """Return timing files that prove a completed, validated result volume.

    Kubernetes/CRI logs can rotate after the benchmark writes large embedded
    artifacts.  The result volume remains acceptable completion evidence only
    when every expected node wrote a validated timing record whose run/config
    hashes match, and the union of its local result files exactly matches the
    benchmark artifacts that will be aggregated.
    """

    spec = load_json(run_spec_path)
    expected_nodes = int(spec["topology"]["nodes"])
    timing_paths = sorted(artifacts_dir.glob("run-timing-node*.json"))
    if len(timing_paths) != expected_nodes:
        return []

    expected_hashes = {
        "run_spec_sha256": sha256_path(run_spec_path),
        "case_config_sha256": sha256_path(config_path),
        "capacity_config_sha256": sha256_path(capacity_config_path),
    }
    node_ranks: set[int] = set()
    result_files: set[str] = set()
    for path in timing_paths:
        item = load_json(path)
        if item.get("run_id") != spec["run_id"]:
            return []
        if item.get("candidate_id") != spec["candidate_id"]:
            return []
        if item.get("stage") != spec["stage"]:
            return []
        if item.get("validation_status") != "passed":
            return []
        if any(item.get(field) != digest for field, digest in expected_hashes.items()):
            return []
        rank = int(item["node_rank"])
        if rank in node_ranks:
            return []
        node_ranks.add(rank)
        result_files.update(str(name) for name in item.get("local_result_files") or [])

    if node_ranks != set(range(expected_nodes)):
        return []
    if result_files != {path.name for path in benchmark_paths}:
        return []
    return [path.name for path in timing_paths]
