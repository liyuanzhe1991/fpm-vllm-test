from __future__ import annotations

import argparse
import json
import stat
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, sha256_path, utc_now, write_json


EXCLUDED_NAMES = {"assets.jsonl", "SHA256SUMS", "inventory-summary.json", ".DS_Store"}


def category(path: Path) -> str:
    parts = path.parts
    if "raw" in parts or parts[:2] in {
        ("inventory", "model_cache"),
        ("inventory", "runtime_source"),
        ("inventory", "cluster"),
    }:
        return "raw_evidence"
    if parts and parts[0] == "config":
        return "frozen_config"
    if parts and parts[0] in {"src", "scheduler", "scripts", "tests", "k8s"}:
        return "implementation"
    if parts and parts[0] == "manifests":
        return "manifest"
    if parts and parts[0] == "derived":
        return "derived_result"
    if parts and parts[0] == "reports":
        return "report"
    if parts and parts[0] == "runs":
        return "run_control_or_verdict"
    if parts and parts[0] == "inventory":
        return "inventory_evidence"
    return "project_documentation"


def scan(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    raw_write_violations = []
    for path in sorted(root.rglob("*")):
        if (
            not path.is_file()
            or path.name in EXCLUDED_NAMES
            or "__pycache__" in path.parts
            or path.suffix == ".pyc"
        ):
            continue
        relative = path.relative_to(root)
        mode = stat.S_IMODE(path.stat().st_mode)
        item_category = category(relative)
        row = {
            "path": str(relative),
            "category": item_category,
            "bytes": path.stat().st_size,
            "sha256": sha256_path(path),
            "mode": oct(mode),
            "read_only": not bool(mode & 0o222),
        }
        rows.append(row)
        if item_category == "raw_evidence" and not row["read_only"]:
            raw_write_violations.append(str(relative))
    models = []
    for path in sorted((root / "config/models").glob("*.json")):
        model = json.loads(path.read_text())
        models.append(
            {
                "model_id": model["model_id"],
                "model_path": model["model_path"],
                "checkpoint_bytes": model["checkpoint_bytes"],
                "config_sha256": model.get("checkpoint_config_sha256"),
                "index_sha256": model.get("checkpoint_index_sha256"),
                "copied_into_campaign": False,
            }
        )
    summary = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "asset_count": len(rows),
        "total_bytes_excluding_model_weights": sum(row["bytes"] for row in rows),
        "counts_by_category": {
            name: sum(row["category"] == name for row in rows)
            for name in sorted({row["category"] for row in rows})
        },
        "raw_evidence_read_only_pass": not raw_write_violations,
        "raw_evidence_write_violations": raw_write_violations,
        "model_references": models,
    }
    return rows, summary


def generate(root: Path = CAMPAIGN_ROOT) -> dict[str, Any]:
    rows, summary = scan(root)
    inventory_dir = root / "inventory"
    inventory_dir.mkdir(parents=True, exist_ok=True)
    (inventory_dir / "assets.jsonl").write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        )
    )
    (inventory_dir / "SHA256SUMS").write_text(
        "".join(f"{row['sha256']}  {row['path']}\n" for row in rows)
    )
    write_json(inventory_dir / "inventory-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    args = parser.parse_args()
    result = generate(args.root)
    print(json.dumps(result, indent=2))
    if not result["raw_evidence_read_only_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
