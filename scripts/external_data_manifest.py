#!/usr/bin/env python3
"""Build or verify a content manifest for Git-external raw run evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_files(source: Path) -> list[Path]:
    return sorted(path for path in source.rglob("*") if path.is_file())


def build(source: Path) -> dict[str, Any]:
    source = source.resolve()
    if not source.is_dir():
        raise ValueError(f"source directory does not exist: {source}")
    rows = [
        {
            "path": path.relative_to(source).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in source_files(source)
    ]
    return {
        "schema_version": 1,
        "asset": "raw-runs",
        "root_name": source.name,
        "file_count": len(rows),
        "total_bytes": sum(row["size_bytes"] for row in rows),
        "files": rows,
    }


def verify(source: Path, manifest: dict[str, Any], strict: bool) -> dict[str, Any]:
    source = source.resolve()
    expected = {row["path"]: row for row in manifest["files"]}
    observed_paths = {
        path.relative_to(source).as_posix(): path for path in source_files(source)
    }
    missing = sorted(set(expected) - set(observed_paths))
    unexpected = sorted(set(observed_paths) - set(expected)) if strict else []
    mismatched = []
    for relative in sorted(set(expected) & set(observed_paths)):
        path = observed_paths[relative]
        row = expected[relative]
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != row["size_bytes"] or digest != row["sha256"]:
            mismatched.append(
                {
                    "path": relative,
                    "expected_size_bytes": row["size_bytes"],
                    "observed_size_bytes": size,
                    "expected_sha256": row["sha256"],
                    "observed_sha256": digest,
                }
            )
    passed = not missing and not unexpected and not mismatched
    return {
        "schema_version": 1,
        "status": "pass" if passed else "fail",
        "strict": strict,
        "expected_file_count": len(expected),
        "observed_file_count": len(observed_paths),
        "missing": missing,
        "unexpected": unexpected,
        "mismatched": mismatched,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--source", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--source", type=Path, required=True)
    verify_parser.add_argument("--manifest", type=Path, required=True)
    verify_parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    if args.command == "build":
        result = build(args.source)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        display = {
            "schema_version": result["schema_version"],
            "asset": result["asset"],
            "output": str(args.output),
            "file_count": result["file_count"],
            "total_bytes": result["total_bytes"],
        }
    else:
        result = verify(
            args.source,
            json.loads(args.manifest.read_text()),
            args.strict,
        )
        display = result
    print(json.dumps(display, indent=2, sort_keys=True))
    if result.get("status") == "fail":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
