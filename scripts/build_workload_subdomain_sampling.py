#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.workload_subdomain import build_sampling_design  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--domain", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--boundary-evidence", required=True)
    args = parser.parse_args()
    result = build_sampling_design(
        root=args.root.resolve(),
        full_path=args.full.resolve(),
        domain_path=args.domain.resolve(),
        selection_path=args.selection.resolve(),
        output_dir=args.output_dir.resolve(),
        boundary_evidence=args.boundary_evidence,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
