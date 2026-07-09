#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.util import utc_now, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--aic-repo",
        type=Path,
        default=Path(os.environ.get("AIC_REPO", ROOT / "external/aiconfigurator")),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "derived/verification/aic-reader-environment.json",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.aic_repo / "src"))
    output = {
        "schema_version": 1,
        "checked_at": utc_now(),
        "aic_repo": str(args.aic_repo),
        "python": sys.version,
        "status": "unavailable",
        "consumer_import": "not_attempted",
    }
    try:
        import aiconfigurator_core
        from aiconfigurator.sdk.rust_engine_step import RustForwardPassPerfModel
    except Exception as exc:  # dependency evidence must preserve the exact type/message
        output.update(
            {
                "consumer_import": "failed",
                "exception_type": type(exc).__name__,
                "exception": str(exc),
            }
        )
    else:
        output.update(
            {
                "status": "available",
                "consumer_import": "passed",
                "core_module": getattr(aiconfigurator_core, "__file__", None),
                "consumer": f"{RustForwardPassPerfModel.__module__}.{RustForwardPassPerfModel.__name__}",
            }
        )
    write_json(args.output, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
