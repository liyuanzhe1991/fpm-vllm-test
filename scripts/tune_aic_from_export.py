#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Round-trip a campaign export through AIC's real tune_with_fpms reader"
    )
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument(
        "--aic-repo",
        type=Path,
        default=Path(
            os.environ.get(
                "AIC_REPO",
                Path(__file__).resolve().parents[1] / "external/aiconfigurator",
            )
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.aic_repo / "src"
    if not source.is_dir():
        raise ValueError(f"AIC source directory is missing: {source}")
    sys.path.insert(0, str(source))

    from aiconfigurator.sdk.rust_engine_step import RustForwardPassPerfModel

    config = json.loads((args.export_dir / "aic_engine_config.json").read_text())
    options = json.loads(
        (args.export_dir / "aic_forward_pass_options.json").read_text()
    )
    iterations = json.loads(
        (args.export_dir / "aic_fpm_tuning_iterations.json").read_text()
    )
    if not iterations or not all(
        isinstance(item, list) and item for item in iterations
    ):
        raise ValueError("export does not contain nonempty nested AIC iterations")

    model = RustForwardPassPerfModel.best_available(config, options)
    before = model.diagnostics()
    model.tune_with_fpms(iterations)
    after = model.diagnostics()
    output = {
        "schema_version": 1,
        "status": "passed",
        "consumer": "aiconfigurator.sdk.rust_engine_step.RustForwardPassPerfModel.tune_with_fpms",
        "iteration_count": len(iterations),
        "rank_count": len(iterations[0]),
        "diagnostics_before": before,
        "diagnostics_after": after,
    }
    payload = json.dumps(output, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
