#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign import dense, matrix, queue, sampling  # noqa: E402
from fpm_campaign.util import sha256_path, utc_now, write_json  # noqa: E402


def main() -> None:
    for directory in ("manifests", "runs", "derived", "reports", "inventory"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    sampling_manifest = sampling.generate(ROOT)
    matrix_manifest = matrix.generate_matrix(ROOT)
    write_json(ROOT / "manifests/matrix.json", matrix_manifest)
    queue_manifest = queue.generate(ROOT)
    write_json(ROOT / "manifests/execution_queue.json", queue_manifest)
    validation_manifest = dense.generate(ROOT)
    bootstrap = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": "campaign_assets_generated_no_gpu_resources_created",
        "sampling_freeze_id": sampling_manifest["design_freeze_id"],
        "validation_freeze_id": validation_manifest["freeze_id"],
        "matrix_candidate_count": matrix_manifest["candidate_count"],
        "manifests": {
            name: {
                "path": f"manifests/{name}.json",
                "sha256": sha256_path(ROOT / f"manifests/{name}.json"),
            }
            for name in (
                "sampling_design",
                "matrix",
                "execution_queue",
                "validation_design",
            )
        },
    }
    write_json(ROOT / "manifests/bootstrap.json", bootstrap)
    print(json.dumps(bootstrap, indent=2))


if __name__ == "__main__":
    main()
