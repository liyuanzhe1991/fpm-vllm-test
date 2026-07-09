from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.extraction import validated_timing_completion  # noqa: E402
from fpm_campaign.util import sha256_path  # noqa: E402


class ExtractionCompletionTest(unittest.TestCase):
    def test_validated_timing_can_prove_rotated_log_completion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            spec = root / "run-spec.json"
            cases = root / "cases.json"
            capacity = root / "capacity.json"
            benchmark = artifacts / "benchmark.json"
            spec.write_text(
                json.dumps(
                    {
                        "run_id": "run",
                        "candidate_id": "candidate",
                        "stage": "full",
                        "topology": {"nodes": 1},
                    }
                )
            )
            cases.write_text("{}")
            capacity.write_text("{}")
            benchmark.write_text("{}")
            timing = {
                "run_id": "run",
                "candidate_id": "candidate",
                "stage": "full",
                "node_rank": 0,
                "validation_status": "passed",
                "run_spec_sha256": sha256_path(spec),
                "case_config_sha256": sha256_path(cases),
                "capacity_config_sha256": sha256_path(capacity),
                "local_result_files": ["benchmark.json"],
            }
            (artifacts / "run-timing-node0.json").write_text(json.dumps(timing))
            self.assertEqual(
                validated_timing_completion(
                    artifacts, spec, cases, capacity, [benchmark]
                ),
                ["run-timing-node0.json"],
            )

    def test_hash_or_result_file_mismatch_rejects_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            spec = root / "run-spec.json"
            cases = root / "cases.json"
            capacity = root / "capacity.json"
            benchmark = artifacts / "benchmark.json"
            spec.write_text(
                json.dumps(
                    {
                        "run_id": "run",
                        "candidate_id": "candidate",
                        "stage": "full",
                        "topology": {"nodes": 1},
                    }
                )
            )
            cases.write_text("{}")
            capacity.write_text("{}")
            benchmark.write_text("{}")
            timing = {
                "run_id": "run",
                "candidate_id": "candidate",
                "stage": "full",
                "node_rank": 0,
                "validation_status": "passed",
                "run_spec_sha256": "wrong",
                "case_config_sha256": sha256_path(cases),
                "capacity_config_sha256": sha256_path(capacity),
                "local_result_files": ["benchmark.json"],
            }
            (artifacts / "run-timing-node0.json").write_text(json.dumps(timing))
            self.assertEqual(
                validated_timing_completion(
                    artifacts, spec, cases, capacity, [benchmark]
                ),
                [],
            )


if __name__ == "__main__":
    unittest.main()
