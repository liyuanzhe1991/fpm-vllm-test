from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.report_progress import (  # noqa: E402
    _attempts_without_terminal_result,
    _failures,
    formal_timing,
    parse_candidate_id,
)


class ProgressReportTest(unittest.TestCase):
    def test_parse_candidate_id_preserves_phase_topology_and_backend(self) -> None:
        parsed = parse_candidate_id(
            "glm52_nvfp4_bf16kv__tp2pp2__w4__tp2_pp2_dp1_ep0__"
            "phase_prefill__be_prefill_trtllm_ragged"
        )
        self.assertEqual(parsed["model"], "glm52_nvfp4_bf16kv")
        self.assertEqual(parsed["mode"], "tp2pp2")
        self.assertEqual(parsed["world"], 4)
        self.assertEqual(
            (parsed["tp"], parsed["pp"], parsed["dp"], parsed["ep"]), (2, 2, 1, 0)
        )
        self.assertEqual(parsed["phase"], "prefill")
        self.assertEqual(parsed["backend"], "prefill_trtllm_ragged")

    def test_parse_candidate_id_rejects_legacy_mixed_phase_id(self) -> None:
        with self.assertRaises(ValueError):
            parse_candidate_id("glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto")

    def test_formal_timing_uses_validated_recovered_wall_clock(self) -> None:
        candidate = (
            "glm52_nvfp4__dep8__w8__tp1_pp1_dp8_ep1__phase_decode__be_baseline_auto"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = (
                root
                / "derived"
                / candidate
                / "full"
                / "attempt-2"
                / "resource-wall-clock-recovered.json"
            )
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    {
                        "elapsed_seconds": 354.25,
                        "scope": "lws_creation_to_last_result_writer_success",
                        "validated_run_timings": [{"elapsed_seconds": 352.75}],
                    }
                )
            )
            timing = formal_timing(root, candidate)
        self.assertEqual(timing["formal_wall_seconds"], 354.25)
        self.assertEqual(timing["formal_node_seconds"], 352.75)
        self.assertEqual(timing["formal_jobs"][0]["attempt"], "attempt-2")

    def test_prepared_attempt_is_not_reported_as_running(self) -> None:
        candidate = (
            "glm52_fp8__tep16__w16__tp16_pp1_dp1_ep1__phase_decode__be_baseline_auto"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_spec = (
                root / "runs" / candidate / "probe/attempt-1/control/run-spec.json"
            )
            run_spec.parent.mkdir(parents=True)
            run_spec.write_text("{}")
            rows = _attempts_without_terminal_result(root, set())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "prepared")
        self.assertIn("controller 未启动", rows[0]["status_note"])

    def test_w16_multinode_diagnosis_overrides_generic_failure(self) -> None:
        candidate = (
            "glm52_fp8__dep16__w16__tp1_pp1_dp16_ep1__phase_decode__be_baseline_auto"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failure = (
                root
                / "runs"
                / candidate
                / "probe/attempt-1/failure-classification-v2.json"
            )
            failure.parent.mkdir(parents=True)
            failure.write_text(
                json.dumps(
                    {
                        "candidate_id": candidate,
                        "stage": "probe",
                        "attempt_id": "attempt-1",
                        "status": "failed",
                        "classification": "controller_interrupted_inconclusive",
                        "root_cause": None,
                    }
                )
            )
            diagnosis = (
                root
                / "derived"
                / candidate
                / "probe/attempt-1/multinode-launch-diagnosis.json"
            )
            diagnosis.parent.mkdir(parents=True)
            diagnosis.write_text(
                json.dumps(
                    {
                        "status": "failed_before_worker_creation",
                        "classification": "multinode_worker_revision_label_too_long",
                        "root_cause": "derived label exceeded 63 characters",
                    }
                )
            )
            rows = _failures(root, set())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["world_size"], 16)
        self.assertEqual(
            rows[0]["classification"], "multinode_worker_revision_label_too_long"
        )
        self.assertEqual(rows[0]["_path"], diagnosis)


if __name__ == "__main__":
    unittest.main()
