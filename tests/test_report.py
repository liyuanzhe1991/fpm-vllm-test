from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.report import (  # noqa: E402
    engine_prewarm_summary_rows,
    predictor_name,
    sampler_union_summary_rows,
    validation_summary_rows,
)


class ReportCompatibilityTest(unittest.TestCase):
    def test_predictor_name_accepts_string_and_object_schemas(self) -> None:
        self.assertEqual(
            predictor_name({"predictor": "local_quadratic12"}), "local_quadratic12"
        )
        self.assertEqual(
            predictor_name({"predictor": {"name": "workload_idw4"}}),
            "workload_idw4",
        )
        self.assertEqual(
            predictor_name(
                {
                    "primary_predictor": "frozen_primary",
                    "predictor": "fallback",
                }
            ),
            "frozen_primary",
        )
        self.assertEqual(predictor_name({}), "unknown")

    def test_validation_rows_accept_current_primary_heldout_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dense.json"
            source.write_text(json.dumps({"counts": {"total": 10}}))
            rows = validation_summary_rows(
                root,
                {
                    "dense_source": {"path": "dense.json"},
                    "models": {
                        "model": {
                            "full_static_legal": {"counts": {"total": 8}},
                            "heldout_primary": {"counts": {"total": 5}},
                        }
                    },
                },
            )
        self.assertEqual(rows, [["model", {"total": 8}, 2, {"total": 5}]])

    def test_sampler_union_rows_follow_manifest_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "sparse.json"
            config.write_text(
                json.dumps(
                    {
                        "counts": {"prefill": 2, "decode": 2, "total": 4},
                        "required_cudagraph_capture_sizes": [1, 2],
                    }
                )
            )
            rows = sampler_union_summary_rows(
                root,
                {
                    "models": {
                        "model": {
                            "comparison_union": {
                                "path": "sparse.json",
                                "point_count": 4,
                            }
                        }
                    }
                },
            )
        self.assertEqual(
            rows,
            [["model", 4, {"prefill": 2, "decode": 2, "total": 4}, 2]],
        )

    def test_engine_prewarm_rows_include_timing_and_quality(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs/candidate/stage/attempt-1"
            artifact = run / "raw/artifacts"
            artifact.mkdir(parents=True)
            (artifact / "benchmark.json").write_text(
                json.dumps(
                    {
                        "engine_prewarm": {
                            "points": [
                                {
                                    "point_type": "prefill",
                                    "batch_size": 8,
                                    "suffix_length": 16,
                                    "prefix_length": 0,
                                }
                            ],
                            "completed_observations": 1,
                        },
                        "results": [{}, {}],
                        "case_sweep_timing": {"elapsed_seconds": 3.0},
                    }
                )
            )
            (run / "raw/resource-wall-clock.json").write_text(
                json.dumps({"elapsed_seconds": 5.0})
            )
            aggregate = root / "derived/candidate/stage/attempt-1"
            aggregate.mkdir(parents=True)
            (aggregate / "aggregate.json").write_text(
                json.dumps(
                    {
                        "measurement_quality": {
                            "by_phase": {
                                "prefill": {"high_cv_points": 0},
                                "decode": {"high_cv_points": 2},
                            }
                        }
                    }
                )
            )
            rows = engine_prewarm_summary_rows(root)
        self.assertEqual(
            rows[0][0:9],
            [
                "candidate",
                "attempt-1",
                "prefill B=8 S=16 P=0",
                1,
                2,
                "3.000",
                "5.000",
                0,
                2,
            ],
        )


if __name__ == "__main__":
    unittest.main()
