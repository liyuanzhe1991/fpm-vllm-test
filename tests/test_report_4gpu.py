from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.report_4gpu import (  # noqa: E402
    _decode_sampled_points_html,
    choose_canonical_accuracy,
    group_points,
)


class FourGpuReportTest(unittest.TestCase):
    def test_group_points_uses_suffix_for_prefill_and_prefix_for_decode(self) -> None:
        shapes = [
            {
                "point_type": "prefill",
                "batch_size": 2,
                "suffix_length": 16,
                "prefix_length": 0,
            },
            {
                "point_type": "prefill",
                "batch_size": 1,
                "suffix_length": 8,
                "prefix_length": 0,
            },
            {
                "point_type": "decode",
                "batch_size": 2,
                "suffix_length": 1,
                "prefix_length": 64,
            },
        ]
        self.assertEqual(group_points(shapes, "prefill"), [(1, [8]), (2, [16])])
        self.assertEqual(group_points(shapes, "decode"), [(2, [64])])

    def test_canonical_accuracy_prefers_partitioned_then_cv_merged(self) -> None:
        paths = [
            Path("accuracy/audit-capacity-repaired-budget96/accuracy.json"),
            Path("accuracy/audit-capacity-repaired-budget96-cv-merged/accuracy.json"),
        ]
        self.assertEqual(choose_canonical_accuracy(paths), paths[1])
        partitioned = Path(
            "accuracy/audit-capacity-repaired-budget96-partitioned/accuracy.json"
        )
        self.assertEqual(choose_canonical_accuracy(paths + [partitioned]), partitioned)

    def test_decode_only_point_groups_are_sorted_by_numeric_batch(self) -> None:
        rendered = _decode_sampled_points_html({"16": [32, 2], "2": [16]})
        self.assertLess(rendered.index("B=2"), rendered.index("B=16"))
        self.assertIn("P=16", rendered)
        self.assertIn("P=2, 32", rendered)


if __name__ == "__main__":
    unittest.main()
