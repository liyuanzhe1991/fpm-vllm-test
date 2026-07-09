from __future__ import annotations

import unittest

from fpm_campaign.prewarm import (
    select_prefill_boundary_prewarm,
    with_prefill_boundary_prewarm,
    with_prefill_staged_prewarm,
)

from test_validation_aggregate import config


class PrefillPrewarmTests(unittest.TestCase):
    def test_selects_max_workload_then_max_batch_without_latency(self) -> None:
        shapes = [
            {
                "point_type": "prefill",
                "batch_size": 4,
                "suffix_length": 32,
                "prefix_length": 0,
            },
            {
                "point_type": "prefill",
                "batch_size": 8,
                "suffix_length": 16,
                "prefix_length": 0,
            },
            {
                "point_type": "prefill",
                "batch_size": 2,
                "suffix_length": 32,
                "prefix_length": 0,
            },
        ]
        self.assertEqual(select_prefill_boundary_prewarm(shapes), shapes[1])

    def test_applies_unmeasured_single_repeat_prewarm(self) -> None:
        value = config()
        value["shapes"] = [value["shapes"][0]]
        value["counts"] = {"prefill": 1, "decode": 0, "total": 1}
        value["engine_envelope"] = {
            "phase_scope": "prefill_only",
            "max_num_batched_tokens": 16,
            "max_num_seqs": 8,
            "derived_from_case_shapes": False,
            "derived_from_complete_phase_domain": True,
            "complete_phase_domain_shape_count": 2,
        }
        eligible = [
            value["shapes"][0],
            {
                "point_type": "prefill",
                "batch_size": 8,
                "suffix_length": 2,
                "prefix_length": 0,
            },
        ]
        result = with_prefill_boundary_prewarm(value, eligible_shapes=eligible)
        self.assertEqual(result["engine_prewarm_shapes"], [eligible[1]])
        self.assertEqual(result["engine_prewarm_repeats"], 1)
        self.assertFalse(result["source"]["engine_prewarm"]["latency_labels_used"])

    def test_staged_prewarm_preserves_successful_probe_order(self) -> None:
        value = config()
        value["shapes"] = [value["shapes"][0]]
        value["counts"] = {"prefill": 1, "decode": 0, "total": 1}
        value["engine_envelope"] = {
            "phase_scope": "prefill_only",
            "max_num_batched_tokens": 16,
            "max_num_seqs": 8,
            "derived_from_case_shapes": False,
            "derived_from_complete_phase_domain": True,
            "complete_phase_domain_shape_count": 3,
        }
        staged = [
            value["shapes"][0],
            {
                "point_type": "prefill",
                "batch_size": 4,
                "suffix_length": 2,
                "prefix_length": 0,
            },
            {
                "point_type": "prefill",
                "batch_size": 8,
                "suffix_length": 2,
                "prefix_length": 0,
            },
        ]
        result = with_prefill_staged_prewarm(
            value,
            prewarm_shapes=staged,
            eligible_shapes=staged,
            evidence={"probe_status": "passed"},
        )
        self.assertEqual(result["engine_prewarm_shapes"], staged)
        self.assertEqual(
            result["source"]["engine_prewarm"]["method"],
            "replay_successful_capacity_probe_small_to_large",
        )
        self.assertEqual(result["source"]["engine_prewarm"]["probe_status"], "passed")


if __name__ == "__main__":
    unittest.main()
