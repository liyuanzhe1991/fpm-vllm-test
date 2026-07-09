from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.util import load_json  # noqa: E402
from fpm_campaign.workload_subdomain import build, build_sampling_design  # noqa: E402


class WorkloadSubdomainTest(unittest.TestCase):
    def test_prefill_boundary_probe_is_coordinate_only_and_per_batch(self) -> None:
        source = (
            ROOT
            / "config/experiments/fpm_modeling_v2/glm52_nvfp4/prefill_only"
            / "prefill_only_full_122.json"
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            output = Path(temporary) / "subdomain"
            result = build(
                root=ROOT,
                input_path=source,
                output_dir=output,
                max_workload=65536,
                evidence="runs/example/failure-classification-v2.json",
            )
            domain = load_json(ROOT / result["artifacts"]["domain"]["path"])
            probe = load_json(ROOT / result["artifacts"]["boundary_probe"]["path"])
        self.assertFalse(result["latency_labels_used"])
        self.assertGreater(result["counts"]["filtered"], 0)
        self.assertTrue(
            all(
                int(shape["batch_size"]) * int(shape["suffix_length"]) <= 65536
                for shape in domain["shapes"]
            )
        )
        self.assertEqual(
            len(probe["shapes"]),
            len({int(shape["batch_size"]) for shape in domain["shapes"]}),
        )
        for shape in probe["shapes"]:
            batch = int(shape["batch_size"])
            observed = int(shape["suffix_length"])
            expected = max(
                int(item["suffix_length"])
                for item in domain["shapes"]
                if int(item["batch_size"]) == batch
            )
            self.assertEqual(observed, expected)

    def test_subdomain_sampling_repairs_filtered_points_without_latency(self) -> None:
        source = (
            ROOT
            / "config/experiments/fpm_modeling_v2/glm52_nvfp4/prefill_only"
            / "prefill_only_full_122.json"
        )
        selection = next(
            (ROOT / "config/proposals").glob(
                "*_aic_vllm_dsa_anchor_halton_maximin_*.json"
            )
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            output = Path(temporary) / "subdomain"
            domain_result = build(
                root=ROOT,
                input_path=source,
                output_dir=output,
                max_workload=65536,
                evidence="runs/example/failure-classification-v2.json",
            )
            domain_path = ROOT / domain_result["artifacts"]["domain"]["path"]
            design = build_sampling_design(
                root=ROOT,
                full_path=source,
                domain_path=domain_path,
                selection_path=selection,
                output_dir=output / "formal",
                boundary_evidence="derived/example/correctness/aggregate.json",
            )
            domain = load_json(domain_path)
            sparse = load_json(ROOT / design["artifacts"]["sparse"]["path"])
            heldout = load_json(ROOT / design["artifacts"]["heldout"]["path"])

        def keys(value: dict) -> set[tuple[str, int, int, int]]:
            return {
                (
                    str(shape["point_type"]),
                    int(shape["batch_size"]),
                    int(shape["suffix_length"]),
                    int(shape["prefix_length"]),
                )
                for shape in value["shapes"]
            }

        self.assertFalse(design["latency_labels_used"])
        self.assertFalse(design["scheduler_modified"])
        self.assertEqual(design["counts"]["sparse_budget"], 48)
        self.assertEqual(design["counts"]["heldout"], 62)
        self.assertGreater(design["counts"]["selected_points_replaced"], 0)
        self.assertFalse(keys(sparse) & keys(heldout))
        self.assertEqual(keys(sparse) | keys(heldout), keys(domain))
        self.assertEqual(sparse["engine_prewarm_repeats"], 1)
        self.assertTrue(sparse["engine_prewarm_shapes"])


if __name__ == "__main__":
    unittest.main()
