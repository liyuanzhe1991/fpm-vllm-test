from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.cases import point_key  # noqa: E402
from fpm_campaign.capacity_repair import repair_phase  # noqa: E402
from fpm_campaign.run_spec import build as build_run_spec  # noqa: E402
from fpm_campaign.queue import generate as generate_queue  # noqa: E402
from fpm_campaign.util import load_json  # noqa: E402


class DesignContractTest(unittest.TestCase):
    def test_sampling_is_aic_subset_and_below_half_budget(self) -> None:
        manifest = load_json(ROOT / "manifests/sampling_design.json")
        source = load_json(ROOT / manifest["source"]["path"])
        source_keys = {point_key(shape) for shape in source["shapes"]}
        for model_id, design in manifest["models"].items():
            self.assertEqual(design["legal_point_count"], 306)
            self.assertEqual(design["maximum_budget"], 153)
            self.assertEqual(design["selected_budget"], 96)
            artifact = manifest["artifacts"][
                f"{model_id}:anchors_halton_workload_maximin_96.json"
            ]
            config = load_json(ROOT / artifact["path"])
            keys = [point_key(shape) for shape in config["shapes"]]
            self.assertEqual(len(keys), 96)
            self.assertEqual(len(set(keys)), 96)
            self.assertTrue(set(keys) <= source_keys)

    def test_budget_is_geometry_selected_not_fixed_32_plus_36(self) -> None:
        policy = load_json(ROOT / "config/sampling_policy.json")
        designs = load_json(ROOT / "manifests/sampling_design.json")["models"]
        self.assertFalse(policy["fixed_32_plus_36"])
        targets = policy["geometric_coverage_targets"]
        for design in designs.values():
            self.assertEqual(design["phases"]["prefill"]["selected_count"], 48)
            self.assertEqual(design["phases"]["decode"]["selected_count"], 48)
            for phase in ("prefill", "decode"):
                metrics = design["phases"][phase]["primary_coverage"]
                self.assertLessEqual(
                    metrics["maximum_nearest_selected_distance"],
                    targets["maximum_nearest_selected_distance_lte"],
                )
                self.assertLessEqual(
                    metrics["p95_nearest_selected_distance"],
                    targets["p95_nearest_selected_distance_lte"],
                )

    def test_prefill_b1_landmarks_are_forced(self) -> None:
        expected = {
            1,
            16,
            32,
            64,
            128,
            256,
            512,
            1024,
            2048,
            4096,
            8192,
            16384,
            32768,
        }
        manifest = load_json(ROOT / "manifests/sampling_design.json")
        config = load_json(
            ROOT
            / manifest["artifacts"][
                "glm52_nvfp4:anchors_halton_workload_maximin_96.json"
            ]["path"]
        )
        observed = {
            shape["suffix_length"]
            for shape in config["shapes"]
            if shape["point_type"] == "prefill" and shape["batch_size"] == 1
        }
        self.assertTrue(expected <= observed)

    def test_sampling_uses_coordinates_but_no_latency_labels(self) -> None:
        manifest = load_json(ROOT / "manifests/sampling_design.json")
        self.assertEqual(
            manifest["validation_data_access"],
            {
                "coordinate_grid": "target-model AIC emitted coordinates used",
                "latency_labels": "none",
                "prior_model_latency": "none",
            },
        )

    def test_dense_validation_is_full_and_disjoint_from_primary_heldout(self) -> None:
        manifest = load_json(ROOT / "manifests/validation_design.json")
        observed_primary = []
        for model in manifest["models"].values():
            self.assertEqual(
                model["full_static_legal"]["counts"],
                {"prefill": 122, "decode": 184, "total": 306},
            )
            primary = load_json(ROOT / model["primary_sparse"]["path"])
            heldout = load_json(ROOT / model["heldout_primary"]["path"])
            primary_keys = {point_key(shape) for shape in primary["shapes"]}
            heldout_keys = {point_key(shape) for shape in heldout["shapes"]}
            self.assertFalse(primary_keys & heldout_keys)
            self.assertEqual(len(primary_keys | heldout_keys), 306)
            self.assertTrue(model["heldout_primary"]["pass_fail_allowed"])
            observed_primary.append(primary_keys)
        self.assertEqual(observed_primary[0], observed_primary[1])

    def test_matrix_covers_precisions_scales_and_static_blocks(self) -> None:
        matrix = load_json(ROOT / "manifests/matrix.json")
        self.assertEqual(
            {item["world_size"] for item in matrix["candidates"]}, {4, 8, 16}
        )
        self.assertEqual(
            {item["model_id"] for item in matrix["candidates"]},
            {"glm52_nvfp4", "glm52_fp8"},
        )
        self.assertEqual(matrix["candidate_count"], 355)
        blocked = [
            item
            for item in matrix["candidates"]
            if item["static_assessment"]["status"] == "blocked"
        ]
        self.assertEqual(len(blocked), 70)
        fp8_w4 = [
            item
            for item in matrix["candidates"]
            if item["model_id"] == "glm52_fp8" and item["world_size"] == 4
        ]
        self.assertEqual(len(fp8_w4), 50)
        self.assertTrue(
            all(item["static_assessment"]["status"] == "blocked" for item in fp8_w4)
        )

    def test_runtime_capacity_gate_cancels_only_exact_dep4_scope(self) -> None:
        queue = generate_queue(ROOT)
        self.assertEqual(queue["counts"]["cancelled_runtime_capacity"], 17)
        cancelled = {
            item["candidate_id"]
            for item in queue["entries"]
            if item["status"] == "cancelled_runtime_capacity"
        }
        self.assertTrue(
            all(
                candidate.startswith("glm52_nvfp4__dep__w4__")
                for candidate in cancelled
            )
        )
        self.assertFalse(
            any(candidate.startswith("glm52_fp8__") for candidate in cancelled)
        )

    def test_run_spec_tracks_backend_variant_and_derived_runtime_length(self) -> None:
        candidate = "glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_baseline_auto"
        spec = build_run_spec(
            ROOT,
            candidate,
            "probe",
            ROOT / "config/cases/glm52_nvfp4/probe_10.json",
            "fpm-test-glm52-dep4-be",
            "attempt-1",
        )
        self.assertEqual(spec["backend_variant"]["id"], "baseline_auto")
        self.assertEqual(spec["runtime"]["max_model_len"], 131074)
        self.assertNotIn("runtime_override", spec)
        self.assertIn("backend_variants_sha256", spec["implementation"])
        self.assertEqual(spec["runtime"]["max_num_batched_tokens"], 131072)

    def test_decode_only_run_spec_uses_phase_specific_engine_envelope(self) -> None:
        case_path = (
            ROOT
            / "config/phase_experiments/glm52_nvfp4/decode_only/decode_only_probe_3.json"
        )
        spec = build_run_spec(
            ROOT,
            "glm52_nvfp4__dep__w4__tp1_pp1_dp4_ep1__be_baseline_auto",
            "decode_probe",
            case_path,
            "unit-decode-only-dep4",
            "attempt-1",
        )
        self.assertEqual(spec["runtime"]["phase_scope"], "decode_only")
        self.assertEqual(spec["runtime"]["max_num_batched_tokens"], 1024)
        self.assertEqual(spec["runtime"]["max_num_seqs"], 1024)
        self.assertEqual(spec["runtime"]["max_model_len"], 131074)
        self.assertEqual(spec["runtime"]["cudagraph_capture_sizes"], [1, 16, 1024])
        self.assertEqual(spec["runtime"]["max_cudagraph_capture_size"], 1024)

    def test_decode_capacity_probe_matches_collection_graph_buckets(self) -> None:
        case_path = (
            ROOT / "config/phase_experiments/glm52_nvfp4/decode_only/"
            "decode_only_capacity_probe_11.json"
        )
        config = load_json(case_path)
        self.assertEqual(config["counts"], {"prefill": 0, "decode": 11, "total": 11})
        self.assertEqual(
            config["required_cudagraph_capture_sizes"],
            [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
        )
        self.assertTrue(all(shape["prefix_length"] == 2 for shape in config["shapes"]))

    def test_explicit_backend_cli_is_frozen_in_run_spec(self) -> None:
        candidate = "glm52_nvfp4__tp__w8__tp8_pp1_dp1_ep0__be_prefill_flashinfer"
        spec = build_run_spec(
            ROOT,
            candidate,
            "probe",
            ROOT / "config/cases/glm52_nvfp4/probe_10.json",
            "fpm-test-glm52-tp8-fi",
            "attempt-1",
        )
        self.assertEqual(
            spec["backend_variant"]["runtime_args"],
            ["--attention-config", '{"mla_prefill_backend":"FLASHINFER"}'],
        )

    def test_pp4_capacity_override_is_topology_scoped(self) -> None:
        candidate = "glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0__be_baseline_auto"
        spec = build_run_spec(
            ROOT,
            candidate,
            "probe",
            ROOT / "config/cases/glm52_nvfp4/probe_10.json",
            "fpm-test-glm52-pp4-capacity",
            "attempt-2",
        )
        self.assertEqual(spec["runtime"]["gpu_memory_utilization"], 0.88)
        self.assertEqual(
            spec["runtime_override"]["matched_key"],
            "glm52_nvfp4__pp__w4__tp2_pp2_dp1_ep0",
        )

    def test_true_pp4_prefill_reserves_observed_workspace_headroom(self) -> None:
        candidate = (
            "glm52_nvfp4__pp4__w4__tp1_pp4_dp1_ep0__phase_prefill__be_baseline_auto"
        )
        case_path = (
            ROOT
            / "config/experiments/fpm_modeling_v2/runtime_capacity/glm52_nvfp4"
            / "pp4/w4/prefill/baseline_auto/prefill_capacity_discovery_probe.json"
        )
        spec = build_run_spec(
            ROOT,
            candidate,
            "probe",
            case_path,
            "fpm-test-glm52-true-pp4-capacity",
            "attempt-2",
            matrix_path=ROOT / "manifests/fpm_modeling_v2_matrix.json",
        )
        self.assertEqual(spec["runtime"]["gpu_memory_utilization"], 0.88)
        self.assertEqual(
            spec["runtime_override"]["matched_key"],
            "glm52_nvfp4__pp4__w4__tp1_pp4_dp1_ep0__phase_prefill",
        )

    def test_fp8_tp8_prefill_reserves_observed_moe_workspace_headroom(self) -> None:
        candidate = (
            "glm52_fp8__tp8__w8__tp8_pp1_dp1_ep0__phase_prefill__be_baseline_auto"
        )
        case_path = (
            ROOT
            / "config/experiments/fpm_modeling_v2/runtime_capacity/glm52_fp8"
            / "tp8/w8/prefill/baseline_auto/prefill_capacity_discovery_probe.json"
        )
        spec = build_run_spec(
            ROOT,
            candidate,
            "probe",
            case_path,
            "fpm-test-glm52-fp8-tp8-prefill-capacity",
            "attempt-3",
            matrix_path=ROOT / "manifests/fpm_modeling_v2_matrix.json",
        )
        self.assertEqual(spec["runtime"]["gpu_memory_utilization"], 0.90)
        self.assertEqual(
            spec["runtime_override"]["matched_key"],
            "glm52_fp8__tp8__w8__tp8_pp1_dp1_ep0__phase_prefill",
        )

    def test_glm52_has_an_exact_aic_attention_mapping(self) -> None:
        proposal = load_json(
            ROOT / "config/proposals/glm52_aic_vllm_dsa_anchor_halton_maximin_96.json"
        )
        self.assertEqual(
            proposal["source"]["mapping_status"],
            "all_model_paths_and_attention_contracts_match",
        )
        mappings = proposal["source"]["model_mappings"]
        self.assertEqual(set(mappings), {"glm52_nvfp4", "glm52_fp8"})
        self.assertTrue(
            all(
                not value["attention_contract_mismatches"]
                for value in mappings.values()
            )
        )

    def test_large_aic_forwards_are_explicitly_eager_above_capture_limit(self) -> None:
        config = load_json(
            ROOT / "config/cases/glm52_nvfp4/anchors_halton_workload_maximin_96.json"
        )
        self.assertEqual(config["cudagraph_capture_limit"], 8192)
        self.assertLessEqual(max(config["required_cudagraph_capture_sizes"]), 8192)
        self.assertEqual(
            config["eager_forward_token_counts"],
            [16384, 24576, 32768, 49152, 65536, 131072],
        )
        self.assertEqual(config["runtime_constraints"]["max_model_len"], 131074)
        self.assertEqual(
            config["runtime_length_derivation"]["max_aic_input_tokens_per_request"],
            131073,
        )

    def test_scheduler_preserves_native_fpm_boundary(self) -> None:
        source = (ROOT / "scheduler/explicit_case_scheduler.py").read_text()
        tree = ast.parse(source)
        classes = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "InstrumentedScheduler"
        ]
        self.assertEqual(len(classes), 1)
        self.assertIn("super()._bench_inject_prefill", source)
        self.assertIn("num_external_computed_tokens=point.prefix_length", source)
        self.assertIn('"cancelled_points": self._case_cancelled_points', source)

    def test_lws_and_cleanup_contract(self) -> None:
        template = (ROOT / "k8s/run.yaml.tpl").read_text()
        executor = (ROOT / "scripts/execute_stage.sh").read_text()
        self.assertIn("restartPolicy: None", template)
        self.assertIn("fpm.nvidia.com/run-id", template)
        self.assertIn('RUN_ID="${run_id}" "${ROOT}/scripts/cleanup_run.sh"', executor)
        self.assertIn("download_run.sh", executor)

    def test_capacity_repair_preserves_budget_and_role_without_latency(self) -> None:
        candidate = "glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto"
        design_dir = ROOT / f"derived/{candidate}/capacity-design/attempt-2"
        repair = load_json(design_dir / "capacity-repair.json")
        self.assertFalse(repair["latency_labels_used"])
        self.assertEqual(
            repair["counts"],
            {
                "aic_candidate": 306,
                "capacity_eligible": 270,
                "capacity_cancelled": 36,
                "sparse_budget": 96,
                "heldout": 174,
            },
        )
        self.assertEqual(repair["phases"]["prefill"]["replacement_count"], 0)
        self.assertEqual(repair["phases"]["decode"]["replacement_count"], 7)
        expected_anchor_replacements = {
            (16, 131072): (16, 32768),
            (64, 131072): (64, 8192),
            (256, 131072): (256, 1024),
            (1024, 32768): (1024, 256),
        }
        observed_anchor_replacements = {
            tuple(item["filtered_coordinate"]): tuple(item["replacement_coordinate"])
            for item in repair["phases"]["decode"]["replacements"]
            if item["selection_role"] == "anchor"
        }
        self.assertEqual(observed_anchor_replacements, expected_anchor_replacements)
        self.assertTrue(
            all(
                all(item["replacement_role_matches"].values())
                for item in repair["phases"]["decode"]["replacements"]
                if item["selection_role"] == "anchor"
            )
        )
        sparse = load_json(ROOT / repair["artifacts"]["sparse"]["path"])
        heldout = load_json(ROOT / repair["artifacts"]["heldout"]["path"])
        eligible = load_json(ROOT / repair["artifacts"]["eligible_full"]["path"])
        sparse_keys = {point_key(shape) for shape in sparse["shapes"]}
        heldout_keys = {point_key(shape) for shape in heldout["shapes"]}
        eligible_keys = {point_key(shape) for shape in eligible["shapes"]}
        self.assertFalse(sparse["allow_runtime_capacity_filter"])
        self.assertFalse(sparse_keys & heldout_keys)
        self.assertEqual(sparse_keys | heldout_keys, eligible_keys)

    def test_capacity_repair_core_has_no_latency_input(self) -> None:
        phase_design = {
            "selection": [
                {
                    "coordinate": [1, 1],
                    "selection_order": 0,
                    "selection_role": "anchor",
                    "anchor_roles": ["global_min_batch_min_length"],
                },
                {
                    "coordinate": [4, 16],
                    "selection_order": 1,
                    "selection_role": "anchor",
                    "anchor_roles": [
                        "global_max_batch_max_length",
                        "upper_capacity_boundary",
                    ],
                },
            ]
        }
        result = repair_phase(
            phase="decode",
            all_points=[(1, 1), (1, 2), (4, 1), (4, 2), (4, 16)],
            eligible_points={(1, 1), (1, 2), (4, 1), (4, 2)},
            phase_design=phase_design,
        )
        self.assertEqual(result["repaired_points"], [[1, 1], [4, 2]])
        self.assertEqual(result["replacement_count"], 1)

    def test_stage_runner_accepts_capacity_repaired_case_override(self) -> None:
        source = (ROOT / "scripts/run_candidate_stage.sh").read_text()
        self.assertIn('case_file="${CASE_FILE:-${case_file}}"', source)
        self.assertIn('capacity_file="${CAPACITY_FILE:-', source)

    def test_stage_runner_run_id_fits_multinode_lws_revision_label(self) -> None:
        source = (ROOT / "scripts/run_candidate_stage.sh").read_text()
        self.assertIn('run_id="${run_id:0:50}"', source)
        self.assertIn("50 + 3 + 10 = 63", source)

    def test_result_handoff_is_marker_driven_and_timing_safe(self) -> None:
        engine = (ROOT / "scheduler/run_engine.sh").read_text()
        controller = (ROOT / "scripts/execute_stage.sh").read_text()
        downloader = (ROOT / "scripts/download_run.sh").read_text()
        self.assertIn("reuse_validated_timing", engine)
        self.assertIn("FPM_RESULT_GRACE", engine)
        self.assertIn("stage result marker success", controller)
        self.assertIn("stage result volume success", controller)
        self.assertLess(
            downloader.index("scripts/extract_artifacts.py"),
            downloader.index("scripts/resource_timing.py"),
        )
        self.assertIn('--artifacts-dir "${raw_dir}/artifacts"', downloader)
        self.assertIn("for transfer_attempt in 1 2", downloader)
        self.assertIn('gzip -t "${result_tar}"', downloader)
        self.assertIn('tar -tzf "${result_tar}"', downloader)

    def test_all_frozen_json_rejects_duplicate_keys(self) -> None:
        for directory in ("config", "manifests"):
            for path in (ROOT / directory).rglob("*.json"):
                with self.subTest(path=path.relative_to(ROOT)):
                    self.assertIsInstance(load_json(path), dict)


if __name__ == "__main__":
    unittest.main()
