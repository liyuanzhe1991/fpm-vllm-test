from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.aic_export import (  # noqa: E402
    FIELDS,
    engine_config,
    export,
    rows,
    tuning_iterations,
    validate_rows,
    validate_tuning_iterations,
)
from fpm_campaign.analysis import (  # noqa: E402
    graph_bucket,
    predict_idw4,
    predict_local_quadratic12,
    summarize,
)
from fpm_campaign.capability import (  # noqa: E402
    _auto_attention_marker_checks,
    evaluate as evaluate_capability,
    extract_runtime_evidence,
)
from fpm_campaign.cv import combine_rerun_configs, generate_rerun_config  # noqa: E402
from fpm_campaign.report import (  # noqa: E402
    capability_rows,
    confirmatory_sampler_rows,
    frozen_accuracy_passed_candidates,
    frozen_accuracy_passed_models,
    passed_candidate_summary_rows,
)
from fpm_campaign.timing_policy import decide as decide_timing  # noqa: E402
from fpm_campaign.visualization import payloads, render  # noqa: E402


class AnalysisExportTest(unittest.TestCase):
    def test_baseline_auto_accepts_registered_decode_backend_selected_at_runtime(
        self,
    ) -> None:
        contracts = json.loads((ROOT / "config/backend_contracts.json").read_text())
        checks = _auto_attention_marker_checks(
            ROOT,
            "Using AttentionBackendEnum.FLASHMLA_SPARSE backend.",
            ["decode"],
            contracts.get("marker_aliases") or {},
        )
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0]["axis"], "decode_attention")
        self.assertTrue(checks[0]["pass"], checks[0])
        self.assertIn(
            "Using FLASHINFER_MLA_SPARSE attention backend",
            checks[0]["markers"],
        )
        self.assertIn("Using FLASHMLA_SPARSE attention backend", checks[0]["markers"])

    def test_cv_rerun_union_is_valid_and_deduplicated(self) -> None:
        base = json.loads(
            (
                ROOT
                / "derived/glm52_nvfp4__tp__w4__tp4_pp1_dp1_ep0__be_baseline_auto/capacity-design/attempt-2/capacity_repaired_sparse_96.json"
            ).read_text()
        )
        aggregate = {
            "run_id": "source-a",
            "results": [
                {
                    "point": {
                        "point_type": "decode",
                        "local_batch_size": 64,
                        "suffix_length": 1,
                        "prefix_length": 256,
                    },
                    "topology_stats": {"cv_percent": 20.0},
                }
            ],
        }
        first = generate_rerun_config(aggregate, base)
        self.assertIsNotNone(first)
        second = json.loads(json.dumps(first))
        second["cv_rerun"]["source_run_id"] = "source-b"
        union = combine_rerun_configs([first, second])
        self.assertEqual(union["counts"]["total"], 1)
        self.assertEqual(
            union["cv_rerun_union"]["source_run_ids"],
            ["source-a", "source-b"],
        )

    def test_only_prefrozen_accuracy_can_promote_model(self) -> None:
        documents = [
            {
                "candidate_id": "development__tep__w4",
                "selection_and_predictor_frozen_before_validation_labels": False,
                "primary": {"overall_pass": True},
            },
            {
                "candidate_id": "confirmed__tep__w4",
                "selection_and_predictor_frozen_before_validation_labels": True,
                "primary": {"overall_pass": True},
            },
            {
                "candidate_id": "failed__tep__w4",
                "selection_and_predictor_frozen_before_validation_labels": True,
                "primary": {"overall_pass": False},
            },
        ]
        self.assertEqual(frozen_accuracy_passed_models(documents), {"confirmed"})
        self.assertEqual(
            frozen_accuracy_passed_candidates(documents),
            {"confirmed__tep__w4"},
        )

    def test_sampler_comparison_excludes_development_evaluation(self) -> None:
        phase_metrics = {
            "heldout_count": 40,
            "mape_pct": 7.0,
            "median_ape_pct": 5.0,
            "p95_ape_pct": 15.0,
            "max_ape_pct": 20.0,
            "acceptance_status": "passed",
        }
        base = {
            "candidate_id": "confirmed__tep__w4",
            "primary": {"predictor": "fixed"},
            "summaries": {"sampler": {"fixed": {"prefill": phase_metrics}}},
        }
        development = {**base, "method_freeze_status": "post_validation_development"}
        frozen = {**base, "method_freeze_status": "frozen_before_validation"}
        rows = confirmatory_sampler_rows([development, frozen])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sampler"], "sampler")

    def test_passed_candidate_summary_requires_frozen_overall_pass(self) -> None:
        document = {
            "candidate_id": "confirmed__tep__w4",
            "selection_and_predictor_frozen_before_validation_labels": True,
            "_report_budget": 48,
            "_report_evidence": "accuracy.json",
            "primary": {
                "overall_pass": True,
                "sampler": "sampler",
                "predictor": "predictor",
                "by_phase": {
                    "prefill": {
                        "mape_pct": 1.5,
                        "median_ape_pct": 1.0,
                        "p95_ape_pct": 2.0,
                    },
                    "decode": {
                        "mape_pct": 3.5,
                        "median_ape_pct": 3.0,
                        "p95_ape_pct": 4.0,
                    },
                },
            },
        }
        rows = passed_candidate_summary_rows([document])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["budget"], 48)

    def test_mape_is_mean_ape_not_median_ape(self) -> None:
        rows = [
            {
                "absolute_percentage_error_pct": value,
                "observed_seconds": 1.0,
                "predicted_seconds": 1.0,
                "nearest_distance": 0.0,
                "regime_fallback": False,
            }
            for value in (1.0, 2.0, 30.0)
        ]
        metrics = summarize(rows)
        self.assertAlmostEqual(metrics["mape_pct"], 11.0)
        self.assertAlmostEqual(metrics["median_ape_pct"], 2.0)

    def test_statistical_idw4_is_positive_and_deterministic(self) -> None:
        constraints = {
            "max_batch_size": 16,
            "max_fresh_tokens_per_forward": 256,
            "max_total_logical_tokens": 4096,
            "max_model_len": 4097,
            "max_decode_prefix_length": 4095,
            "scheduler_block_size": 64,
        }
        sources = {
            ("prefill", 1, 1, 0): 0.001,
            ("prefill", 1, 16, 0): 0.004,
            ("prefill", 4, 1, 0): 0.003,
            ("prefill", 4, 16, 0): 0.010,
        }
        target = ("prefill", 2, 4, 0)
        first = predict_idw4(
            target,
            sources,
            constraints,
            workload=True,
            log_latency=True,
            regime_aware=False,
            base_capture_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        )
        second = predict_idw4(
            target,
            sources,
            constraints,
            workload=True,
            log_latency=True,
            regime_aware=False,
            base_capture_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        )
        self.assertEqual(first, second)
        self.assertGreater(first[0], 0)
        self.assertEqual(len(first[2]), 4)

    def test_capture_bucket_uses_forward_tokens(self) -> None:
        sizes = [1, 2, 4, 8, 16, 32, 64]
        self.assertEqual(graph_bucket(("prefill", 3, 5, 0), sizes), 16)
        self.assertEqual(graph_bucket(("decode", 17, 1, 128), sizes), 32)

    def test_local_quadratic12_is_positive_and_deterministic(self) -> None:
        constraints = {
            "max_batch_size": 16,
            "max_fresh_tokens_per_forward": 256,
            "max_total_logical_tokens": 4096,
            "max_model_len": 4097,
            "max_decode_prefix_length": 4095,
            "scheduler_block_size": 64,
        }
        sources = {
            ("prefill", batch, length, 0): 0.001 + 0.0002 * batch + 0.0001 * length
            for batch in (1, 2, 4, 8)
            for length in (1, 4, 16)
        }
        target = ("prefill", 3, 8, 0)
        first = predict_local_quadratic12(target, sources, constraints)
        second = predict_local_quadratic12(target, sources, constraints)
        self.assertEqual(first, second)
        self.assertGreater(first[0], 0)
        self.assertEqual(len(first[2]), 12)

    def test_aic_rows_preserve_local_global_batch_semantics(self) -> None:
        aggregate = {
            "run_id": "unit",
            "candidate_id": "glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1",
            "results": [
                {
                    "point": {
                        "point_type": "decode",
                        "local_batch_size": 3,
                        "global_batch_size": 6,
                        "suffix_length": 1,
                        "prefix_length": 128,
                    },
                    "topology_stats": {
                        "count": 5,
                        "median_seconds": 0.002,
                        "cv_percent": 2.0,
                    },
                    "rank_median_seconds": {"0": 0.0018, "1": 0.002},
                    "rank_median_skew_pct": 10.0,
                }
            ],
        }
        run_spec = {
            "model": {
                "model_id": "glm52_nvfp4",
                "served_model_name": "zai-org/GLM-5.2",
                "weight_precision": "NVFP4",
                "kv_cache_dtype": "fp8_e4m3",
            },
            "topology": {
                "tensor_parallel_size": 2,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 2,
                "expert_parallel_enabled": True,
            },
        }
        values = rows(ROOT, aggregate, run_spec)
        validate_rows(values)
        self.assertEqual(list(values[0]), FIELDS)
        self.assertEqual(values[0]["batch_size"], 3)
        self.assertEqual(values[0]["global_batch_size"], 6)
        self.assertEqual(values[0]["isl"], 1)
        self.assertEqual(values[0]["step"], 128)
        self.assertEqual(values[0]["latency"], 2.0)

    def test_latency_surface_uses_raw_linear_axes(self) -> None:
        aggregate = {
            "candidate_id": "unit",
            "stage": "full",
            "results": [
                {
                    "point": {
                        "point_type": "prefill",
                        "local_batch_size": 2,
                        "suffix_length": 16,
                        "prefix_length": 0,
                    },
                    "topology_stats": {"median_seconds": 0.003},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "aggregate.json"
            path.write_text(json.dumps(aggregate))
            values = payloads([path])
        self.assertEqual(values[0]["points"], [{"b": 2, "l": 16, "z": 3.0}])
        output = render(values)
        self.assertIn("Raw linear axes", output)
        self.assertNotIn("log2", output)
        self.assertIn("<canvas", output)

    def test_aic_tuning_export_is_nested_by_repeat_and_dp_rank(self) -> None:
        aggregate = {
            "run_id": "unit-run",
            "topology": {"data_parallel_size": 2},
            "results": [
                {
                    "point": {
                        "point_type": "decode",
                        "local_batch_size": 3,
                        "global_batch_size": 6,
                        "suffix_length": 1,
                        "prefix_length": 128,
                    },
                    "rank_wall_times_seconds": {
                        "0": [0.002, 0.003],
                        "1": [0.004, 0.005],
                    },
                }
            ],
        }
        values = tuning_iterations(aggregate)
        validate_tuning_iterations(values)
        self.assertEqual(len(values), 2)
        self.assertEqual([item["dp_rank"] for item in values[0]], [0, 1])
        self.assertEqual(values[0][1]["wall_time"], 0.004)
        self.assertEqual(values[0][0]["scheduled_requests"]["num_decode_requests"], 3)
        self.assertEqual(
            values[0][0]["scheduled_requests"]["sum_decode_kv_tokens"], 384
        )

    def test_aic_engine_config_maps_tep_parallelism(self) -> None:
        campaign = {"campaign_id": "unit", "runtime": {"vllm_version": "0.24.0"}}
        spec = {
            "model": {
                "served_model_name": "zai-org/GLM-5.2",
                "weight_precision": "NVFP4",
                "kv_cache_dtype": "fp8_e4m3",
                "architecture": "GlmMoeDsaForCausalLM",
            },
            "runtime": {"block_size": 64},
            "topology": {
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "expert_parallel_enabled": True,
            },
        }
        value = engine_config(campaign, spec)
        self.assertEqual(value["backend"], "vllm")
        self.assertEqual(value["system_name"], "b200_sxm")
        self.assertEqual(value["moe_tp_size"], 1)
        self.assertEqual(value["moe_ep_size"], 8)
        self.assertEqual(value["kv_cache_dtype"], "fp8")

    def test_flat_schema_declares_it_is_not_direct_aic_input(self) -> None:
        schema = json.loads(
            (ROOT / "config/schemas/fpm_forward_perf_v1.schema.json").read_text()
        )
        self.assertIn("not the direct AIC", schema["description"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]))

    def test_export_writes_direct_aic_json_without_pyarrow_requirement(self) -> None:
        aggregate = {
            "run_id": "unit-run",
            "candidate_id": "glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1",
            "topology": {"data_parallel_size": 1},
            "results": [
                {
                    "point": {
                        "point_type": "prefill",
                        "local_batch_size": 2,
                        "global_batch_size": 2,
                        "suffix_length": 8,
                        "prefix_length": 0,
                    },
                    "topology_stats": {
                        "count": 2,
                        "median_seconds": 0.0025,
                        "cv_percent": 20.0,
                    },
                    "rank_median_seconds": {"0": 0.0025},
                    "rank_median_skew_pct": 0.0,
                    "rank_wall_times_seconds": {"0": [0.002, 0.003]},
                }
            ],
        }
        run_spec = {
            "model": {
                "model_id": "glm52_nvfp4",
                "served_model_name": "zai-org/GLM-5.2",
                "weight_precision": "NVFP4",
                "kv_cache_dtype": "fp8_e4m3",
                "architecture": "GlmMoeDsaForCausalLM",
            },
            "runtime": {"block_size": 64},
            "topology": {
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "expert_parallel_enabled": True,
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            aggregate_path = base / "aggregate.json"
            spec_path = base / "run-spec.json"
            output = base / "export"
            aggregate_path.write_text(json.dumps(aggregate))
            spec_path.write_text(json.dumps(run_spec))
            manifest = export(ROOT, aggregate_path, spec_path, output)
            direct = json.loads((output / "aic_fpm_tuning_iterations.json").read_text())
            self.assertEqual(len(direct), 2)
            self.assertEqual(
                direct[0][0]["scheduled_requests"]["sum_prefill_tokens"], 16
            )
            self.assertEqual(
                manifest["aic_direct_input"]["consumer"],
                "RustForwardPassPerfModel.tune_with_fpms",
            )
            self.assertIn(
                manifest["analytical_companion"]["parquet_status"],
                {"passed", "unavailable_pyarrow_not_installed"},
            )

    def test_capability_allows_recorded_extreme_capacity_cancellations(self) -> None:
        results = []
        for phase, points in {
            "prefill": [(1, 1, 0), (2, 16, 0)],
            "decode": [(1, 1, 1), (2, 1, 16)],
        }.items():
            for batch, suffix, prefix in points:
                results.append(
                    {
                        "point": {
                            "point_type": phase,
                            "local_batch_size": batch,
                            "suffix_length": suffix,
                            "prefix_length": prefix,
                        }
                    }
                )
        aggregate = {
            "run_id": "unit",
            "candidate_id": "unit",
            "measured_point_count": 4,
            "cancelled_points": [["decode", 1024, 1, 1024]],
            "results": results,
        }
        spec = {
            "run_id": "unit",
            "candidate_id": "unit",
            "model": {
                "model_id": "glm52_nvfp4",
                "model_path": "/model-cache/models--nvidia--GLM-5.2-NVFP4",
                "architecture": "GlmMoeDsaForCausalLM",
                "weight_precision": "NVFP4",
                "kv_cache_dtype": "fp8_e4m3",
            },
            "topology": {
                "world_size": 1,
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "expert_parallel_enabled": False,
                "nodes": 1,
                "gpus_per_node": 1,
            },
            "runtime": {
                "block_size": 64,
                "max_model_len": 1048577,
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "max_cudagraph_capture_size": 8192,
            },
            "backend_variant": {
                "id": "baseline_auto",
                "static_status": "eligible_for_runtime_probe",
                "runtime_args": [],
                "expected_markers": [
                    "Using FLASHINFER_MLA_SPARSE attention backend",
                    "Using FLASH_ATTN MLA prefill backend",
                    "Using 'FLASHINFER_TRTLLM' NvFp4 MoE backend",
                ],
                "forbidden_markers": [],
            },
        }
        contracts = json.loads((ROOT / "config/backend_contracts.json").read_text())
        markers = [
            *contracts["models"]["glm52_nvfp4"]["attention"]["required_log_markers"],
            contracts["models"]["glm52_nvfp4"]["moe"]["required_log_marker"],
        ]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            aggregate_path = base / "aggregate.json"
            spec_path = base / "run-spec.json"
            logs = base / "logs"
            resolved = base / "resolved"
            logs.mkdir()
            resolved.mkdir()
            aggregate_path.write_text(json.dumps(aggregate))
            spec_path.write_text(json.dumps(spec))
            (logs / "pod.log").write_text("\n".join(markers))
            (resolved / "resolved-config-node0.json").write_text(
                json.dumps(
                    {
                        "vllm_version": "0.24.0",
                        "gpu_info": {"gpus": [{"name": "NVIDIA B200"}]},
                        "config": {
                            "engine_args": {
                                "model": spec["model"]["model_path"],
                                "tensor_parallel_size": 1,
                                "pipeline_parallel_size": 1,
                                "data_parallel_size": 1,
                                "enable_expert_parallel": False,
                                "kv_cache_dtype": "fp8_e4m3",
                                "block_size": 64,
                                "max_model_len": 1048577,
                                "attention_config": {},
                                "compilation_config": {
                                    "cudagraph_mode": "FULL_AND_PIECEWISE",
                                    "max_cudagraph_capture_size": 8192,
                                },
                            }
                        },
                    }
                )
            )
            value = evaluate_capability(ROOT, aggregate_path, logs, spec_path, resolved)
            phase_only = dict(aggregate)
            phase_only["results"] = [
                item
                for item in aggregate["results"]
                if item["point"]["point_type"] == "prefill"
            ]
            phase_only["measured_point_count"] = len(phase_only["results"])
            phase_only["cancelled_points"] = []
            aggregate_path.write_text(json.dumps(phase_only))
            phase_only_value = evaluate_capability(
                ROOT, aggregate_path, logs, spec_path, resolved
            )
        self.assertEqual(value["status"], "passed", value)
        self.assertEqual(phase_only_value["status"], "passed", phase_only_value)
        self.assertEqual(
            phase_only_value["runtime_capacity_check"]["measured_by_phase"],
            {"prefill": 2},
        )
        self.assertEqual(value["outcome"], "passed_with_runtime_capacity_cancellations")
        self.assertEqual(
            value["runtime_evidence"]["validation_scope"]["level"],
            "integrated_FPM_forward_plus_resolved_config_plus_runtime_log_markers",
        )

    def test_runtime_backend_evidence_preserves_topology_precision_and_dispatch(
        self,
    ) -> None:
        contracts = json.loads((ROOT / "config/backend_contracts.json").read_text())
        spec = {
            "model": {
                "model_id": "glm52_nvfp4",
                "architecture": "GlmMoeDsaForCausalLM",
                "weight_precision": "NVFP4",
                "kv_cache_dtype": "fp8_e4m3",
            },
            "topology": {
                "world_size": 4,
                "tensor_parallel_size": 2,
                "pipeline_parallel_size": 2,
                "data_parallel_size": 1,
                "expert_parallel_enabled": False,
                "nodes": 1,
                "gpus_per_node": 4,
            },
            "runtime": {
                "block_size": 64,
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "max_cudagraph_capture_size": 8192,
            },
        }
        text = "\n".join(
            [
                "Using FLASHINFER_MLA_SPARSE attention backend",
                "Using FLASH_ATTN MLA prefill backend",
                "FA4 unsupported, defaulting to FA version 2.",
                "Using 'FLASHINFER_TRTLLM' NvFp4 MoE backend",
                "Using ['CUSTOM', 'SYMM_MEM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'",
                "Using ['PYNCCL'] all-reduce backends (in dispatch order) for group 'pp:0'",
                "NCCL version 2.28.9+cuda13.0",
            ]
        )
        value = extract_runtime_evidence(
            text,
            "glm52_nvfp4",
            contracts["models"]["glm52_nvfp4"],
            spec,
        )
        self.assertEqual(value["configuration"]["parallel_mode"], "PP")
        self.assertEqual(value["configuration"]["precision"]["weights"], "NVFP4")
        self.assertEqual(value["configuration"]["precision"]["kv_cache"], "fp8_e4m3")
        self.assertEqual(
            value["backends"]["attention"]["prefill"]["implementation"], "FA2"
        )
        self.assertEqual(
            value["backends"]["communication"]["group_dispatch_order"]["tp"],
            ["CUSTOM", "SYMM_MEM", "PYNCCL"],
        )
        self.assertEqual(
            value["backends"]["communication"]["group_dispatch_order"]["pp"],
            ["PYNCCL"],
        )

    def test_capability_report_row_names_configuration_and_backends(self) -> None:
        contracts = json.loads((ROOT / "config/backend_contracts.json").read_text())
        spec = {
            "run_id": "unit-run",
            "candidate_id": "glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1",
            "model": {
                "model_id": "glm52_nvfp4",
                "served_model_name": "zai-org/GLM-5.2",
                "architecture": "GlmMoeDsaForCausalLM",
                "weight_precision": "NVFP4",
                "kv_cache_dtype": "fp8_e4m3",
            },
            "topology": {
                "world_size": 4,
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "expert_parallel_enabled": True,
                "nodes": 1,
                "gpus_per_node": 4,
            },
            "runtime": {
                "block_size": 64,
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "max_cudagraph_capture_size": 8192,
            },
        }
        text = "\n".join(
            [
                "Using FLASHINFER_MLA_SPARSE attention backend",
                "Using FLASH_ATTN MLA prefill backend",
                "defaulting to FA version 2",
                "Using 'FLASHINFER_TRTLLM' NvFp4 MoE backend",
                "Using ['CUSTOM', 'SYMM_MEM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'",
                "Using ['PYNCCL'] all-reduce backends (in dispatch order) for group 'ep:0'",
                "NCCL version 2.28.9+cuda13.0",
            ]
        )
        runtime_evidence = extract_runtime_evidence(
            text,
            "glm52_nvfp4",
            contracts["models"]["glm52_nvfp4"],
            spec,
        )
        capability = {
            "candidate_id": spec["candidate_id"],
            "model_id": "glm52_nvfp4",
            "status": "passed",
            "outcome": "passed_without_runtime_capacity_cancellations",
            "marker_checks": [{"pass": True}],
            "fpm_check": {"measured_point_count": 8},
            "runtime_evidence": runtime_evidence,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            relative = Path(spec["candidate_id"]) / "probe/attempt-1"
            derived = root / "derived" / relative
            control = root / "runs" / relative / "control"
            derived.mkdir(parents=True)
            control.mkdir(parents=True)
            (derived / "capability.json").write_text(json.dumps(capability))
            (control / "run-spec.json").write_text(json.dumps(spec))
            values = capability_rows(root)
        self.assertEqual(len(values), 1)
        self.assertEqual(values[0]["parallel_mode"], "TEP")
        self.assertEqual(values[0]["weight_precision"], "NVFP4")
        self.assertEqual(values[0]["kv_cache_precision"], "fp8_e4m3")
        self.assertEqual(values[0]["prefill_attention_backend"], "FLASH_ATTN (FA2)")
        self.assertIn("CUSTOM -> SYMM_MEM -> PYNCCL", values[0]["tp_backend"])
        self.assertEqual(values[0]["dp_backend"], "N/A (group inactive)")

    def test_timing_policy_projects_actual_sampler_union(self) -> None:
        aggregate = {
            "run_id": "unit",
            "candidate_id": "glm52_nvfp4__tep__w4__tp4_pp1_dp1_ep1",
            "topology": {},
            "measured_point_count": 8,
        }
        benchmark = {
            "config": {"warmup_repeats": 2, "measured_repeats": 5},
            "case_sweep_timing": {"elapsed_seconds": 56.0},
        }
        timing = {"validation_status": "passed", "elapsed_seconds": 100.0}
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            artifacts = base / "artifacts"
            artifacts.mkdir()
            aggregate_path = base / "aggregate.json"
            aggregate_path.write_text(json.dumps(aggregate))
            (artifacts / "benchmark.json").write_text(json.dumps(benchmark))
            (artifacts / "run-timing-node0.json").write_text(json.dumps(timing))
            result = decide_timing(ROOT, aggregate_path, artifacts)
        design = json.loads((ROOT / "manifests/sampling_design.json").read_text())
        primary = json.loads(
            (
                ROOT
                / design["artifacts"][
                    "glm52_nvfp4:anchors_halton_workload_maximin_96.json"
                ]["path"]
            ).read_text()
        )
        projected = result["sparse"]["projected_job_seconds"]
        self.assertEqual(projected["point_count"], primary["counts"]["total"])
        self.assertEqual(
            projected["capture_size_count"],
            len(primary["required_cudagraph_capture_sizes"]),
        )
        self.assertGreaterEqual(
            projected["capture_scaled_conservative_seconds"],
            projected["fixed_initialization_seconds"],
        )

    def test_timing_policy_resolves_runtime_profile_to_aic_case_source(self) -> None:
        aggregate = {
            "run_id": "unit-bf16",
            "candidate_id": "glm52_nvfp4_bf16kv__tp4__w4__phase_decode",
            "topology": {},
            "measured_point_count": 2,
        }
        benchmark = {
            "config": {"warmup_repeats": 2, "measured_repeats": 5},
            "case_sweep_timing": {"elapsed_seconds": 14.0},
        }
        timing = {"validation_status": "passed", "elapsed_seconds": 30.0}
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            artifacts = base / "artifacts"
            artifacts.mkdir()
            aggregate_path = base / "aggregate.json"
            aggregate_path.write_text(json.dumps(aggregate))
            (artifacts / "benchmark.json").write_text(json.dumps(benchmark))
            (artifacts / "run-timing-node0.json").write_text(json.dumps(timing))
            result = decide_timing(ROOT, aggregate_path, artifacts)
        self.assertEqual(result["model_profile_id"], "glm52_nvfp4_bf16kv")
        self.assertEqual(result["aic_case_source_model_id"], "glm52_nvfp4")


if __name__ == "__main__":
    unittest.main()
