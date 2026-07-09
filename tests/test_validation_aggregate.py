from __future__ import annotations

import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fpm_campaign.aggregate import aggregate  # noqa: E402
from fpm_campaign.validation import validate_benchmark, validate_config  # noqa: E402


def config() -> dict:
    return {
        "schema_version": 1,
        "purpose": "unit",
        "model_id": "unit",
        "warmup_repeats": 2,
        "measured_repeats": 5,
        "runtime_constraints": {
            "max_batch_size": 8,
            "max_fresh_tokens_per_forward": 16,
            "max_total_logical_tokens": 64,
            "max_model_len": 65,
            "max_decode_prefix_length": 63,
            "scheduler_block_size": 16,
        },
        "counts": {"prefill": 1, "decode": 1, "total": 2},
        "required_cudagraph_capture_sizes": [2],
        "shapes": [
            {
                "point_type": "prefill",
                "batch_size": 2,
                "suffix_length": 1,
                "prefix_length": 0,
            },
            {
                "point_type": "decode",
                "batch_size": 2,
                "suffix_length": 1,
                "prefix_length": 8,
            },
        ],
    }


def benchmark(rank: int, scale: float) -> dict:
    cfg = config()
    results = []
    all_times = []
    for point in cfg["shapes"]:
        phase = point["point_type"]
        batch = point["batch_size"]
        suffix = point["suffix_length"]
        prefix = point["prefix_length"]
        times = [scale * value for value in (1.0, 1.1, 0.9, 1.05, 0.95)]
        all_times.extend(times)
        fpms = []
        snapshots = []
        for value in times:
            fpms.append(
                {
                    "version": 1,
                    "dp_rank": rank,
                    "wall_time": value,
                    "scheduled_requests": (
                        {
                            "num_prefill_requests": batch,
                            "sum_prefill_tokens": batch * suffix,
                            "sum_prefill_kv_tokens": 0,
                            "num_decode_requests": 0,
                            "sum_decode_kv_tokens": 0,
                        }
                        if phase == "prefill"
                        else {
                            "num_prefill_requests": 0,
                            "sum_prefill_tokens": 0,
                            "sum_prefill_kv_tokens": 0,
                            "num_decode_requests": batch,
                            "sum_decode_kv_tokens": batch * prefix,
                        }
                    ),
                    "queued_requests": {},
                }
            )
            snapshots.append(
                {
                    "scheduled_new_req_count": batch,
                    "scheduled_cached_req_count": 0,
                    "total_num_scheduled_tokens": batch * suffix,
                    "num_scheduled_tokens": {
                        str(index): suffix for index in range(batch)
                    },
                    "new_req_num_computed_tokens": [prefix] * batch,
                }
            )
        mean = statistics.fmean(times)
        results.append(
            {
                "point": point,
                "fpms": fpms,
                "scheduler_outputs": snapshots,
                "allocation_checks": (
                    [{"allocated_physical_blocks": 2, "predicted_physical_blocks": 2}]
                    * 7
                    if phase == "decode"
                    else []
                ),
                "stats": {
                    "count": 5,
                    "min_seconds": min(times),
                    "median_seconds": statistics.median(times),
                    "mean_seconds": mean,
                    "max_seconds": max(times),
                    "std_seconds": statistics.pstdev(times),
                    "cv_percent": 100 * statistics.pstdev(times) / mean,
                },
            }
        )
    return {
        "schema_version": 2,
        "status": "passed",
        "config": {
            "purpose": "unit",
            "warmup_repeats": 2,
            "measured_repeats": 5,
            "dp_rank": rank,
            "requested_point_count": 2,
            "selected_point_count": 2,
            "cancelled_point_count": 0,
        },
        "requested_points": cfg["shapes"],
        "cancelled_points": [],
        "limits": {
            "max_num_scheduled_tokens": 16,
            "max_num_running_reqs": 8,
            "max_model_len": 65,
            "scheduler_block_size": 16,
            "num_gpu_blocks": 100,
            "available_physical_blocks": 90,
        },
        "capacity_scan": {
            "requested_point_count": 2,
            "eligible_point_count": 2,
            "cancelled_point_count": 0,
            "available_physical_blocks": 90,
            "kv_cache_groups": [{"index": 0}],
        },
        "case_sweep_timing": {
            "scope": "first_case_start_to_result_write",
            "elapsed_clock": "monotonic_ns",
            "elapsed_seconds": 10.0,
            "completed_measured_observations": 10,
            "measured_forward_seconds_sum": sum(all_times),
        },
        "results": results,
        "errors": [],
    }


class ValidationAggregateTest(unittest.TestCase):
    def test_decode_only_engine_envelope_is_shape_derived(self) -> None:
        cfg = config()
        cfg["shapes"] = [cfg["shapes"][1]]
        cfg["counts"] = {"prefill": 0, "decode": 1, "total": 1}
        cfg["engine_envelope"] = {
            "phase_scope": "decode_only",
            "max_num_batched_tokens": 2,
            "max_num_seqs": 2,
            "derived_from_case_shapes": True,
        }
        contract = validate_config(cfg)
        self.assertEqual(contract["active_phases"], ["decode"])
        self.assertEqual(contract["engine_envelope"]["max_num_batched_tokens"], 2)

        value = benchmark(0, 0.01)
        value["config"]["requested_point_count"] = 1
        value["config"]["selected_point_count"] = 1
        value["requested_points"] = cfg["shapes"]
        value["results"] = [value["results"][1]]
        value["limits"]["max_num_scheduled_tokens"] = 2
        value["limits"]["max_num_running_reqs"] = 2
        value["capacity_scan"]["requested_point_count"] = 1
        value["capacity_scan"]["eligible_point_count"] = 1
        value["case_sweep_timing"]["completed_measured_observations"] = 5
        value["case_sweep_timing"]["measured_forward_seconds_sum"] = sum(
            item["wall_time"] for item in value["results"][0]["fpms"]
        )
        self.assertEqual(validate_benchmark(value, cfg)["measured_points"], 1)

    def test_probe_can_use_complete_phase_domain_engine_envelope(self) -> None:
        cfg = config()
        cfg["shapes"] = [cfg["shapes"][1]]
        cfg["counts"] = {"prefill": 0, "decode": 1, "total": 1}
        cfg["engine_envelope"] = {
            "phase_scope": "decode_only",
            "max_num_batched_tokens": 8192,
            "max_num_seqs": 1024,
            "derived_from_case_shapes": False,
            "derived_from_complete_phase_domain": True,
            "complete_phase_domain_shape_count": 184,
        }
        cfg["runtime_constraints"]["max_fresh_tokens_per_forward"] = 131072
        cfg["runtime_constraints"]["max_batch_size"] = 1024
        contract = validate_config(cfg)
        self.assertEqual(contract["engine_envelope"]["max_num_batched_tokens"], 8192)
        self.assertTrue(
            contract["engine_envelope"]["derived_from_complete_phase_domain"]
        )

    def test_engine_prewarm_is_validated_but_excluded_from_results(self) -> None:
        cfg = config()
        cfg["engine_prewarm_shapes"] = [cfg["shapes"][0]]
        cfg["engine_prewarm_repeats"] = 1
        contract = validate_config(cfg)
        self.assertEqual(contract["prewarm_keys"], [("prefill", 2, 1, 0)])

        value = benchmark(0, 0.01)
        value["config"]["engine_prewarm_point_count"] = 1
        value["config"]["engine_prewarm_repeats"] = 1
        value["engine_prewarm"] = {
            "points": cfg["engine_prewarm_shapes"],
            "completed_observations": 1,
            "included_in_results": False,
            "included_in_case_sweep_timing": False,
        }
        verdict = validate_benchmark(value, cfg)
        self.assertEqual(verdict["measured_points"], 2)
        self.assertEqual(len(value["results"]), 2)

        value["engine_prewarm"]["completed_observations"] = 0
        with self.assertRaisesRegex(ValueError, "prewarm completion"):
            validate_benchmark(value, cfg)

    def test_lower_runtime_max_model_len_is_a_valid_capacity_override(self) -> None:
        cfg = config()
        value = benchmark(0, 0.01)
        value["limits"]["max_model_len"] = 33
        self.assertEqual(validate_benchmark(value, cfg)["measured_points"], 2)
        value["limits"]["max_model_len"] = 66
        with self.assertRaisesRegex(ValueError, "valid capacity override"):
            validate_benchmark(value, cfg)

    def test_rank_validation_and_max_aggregation(self) -> None:
        cfg = config()
        self.assertEqual(
            validate_benchmark(benchmark(0, 0.01), cfg)["measured_points"], 2
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "cases.json"
            config_path.write_text(json.dumps(cfg))
            paths = []
            for rank, scale in ((0, 0.01), (1, 0.02)):
                path = root / f"benchmark_dp{rank}.json"
                path.write_text(json.dumps(benchmark(rank, scale)))
                paths.append(path)
            spec = {
                "run_id": "unit-run",
                "candidate_id": "unit",
                "stage": "probe",
                "topology": {"data_parallel_size": 2},
            }
            spec_path = root / "run-spec.json"
            spec_path.write_text(json.dumps(spec))
            result = aggregate(paths, config_path, spec_path)
            self.assertEqual(result["measured_point_count"], 2)
            self.assertEqual(result["results"][0]["point"]["local_batch_size"], 2)
            self.assertEqual(result["results"][0]["point"]["global_batch_size"], 4)
            expected = [0.02, 0.022, 0.018, 0.021, 0.019]
            for actual, wanted in zip(
                result["results"][0]["topology_wall_times_seconds"],
                expected,
                strict=True,
            ):
                self.assertAlmostEqual(actual, wanted)


if __name__ == "__main__":
    unittest.main()
