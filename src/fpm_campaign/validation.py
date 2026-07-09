from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .cases import legal_key, point_key, required_capture_sizes


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != 1:
        raise ValueError(f"unsupported case schema: {config.get('schema_version')}")
    shapes = config.get("shapes") or []
    keys = [point_key(shape) for shape in shapes]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("case shapes must be non-empty and unique")
    prewarm_shapes = config.get("engine_prewarm_shapes") or []
    prewarm_keys = [point_key(shape) for shape in prewarm_shapes]
    if len(prewarm_keys) != len(set(prewarm_keys)):
        raise ValueError("engine prewarm shapes must be unique")
    if any(key[0] != "prefill" for key in prewarm_keys):
        raise ValueError("engine prewarm currently supports prefill shapes only")
    constraints = config.get("runtime_constraints") or {}
    required_constraint_names = {
        "max_batch_size",
        "max_fresh_tokens_per_forward",
        "max_total_logical_tokens",
        "max_model_len",
        "max_decode_prefix_length",
        "scheduler_block_size",
    }
    if not required_constraint_names <= constraints.keys():
        raise ValueError("case config lacks runtime constraints")
    constraints = {name: int(value) for name, value in constraints.items()}
    for key in keys:
        legal, reason = legal_key(key, constraints)
        if not legal:
            raise ValueError(f"illegal case {key}: {reason}")
    for key in prewarm_keys:
        legal, reason = legal_key(key, constraints)
        if not legal:
            raise ValueError(f"illegal engine prewarm case {key}: {reason}")
    counts = {
        "prefill": sum(key[0] == "prefill" for key in keys),
        "decode": sum(key[0] == "decode" for key in keys),
        "total": len(keys),
    }
    if config.get("counts") != counts:
        raise ValueError(
            f"declared counts mismatch: {config.get('counts')} != {counts}"
        )
    warmups = int(config.get("warmup_repeats", -1))
    repeats = int(config.get("measured_repeats", 0))
    if warmups < 0 or repeats < 1:
        raise ValueError("invalid repeat policy")
    active_phases = sorted({key[0] for key in keys})
    envelope = config.get("engine_envelope")
    if envelope is None:
        engine_envelope = {
            "phase_scope": "mixed_or_nominal",
            "max_num_batched_tokens": constraints["max_fresh_tokens_per_forward"],
            "max_num_seqs": constraints["max_batch_size"],
            "derived_from_case_shapes": False,
        }
    else:
        if not isinstance(envelope, dict):
            raise ValueError("engine_envelope must be an object")
        expected_scope = (
            f"{active_phases[0]}_only" if len(active_phases) == 1 else "mixed"
        )
        if envelope.get("phase_scope") != expected_scope:
            raise ValueError(
                f"engine envelope phase_scope={envelope.get('phase_scope')!r}, "
                f"expected {expected_scope!r}"
            )
        case_max_forward_tokens = max(key[1] * key[2] for key in keys)
        case_max_sequences = max(key[1] for key in keys)
        max_forward_tokens = int(envelope.get("max_num_batched_tokens", -1))
        max_sequences = int(envelope.get("max_num_seqs", -1))
        from_case_shapes = envelope.get("derived_from_case_shapes") is True
        from_complete_domain = (
            envelope.get("derived_from_complete_phase_domain") is True
        )
        if from_case_shapes == from_complete_domain:
            raise ValueError(
                "engine envelope must identify exactly one derivation source"
            )
        if from_case_shapes:
            if max_forward_tokens != case_max_forward_tokens:
                raise ValueError(
                    "engine envelope max_num_batched_tokens must equal the largest "
                    f"case forward-token count {case_max_forward_tokens}"
                )
            if max_sequences != case_max_sequences:
                raise ValueError(
                    "engine envelope max_num_seqs must equal the largest case batch "
                    f"size {case_max_sequences}"
                )
        else:
            if int(envelope.get("complete_phase_domain_shape_count", 0)) < len(keys):
                raise ValueError("complete phase-domain envelope has an invalid count")
            if max_forward_tokens < case_max_forward_tokens:
                raise ValueError("complete phase-domain envelope is smaller than case")
            if max_sequences < case_max_sequences:
                raise ValueError(
                    "complete phase-domain sequence envelope is smaller than case"
                )
            if max_forward_tokens > constraints["max_fresh_tokens_per_forward"]:
                raise ValueError(
                    "complete phase-domain token envelope exceeds constraints"
                )
            if max_sequences > constraints["max_batch_size"]:
                raise ValueError(
                    "complete phase-domain sequence envelope exceeds constraints"
                )
        engine_envelope = {
            "phase_scope": expected_scope,
            "max_num_batched_tokens": max_forward_tokens,
            "max_num_seqs": max_sequences,
            "derived_from_case_shapes": from_case_shapes,
            "derived_from_complete_phase_domain": from_complete_domain,
        }
    prewarm_repeats = int(config.get("engine_prewarm_repeats", 0))
    if prewarm_keys and prewarm_repeats < 1:
        raise ValueError("engine prewarm shapes require positive repeats")
    if not prewarm_keys and prewarm_repeats != 0:
        raise ValueError("engine prewarm repeats require prewarm shapes")
    declared_capture = config.get("required_cudagraph_capture_sizes") or []
    if declared_capture != sorted(set(int(value) for value in declared_capture)):
        raise ValueError("CUDA graph capture sizes must be sorted and unique")
    legacy_capture_contract = "cudagraph_capture_limit" not in config
    capture_limit = int(
        config.get(
            "cudagraph_capture_limit",
            max((int(value) for value in declared_capture), default=-1),
        )
    )
    if capture_limit < 1:
        raise ValueError("case config lacks a valid CUDA graph capture limit")
    if any(int(value) > capture_limit for value in declared_capture):
        raise ValueError("declared CUDA graph size exceeds the capture limit")
    declared_eager = config.get("eager_forward_token_counts") or []
    if declared_eager != sorted(set(int(value) for value in declared_eager)):
        raise ValueError("eager forward token counts must be sorted and unique")
    actual_required = set(required_capture_sizes([*shapes, *prewarm_shapes], []))
    capture_required = {value for value in actual_required if value <= capture_limit}
    eager_required = {value for value in actual_required if value > capture_limit}
    if not capture_required <= set(declared_capture):
        raise ValueError(
            "CUDA graph sizes do not cover every capturable forward token count"
        )
    if legacy_capture_contract and eager_required:
        raise ValueError("legacy CUDA graph contract cannot contain eager case sizes")
    if not legacy_capture_contract and eager_required != set(declared_eager):
        raise ValueError(
            "eager forward token counts do not match uncaptured case sizes"
        )
    return {
        "keys": keys,
        "key_set": set(keys),
        "counts": counts,
        "active_phases": active_phases,
        "engine_envelope": engine_envelope,
        "warmups": warmups,
        "repeats": repeats,
        "prewarm_keys": prewarm_keys,
        "prewarm_repeats": prewarm_repeats,
        "constraints": constraints,
        "cudagraph_capture_limit": capture_limit,
        "eager_forward_token_counts": sorted(eager_required),
    }


def _close(actual: Any, expected: float) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=1e-11, abs_tol=1e-14)


def validate_benchmark(
    benchmark: dict[str, Any],
    config: dict[str, Any],
    capacity_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    contract = validate_config(config)
    capacity_contract = validate_config(capacity_config or config)
    if benchmark.get("schema_version") != 2:
        raise ValueError(
            f"unsupported benchmark schema: {benchmark.get('schema_version')}"
        )
    if benchmark.get("status") != "passed":
        raise ValueError(f"benchmark failed: {benchmark.get('errors')}")
    result_config = benchmark.get("config") or {}
    for name, expected in {
        "purpose": config.get("purpose"),
        "warmup_repeats": contract["warmups"],
        "measured_repeats": contract["repeats"],
        "requested_point_count": contract["counts"]["total"],
    }.items():
        if result_config.get(name) != expected:
            raise ValueError(
                f"benchmark config {name}={result_config.get(name)!r}, expected {expected!r}"
            )
    if contract["prewarm_keys"]:
        for name, expected in {
            "engine_prewarm_point_count": len(contract["prewarm_keys"]),
            "engine_prewarm_repeats": contract["prewarm_repeats"],
        }.items():
            if result_config.get(name) != expected:
                raise ValueError(
                    f"benchmark config {name}={result_config.get(name)!r}, "
                    f"expected {expected!r}"
                )
        prewarm = benchmark.get("engine_prewarm") or {}
        if [point_key(item) for item in prewarm.get("points") or []] != contract[
            "prewarm_keys"
        ]:
            raise ValueError("benchmark engine-prewarm points differ from config")
        expected_completed = len(contract["prewarm_keys"]) * contract["prewarm_repeats"]
        if int(prewarm.get("completed_observations", -1)) != expected_completed:
            raise ValueError("benchmark engine-prewarm completion mismatch")
    dp_rank = int(result_config.get("dp_rank", -1))
    if dp_rank < 0:
        raise ValueError("benchmark lacks a valid DP rank")
    requested = [point_key(item) for item in benchmark.get("requested_points") or []]
    if requested != contract["keys"]:
        raise ValueError("benchmark requested-point order differs from frozen config")
    cancelled_items = benchmark.get("cancelled_points") or []
    cancelled = set()
    for item in cancelled_items:
        key = point_key(item.get("point") or {})
        if key not in contract["key_set"] or key in cancelled:
            raise ValueError(f"invalid cancelled point: {item}")
        if not str(item.get("reason", "")).strip():
            raise ValueError(f"cancelled point lacks reason: {item}")
        cancelled.add(key)
    selected = contract["key_set"] - cancelled
    if result_config.get("selected_point_count") != len(selected):
        raise ValueError("selected-point count mismatch")
    if result_config.get("cancelled_point_count") != len(cancelled):
        raise ValueError("cancelled-point count mismatch")

    constraints = contract["constraints"]
    limits = benchmark.get("limits") or {}
    engine_envelope = contract["engine_envelope"]
    for name, expected in {
        "max_num_scheduled_tokens": engine_envelope["max_num_batched_tokens"],
        "max_num_running_reqs": engine_envelope["max_num_seqs"],
        "scheduler_block_size": constraints["scheduler_block_size"],
    }.items():
        if int(limits.get(name, -1)) != expected:
            raise ValueError(f"runtime limit {name} mismatch")
    actual_max_model_len = int(limits.get("max_model_len", -1))
    nominal_max_model_len = int(constraints["max_model_len"])
    if actual_max_model_len != nominal_max_model_len:
        if (
            not bool(config.get("allow_runtime_capacity_filter", True))
            or not 2 <= actual_max_model_len < nominal_max_model_len
        ):
            raise ValueError(
                f"runtime limit max_model_len={actual_max_model_len} is not a "
                f"valid capacity override of {nominal_max_model_len}"
            )
    available = int(limits.get("available_physical_blocks", 0))
    num_blocks = int(limits.get("num_gpu_blocks", 0))
    if not 0 < available <= num_blocks:
        raise ValueError("invalid runtime KV block capacity")
    scan = benchmark.get("capacity_scan") or {}
    if (
        int(scan.get("requested_point_count", -1))
        != capacity_contract["counts"]["total"]
    ):
        raise ValueError("capacity scan did not cover the capacity config")
    if (
        int(scan.get("eligible_point_count", -1))
        + int(scan.get("cancelled_point_count", -1))
        != capacity_contract["counts"]["total"]
    ):
        raise ValueError("capacity scan partition is incomplete")
    if int(scan.get("available_physical_blocks", -1)) != available:
        raise ValueError("capacity scan available-block mismatch")
    if not scan.get("kv_cache_groups"):
        raise ValueError("capacity scan lacks KV group layout")

    timing = benchmark.get("case_sweep_timing") or {}
    if (
        timing.get("scope") != "first_case_start_to_result_write"
        or timing.get("elapsed_clock") != "monotonic_ns"
    ):
        raise ValueError("invalid case sweep timing boundary")
    if float(timing.get("elapsed_seconds", 0.0)) <= 0:
        raise ValueError("case sweep elapsed time must be positive")

    seen = set()
    observation_count = 0
    wall_time_sum = 0.0
    allocation_count = 0
    for result in benchmark.get("results") or []:
        key = point_key(result.get("point") or {})
        if key not in selected or key in seen:
            raise ValueError(f"unexpected or duplicate measured point: {key}")
        seen.add(key)
        phase, batch, suffix, prefix = key
        if prefix + suffix >= actual_max_model_len:
            raise ValueError(
                f"measured point {key} exceeds runtime max_model_len="
                f"{actual_max_model_len}"
            )
        fpms = result.get("fpms") or []
        snapshots = result.get("scheduler_outputs") or []
        if len(fpms) != contract["repeats"] or len(snapshots) != contract["repeats"]:
            raise ValueError(f"measured repeat count mismatch for {key}")
        checks = result.get("allocation_checks") or []
        expected_checks = (
            contract["warmups"] + contract["repeats"] if phase == "decode" else 0
        )
        if len(checks) != expected_checks:
            raise ValueError(f"allocation-check count mismatch for {key}")
        for check in checks:
            if check.get("allocated_physical_blocks") != check.get(
                "predicted_physical_blocks"
            ):
                raise ValueError(f"decode allocation mismatch for {key}")
            allocation_count += 1
        times = []
        for fpm, snapshot in zip(fpms, snapshots, strict=True):
            if int(fpm.get("version", -1)) != 1:
                raise ValueError(f"unsupported Dynamo FPM version for {key}")
            wall_time = float(fpm.get("wall_time", 0.0))
            if not math.isfinite(wall_time) or wall_time <= 0:
                raise ValueError(f"invalid wall time for {key}")
            if int(fpm.get("dp_rank", -1)) != dp_rank:
                raise ValueError(f"FPM DP rank mismatch for {key}")
            scheduled = fpm.get("scheduled_requests") or {}
            expected = (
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
            )
            for name, expected_value in expected.items():
                if scheduled.get(name) != expected_value:
                    raise ValueError(f"FPM {name} mismatch for {key}")
            queued = fpm.get("queued_requests") or {}
            if any(
                isinstance(value, (int, float)) and value != 0
                for value in queued.values()
            ):
                raise ValueError(f"queued work contaminated {key}")
            expected_snapshot = {
                "scheduled_new_req_count": batch,
                "scheduled_cached_req_count": 0,
                "total_num_scheduled_tokens": batch * suffix,
            }
            if any(
                snapshot.get(name) != value for name, value in expected_snapshot.items()
            ):
                raise ValueError(f"SchedulerOutput cardinality mismatch for {key}")
            if (
                sorted((snapshot.get("num_scheduled_tokens") or {}).values())
                != [suffix] * batch
            ):
                raise ValueError(f"per-request scheduled-token mismatch for {key}")
            if snapshot.get("new_req_num_computed_tokens") != [prefix] * batch:
                raise ValueError(f"computed-token mismatch for {key}")
            times.append(wall_time)
            wall_time_sum += wall_time
            observation_count += 1
        mean = statistics.fmean(times)
        std = statistics.pstdev(times)
        expected_stats = {
            "count": len(times),
            "min_seconds": min(times),
            "median_seconds": statistics.median(times),
            "mean_seconds": mean,
            "max_seconds": max(times),
            "std_seconds": std,
            "cv_percent": 100.0 * std / mean,
        }
        stats = result.get("stats") or {}
        if any(
            not _close(stats.get(name), value) for name, value in expected_stats.items()
        ):
            raise ValueError(f"summary statistics mismatch for {key}")
    if seen != selected:
        raise ValueError(
            "measured and cancelled points do not partition requested points"
        )
    if observation_count != len(selected) * contract["repeats"]:
        raise ValueError("observation count mismatch")
    if int(timing.get("completed_measured_observations", -1)) != observation_count:
        raise ValueError("timing observation count mismatch")
    if not _close(timing.get("measured_forward_seconds_sum"), wall_time_sum):
        raise ValueError("timing forward-time sum mismatch")
    return {
        "dp_rank": dp_rank,
        "requested_points": len(contract["keys"]),
        "measured_points": len(selected),
        "cancelled_points": len(cancelled),
        "measured_observations": observation_count,
        "decode_allocation_checks": allocation_count,
        "available_physical_blocks": available,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("benchmark", type=Path, nargs="?")
    parser.add_argument("--capacity-config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.benchmark is None:
        verdict = validate_config(config)
        print(
            json.dumps({"status": "config_pass", "counts": verdict["counts"]}, indent=2)
        )
        return
    benchmark = json.loads(args.benchmark.read_text())
    capacity = json.loads((args.capacity_config or args.config).read_text())
    print(
        json.dumps(
            {
                "status": "benchmark_pass",
                **validate_benchmark(benchmark, config, capacity),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
