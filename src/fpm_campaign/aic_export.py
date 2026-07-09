from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from .analysis import graph_bucket
from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


BASE_FIELDS = ["framework", "version", "device", "op_name", "kernel_source"]
FIELDS = BASE_FIELDS + [
    "schema_version",
    "run_id",
    "candidate_id",
    "model",
    "phase",
    "weight_precision",
    "kv_cache_dtype",
    "tp_size",
    "pp_size",
    "attention_dp_size",
    "expert_parallel_enabled",
    "attention_backend",
    "batch_size",
    "global_batch_size",
    "isl",
    "step",
    "capture_bucket",
    "measured_repeats",
    "latency",
    "cv_percent",
    "rank_min_latency_ms",
    "rank_median_latency_ms",
    "rank_max_latency_ms",
    "rank_skew_pct",
    "timing_boundary",
]

SCHEDULED_FIELDS = [
    "num_prefill_requests",
    "sum_prefill_tokens",
    "var_prefill_length",
    "sum_prefill_kv_tokens",
    "num_decode_requests",
    "sum_decode_kv_tokens",
    "var_decode_kv_tokens",
]
QUEUED_FIELDS = [
    "num_prefill_requests",
    "sum_prefill_tokens",
    "var_prefill_length",
    "num_decode_requests",
    "sum_decode_kv_tokens",
    "var_decode_kv_tokens",
]


def attention_backend(
    model_id: str,
    phase: str,
    contracts: dict[str, Any],
    run_spec: dict[str, Any] | None = None,
) -> str:
    contract = contracts["models"][model_id]["attention"]
    if model_id == "glm52":
        variant = (run_spec or {}).get("backend_variant") or {}
        args = [str(value) for value in variant.get("runtime_args") or []]
        if phase == "prefill" and "--attention-config" in args:
            index = args.index("--attention-config")
            config = json.loads(args[index + 1])
            selected = config.get("mla_prefill_backend")
            if selected:
                return str(selected)
        if phase == "decode" and "--attention-backend" in args:
            return args[args.index("--attention-backend") + 1]
        return (
            contract["prefill_backend"]
            if phase == "prefill"
            else contract["decode_backend"]
        )
    if phase == "prefill":
        return "MINIMAX_M3_MSA_PREFILL"
    return "MINIMAX_M3_TRITON_SPLITK_DECODE"


def rows(
    root: Path, aggregate: dict[str, Any], run_spec: dict[str, Any]
) -> list[dict[str, Any]]:
    campaign = load_json(root / "config/campaign.json")
    contracts = load_json(root / "config/backend_contracts.json")
    topology = run_spec["topology"]
    model = run_spec["model"]
    model_id = model["model_id"]
    capture_sizes = [
        int(value)
        for value in campaign["runtime"]["piecewise_cudagraph"]["capture_sizes"]
    ]
    output = []
    for result in aggregate["results"]:
        point = result["point"]
        phase = point["point_type"]
        key = (
            phase,
            int(point["local_batch_size"]),
            int(point["suffix_length"]),
            int(point["prefix_length"]),
        )
        rank_medians = [
            1000.0 * float(value) for value in result["rank_median_seconds"].values()
        ]
        stats = result["topology_stats"]
        output.append(
            {
                "framework": "dynamo-vllm",
                "version": campaign["runtime"]["vllm_version"],
                "device": "NVIDIA-B200",
                "op_name": "fpm_forward_pass",
                "kernel_source": "dynamo-vllm-composite-forward",
                "schema_version": "fpm_forward_perf.v1",
                "run_id": aggregate["run_id"],
                "candidate_id": aggregate["candidate_id"],
                "model": model["served_model_name"],
                "phase": phase,
                "weight_precision": model["weight_precision"],
                "kv_cache_dtype": model["kv_cache_dtype"],
                "tp_size": int(topology["tensor_parallel_size"]),
                "pp_size": int(topology["pipeline_parallel_size"]),
                "attention_dp_size": int(topology["data_parallel_size"]),
                "expert_parallel_enabled": bool(topology["expert_parallel_enabled"]),
                "attention_backend": attention_backend(
                    model_id, phase, contracts, run_spec
                ),
                "batch_size": int(point["local_batch_size"]),
                "global_batch_size": int(point["global_batch_size"]),
                "isl": int(point["suffix_length"] if phase == "prefill" else 1),
                "step": int(point["prefix_length"] if phase == "decode" else 0),
                "capture_bucket": graph_bucket(key, capture_sizes),
                "measured_repeats": int(stats["count"]),
                "latency": 1000.0 * float(stats["median_seconds"]),
                "cv_percent": float(stats["cv_percent"]),
                "rank_min_latency_ms": min(rank_medians),
                "rank_median_latency_ms": statistics.median(rank_medians),
                "rank_max_latency_ms": max(rank_medians),
                "rank_skew_pct": float(result["rank_median_skew_pct"]),
                "timing_boundary": "dynamo_scheduler_schedule_to_update_from_output_engine_wall_time",
            }
        )
    return output


def validate_rows(values: list[dict[str, Any]]) -> None:
    if not values:
        raise ValueError("AIC export has no rows")
    for index, row in enumerate(values):
        if list(row) != FIELDS:
            raise ValueError(f"field order/schema mismatch at row {index}")
        if row["phase"] not in {"prefill", "decode"} or float(row["latency"]) <= 0:
            raise ValueError(f"invalid row {index}")
        if int(row["global_batch_size"]) != int(row["batch_size"]) * int(
            row["attention_dp_size"]
        ):
            raise ValueError(f"global/local batch mismatch at row {index}")


def _scheduled(point: dict[str, Any]) -> dict[str, int | float]:
    phase = point["point_type"]
    batch = int(point["local_batch_size"])
    suffix = int(point["suffix_length"])
    prefix = int(point["prefix_length"])
    if phase == "prefill":
        return {
            "num_prefill_requests": batch,
            "sum_prefill_tokens": batch * suffix,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
            "var_decode_kv_tokens": 0.0,
        }
    if phase == "decode":
        return {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": batch,
            "sum_decode_kv_tokens": batch * prefix,
            "var_decode_kv_tokens": 0.0,
        }
    raise ValueError(f"unsupported phase: {phase}")


def tuning_iterations(aggregate: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Build the exact nested shape consumed by AIC ``tune_with_fpms``.

    Aggregate artifacts retain every measured wall time by DP rank and repeat.
    The pure prefill/decode scheduler cardinalities were already validated at
    extraction, so reconstructing the seven Dynamo FPM v1 scheduled fields is
    deterministic and also works after a CV merge.
    """

    output: list[list[dict[str, Any]]] = []
    counter = 0
    expected_ranks = set(range(int(aggregate["topology"]["data_parallel_size"])))
    for result in aggregate["results"]:
        rank_times = {
            int(rank): [float(value) for value in values]
            for rank, values in result["rank_wall_times_seconds"].items()
        }
        if set(rank_times) != expected_ranks:
            raise ValueError(
                f"AIC export DP-rank coverage mismatch: {sorted(rank_times)}"
            )
        lengths = {len(values) for values in rank_times.values()}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) < 1:
            raise ValueError("AIC export rank repeat counts differ or are empty")
        scheduled = _scheduled(result["point"])
        for repeat in range(next(iter(lengths))):
            iteration = []
            for rank in sorted(rank_times):
                wall_time = rank_times[rank][repeat]
                if wall_time <= 0:
                    raise ValueError("AIC tuning wall_time must be positive seconds")
                iteration.append(
                    {
                        "version": 1,
                        "worker_id": f"{aggregate['run_id']}:dp{rank}",
                        "dp_rank": rank,
                        "counter_id": counter,
                        "wall_time": wall_time,
                        "scheduled_requests": dict(scheduled),
                        "queued_requests": {
                            name: 0.0 if name.startswith("var_") else 0
                            for name in QUEUED_FIELDS
                        },
                    }
                )
            output.append(iteration)
            counter += 1
    return output


def validate_tuning_iterations(values: list[list[dict[str, Any]]]) -> None:
    if not values:
        raise ValueError("AIC tuning export has no iterations")
    rank_count = len(values[0])
    for iteration_index, iteration in enumerate(values):
        if len(iteration) != rank_count or not iteration:
            raise ValueError(f"AIC iteration rank count changed at {iteration_index}")
        if {int(item["dp_rank"]) for item in iteration} != set(range(rank_count)):
            raise ValueError(
                f"AIC iteration rank IDs are incomplete at {iteration_index}"
            )
        for item in iteration:
            if set(item) != {
                "version",
                "worker_id",
                "dp_rank",
                "counter_id",
                "wall_time",
                "scheduled_requests",
                "queued_requests",
            }:
                raise ValueError("AIC FPM v1 top-level field mismatch")
            if item["version"] != 1 or float(item["wall_time"]) <= 0:
                raise ValueError("invalid AIC FPM version or wall time")
            if list(item["scheduled_requests"]) != SCHEDULED_FIELDS:
                raise ValueError("AIC scheduled-request field order/schema mismatch")
            if list(item["queued_requests"]) != QUEUED_FIELDS:
                raise ValueError("AIC queued-request field order/schema mismatch")
            scheduled = item["scheduled_requests"]
            if not (
                scheduled["sum_prefill_tokens"] or scheduled["num_decode_requests"]
            ):
                raise ValueError("AIC tuning iteration contains no scheduled work")


def engine_config(campaign: dict[str, Any], run_spec: dict[str, Any]) -> dict[str, Any]:
    topology = run_spec["topology"]
    model = run_spec["model"]
    tp = int(topology["tensor_parallel_size"])
    dp = int(topology["data_parallel_size"])
    ep_enabled = bool(topology["expert_parallel_enabled"])
    precision = str(model["weight_precision"]).upper()
    weight_dtype = "nvfp4" if precision == "NVFP4" else "bfloat16"
    kv_dtype = (
        "fp8" if str(model["kv_cache_dtype"]).lower().startswith("fp8") else "bfloat16"
    )
    return {
        "schema_version": 1,
        "model_name": model["served_model_name"],
        "system_name": "b200_sxm",
        "systems_path": None,
        "backend": "vllm",
        "backend_version": campaign["runtime"]["vllm_version"],
        "kv_block_size": int(run_spec["runtime"]["block_size"]),
        "tp_size": tp,
        "pp_size": int(topology["pipeline_parallel_size"]),
        "attention_dp_size": dp,
        "moe_tp_size": 1 if ep_enabled else tp,
        "moe_ep_size": tp * dp if ep_enabled else 1,
        "weight_dtype": weight_dtype,
        "moe_dtype": weight_dtype,
        "activation_dtype": "bfloat16",
        "kv_cache_dtype": kv_dtype,
        "extra": {
            "campaign_id": campaign["campaign_id"],
            "checkpoint_architecture": model["architecture"],
        },
    }


def forward_pass_options(
    campaign: dict[str, Any], iteration_count: int
) -> dict[str, Any]:
    return {
        # AIC defaults to retaining 64 observations per workload kind. Offline
        # campaign exports explicitly retain the complete measured set.
        "max_observations": max(64, int(iteration_count)),
        "min_observations": 5,
        "bucket_count": 16,
        "max_num_tokens": int(campaign["runtime"]["max_fresh_tokens_per_forward"]),
        "max_batch_size": int(campaign["runtime"]["max_batch_size"]),
        "max_kv_tokens": int(campaign["runtime"]["max_total_logical_tokens"]),
    }


def export(
    root: Path, aggregate_path: Path, run_spec_path: Path, output_dir: Path
) -> dict[str, Any]:
    aggregate = load_json(aggregate_path)
    run_spec = load_json(run_spec_path)
    campaign = load_json(root / "config/campaign.json")
    values = rows(root, aggregate, run_spec)
    validate_rows(values)
    iterations = tuning_iterations(aggregate)
    validate_tuning_iterations(iterations)
    aic_config = engine_config(campaign, run_spec)
    options = forward_pass_options(campaign, len(iterations))
    output_dir.mkdir(parents=True, exist_ok=True)

    iterations_path = output_dir / "aic_fpm_tuning_iterations.json"
    iterations_jsonl_path = output_dir / "aic_fpm_tuning_iterations.jsonl"
    engine_config_path = output_dir / "aic_engine_config.json"
    options_path = output_dir / "aic_forward_pass_options.json"
    iterations_path.write_text(json.dumps(iterations, indent=2) + "\n")
    iterations_jsonl_path.write_text(
        "".join(
            json.dumps(iteration, separators=(",", ":")) + "\n"
            for iteration in iterations
        )
    )
    write_json(engine_config_path, aic_config)
    write_json(options_path, options)
    if (
        load_json(engine_config_path) != aic_config
        or load_json(options_path) != options
    ):
        raise ValueError("AIC config/options JSON roundtrip mismatch")
    if json.loads(iterations_path.read_text()) != iterations:
        raise ValueError("AIC tuning JSON roundtrip mismatch")
    if [
        json.loads(line) for line in iterations_jsonl_path.read_text().splitlines()
    ] != iterations:
        raise ValueError("AIC tuning JSONL roundtrip mismatch")

    # Flat files are analytical companions only. AIC's current FPM reader does
    # not consume them directly.
    jsonl_path = output_dir / "fpm_forward_perf.jsonl"
    txt_path = output_dir / "fpm_forward_perf.txt"
    jsonl_path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in values)
    )
    with txt_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(values)
    output_paths = [
        iterations_path,
        iterations_jsonl_path,
        engine_config_path,
        options_path,
        jsonl_path,
        txt_path,
    ]
    parquet_status = "unavailable_pyarrow_not_installed"
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        pass
    else:
        parquet_path = output_dir / "fpm_forward_perf.parquet"
        table = pa.Table.from_pylist(values)
        temporary = parquet_path.with_suffix(".parquet.tmp")
        pq.write_table(table, temporary, compression="zstd")
        temporary.replace(parquet_path)
        roundtrip = pq.read_table(parquet_path).to_pylist()
        if len(roundtrip) != len(values):
            raise ValueError("Parquet roundtrip row count mismatch")
        key_fields = [
            "run_id",
            "candidate_id",
            "phase",
            "batch_size",
            "isl",
            "step",
            "latency",
        ]
        for expected, actual in zip(values, roundtrip, strict=True):
            if any(actual[name] != expected[name] for name in key_fields):
                raise ValueError("Parquet roundtrip key mismatch")
        output_paths.append(parquet_path)
        parquet_status = "passed"
    contract_path = root / "config/aic_fpm_contract.json"
    manifest = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "promotion_status": "draft_until_both_models_have_capability_and_accuracy_pass",
        "aic_direct_input": {
            "consumer": "RustForwardPassPerfModel.tune_with_fpms",
            "iteration_count": len(iterations),
            "attention_dp_rank_count": len(iterations[0]),
            "fpm_schema_version": 1,
            "wall_time_unit": "seconds",
            "construction": "scheduled fields reconstructed exactly from validated uniform explicit cases; per-rank wall_time retained; worker_id and counter_id are deterministic synthetic metadata",
            "json": iterations_path.name,
            "jsonl": iterations_jsonl_path.name,
        },
        "analytical_companion": {
            "row_count": len(values),
            "direct_aic_tuning_input": False,
            "parquet_status": parquet_status,
        },
        "aic_contract": {
            "path": str(contract_path.relative_to(root)),
            "sha256": sha256_path(contract_path),
            "aiconfigurator_commit": load_json(contract_path)["aiconfigurator_commit"],
        },
        "source": {
            "aggregate": sha256_path(aggregate_path),
            "run_spec": sha256_path(run_spec_path),
        },
        "outputs": {
            path.name: {"sha256": sha256_path(path), "bytes": path.stat().st_size}
            for path in output_paths
        },
        "roundtrip": {
            "aic_json": "passed",
            "aic_jsonl": "passed",
            "parquet": parquet_status,
        },
    }
    write_json(output_dir / "export-manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            export(args.root, args.aggregate, args.run_spec, args.output_dir), indent=2
        )
    )


if __name__ == "__main__":
    main()
