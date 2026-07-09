from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

from .util import CAMPAIGN_ROOT, load_json, sha256_path, utc_now, write_json


def _present_marker(
    text: str, value: str, aliases: list[str] | None = None
) -> dict[str, Any]:
    alternatives = [value, *(aliases or [])]
    observed = {
        marker: text.count(marker) for marker in alternatives if text.count(marker) > 0
    }
    count = sum(observed.values())
    return {
        "kind": "required_log_marker",
        "marker": value,
        "accepted_aliases": list(aliases or []),
        "observed": observed,
        "count": count,
        "pass": count > 0,
    }


def _present_any_marker(
    text: str,
    *,
    axis: str,
    markers: list[str],
    marker_aliases: dict[str, list[str]],
) -> dict[str, Any]:
    """Require one observed backend selected by an ``auto`` runtime policy.

    ``baseline_auto`` intentionally delegates backend selection to vLLM.  The
    selected backend can therefore differ with topology or KV dtype.  Requiring
    one configured backend marker proves that auto selection happened without
    incorrectly requiring one particular backend.
    """

    accepted: list[str] = []
    for marker in markers:
        accepted.extend([marker, *(marker_aliases.get(marker) or [])])
    accepted = list(dict.fromkeys(accepted))
    observed = {
        marker: text.count(marker) for marker in accepted if text.count(marker) > 0
    }
    count = sum(observed.values())
    return {
        "kind": "required_log_marker_one_of",
        "axis": axis,
        "markers": markers,
        "accepted_markers_and_aliases": accepted,
        "observed": observed,
        "count": count,
        "pass": count > 0,
    }


def _auto_attention_marker_checks(
    root: Path,
    text: str,
    phases: list[str],
    marker_aliases: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Build phase-specific auto-backend checks from the variant registry."""

    variants = load_json(root / "config/backend_variants.json")["variants"]
    axis_by_phase = {
        "prefill": "prefill_attention",
        "decode": "decode_attention",
    }
    checks: list[dict[str, Any]] = []
    for phase in phases:
        axis = axis_by_phase[phase]
        markers = list(
            dict.fromkeys(
                marker
                for variant in variants
                if variant.get("axis") == axis
                and variant.get("static_status", "eligible_for_runtime_probe")
                == "eligible_for_runtime_probe"
                for marker in variant.get("expected_markers") or []
            )
        )
        if not markers:
            raise ValueError(f"no eligible backend markers registered for {axis}")
        checks.append(
            _present_any_marker(
                text,
                axis=axis,
                markers=markers,
                marker_aliases=marker_aliases,
            )
        )
    return checks


def _absent_marker(text: str, value: str) -> dict[str, Any]:
    count = text.count(value)
    return {
        "kind": "forbidden_log_marker",
        "marker": value,
        "count": count,
        "pass": count == 0,
    }


def _parallel_mode(topology: dict[str, Any]) -> str:
    if int(topology.get("pipeline_parallel_size", 1)) > 1:
        return "PP"
    if int(topology.get("data_parallel_size", 1)) > 1:
        return "DEP" if topology.get("expert_parallel_enabled") else "DP"
    if int(topology.get("tensor_parallel_size", 1)) > 1:
        return "TEP" if topology.get("expert_parallel_enabled") else "TP-only"
    return "single-GPU"


def _enum_name(value: Any) -> Any:
    if isinstance(value, str) and "." in value:
        return value.rsplit(".", 1)[-1]
    return value


def _requested_values(runtime_args: list[Any]) -> dict[str, Any]:
    """Translate the variant CLI into the resolved EngineArgs fields we audit."""

    values: dict[str, Any] = {}
    index = 0
    args = [str(value) for value in runtime_args]
    while index < len(args):
        flag = args[index]
        if flag == "--disable-custom-all-reduce":
            values["disable_custom_all_reduce"] = True
            index += 1
            continue
        if index + 1 >= len(args):
            raise ValueError(f"backend runtime argument has no value: {flag}")
        value = args[index + 1]
        if flag == "--attention-config":
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError("--attention-config must resolve to an object")
            values["attention_config"] = parsed
        elif flag == "--attention-backend":
            values["attention_backend"] = value
        elif flag == "--moe-backend":
            values["moe_backend"] = value
        elif flag == "--all2all-backend":
            values["all2all_backend"] = value
        else:
            raise ValueError(f"unhandled backend runtime argument: {flag}")
        index += 2
    return values


def _compare_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, str):
        if isinstance(actual, str) and actual.lower() == expected.lower():
            return True
        return str(_enum_name(actual)).lower() == expected.lower()
    return actual == expected


def _resolved_config_check(
    path: Path,
    run_spec: dict[str, Any],
    campaign: dict[str, Any],
) -> dict[str, Any]:
    payload = load_json(path)
    config = payload.get("config") or {}
    engine = config.get("engine_args") or {}
    topology = run_spec["topology"]
    runtime = run_spec["runtime"]
    variant = run_spec["backend_variant"]
    expected_variant = _requested_values(variant.get("runtime_args") or [])
    comparisons: list[dict[str, Any]] = []

    def compare(name: str, actual: Any, expected: Any) -> None:
        comparisons.append(
            {
                "field": name,
                "actual": actual,
                "expected": expected,
                "pass": _compare_value(actual, expected),
            }
        )

    compare(
        "vllm_version", payload.get("vllm_version"), campaign["runtime"]["vllm_version"]
    )
    compare("model", engine.get("model"), run_spec["model"]["model_path"])
    compare(
        "tensor_parallel_size",
        engine.get("tensor_parallel_size"),
        topology["tensor_parallel_size"],
    )
    compare(
        "pipeline_parallel_size",
        engine.get("pipeline_parallel_size"),
        topology["pipeline_parallel_size"],
    )
    compare(
        "data_parallel_size",
        engine.get("data_parallel_size"),
        topology["data_parallel_size"],
    )
    compare(
        "enable_expert_parallel",
        engine.get("enable_expert_parallel"),
        topology["expert_parallel_enabled"],
    )
    compare(
        "kv_cache_dtype",
        engine.get("kv_cache_dtype"),
        run_spec["model"]["kv_cache_dtype"],
    )
    compare("block_size", engine.get("block_size"), runtime["block_size"])
    compare("max_model_len", engine.get("max_model_len"), runtime["max_model_len"])
    compilation = engine.get("compilation_config") or {}
    compare(
        "cudagraph_mode", compilation.get("cudagraph_mode"), runtime["cudagraph_mode"]
    )
    compare(
        "max_cudagraph_capture_size",
        compilation.get("max_cudagraph_capture_size"),
        runtime["max_cudagraph_capture_size"],
    )

    attention_config = engine.get("attention_config") or {}
    for key, expected in (expected_variant.get("attention_config") or {}).items():
        compare(f"attention_config.{key}", attention_config.get(key), expected)
    if "attention_backend" in expected_variant:
        compare(
            "attention_backend",
            engine.get("attention_backend"),
            expected_variant["attention_backend"],
        )
    if "moe_backend" in expected_variant:
        compare(
            "moe_backend", engine.get("moe_backend"), expected_variant["moe_backend"]
        )
        kernel_config = engine.get("kernel_config") or {}
        # vLLM keeps KernelConfig.moe_backend at ``auto`` even when the public
        # EngineArgs ``--moe-backend`` field is explicit.  The selector then
        # consumes EngineArgs and logs the concrete backend.  Requiring both
        # fields to equal the CLI value incorrectly rejects a run whose public
        # resolved config and positive runtime marker agree.  Retain the
        # internal field as a diagnostic without making it a second gate.
        comparisons.append(
            {
                "field": "kernel_config.moe_backend",
                "actual": kernel_config.get("moe_backend"),
                "expected": "diagnostic_only; public EngineArgs plus runtime marker are authoritative",
                "pass": True,
                "enforced": False,
            }
        )
    if "all2all_backend" in expected_variant:
        # This catches vLLM validators that rewrite a removed backend before
        # model construction, which is exactly the silent fallback we forbid.
        compare(
            "all2all_backend",
            engine.get("all2all_backend"),
            expected_variant["all2all_backend"],
        )
    if "disable_custom_all_reduce" in expected_variant:
        compare(
            "disable_custom_all_reduce",
            engine.get("disable_custom_all_reduce"),
            expected_variant["disable_custom_all_reduce"],
        )

    gpu_names = sorted(
        {
            str(item.get("name"))
            for item in (payload.get("gpu_info") or {}).get("gpus") or []
            if item.get("name")
        }
    )
    comparisons.append(
        {
            "field": "gpu_product",
            "actual": gpu_names,
            "expected": ["NVIDIA B200"],
            "pass": gpu_names == ["NVIDIA B200"],
        }
    )
    return {
        "path": str(path),
        "sha256": sha256_path(path),
        "pass": all(item["pass"] for item in comparisons),
        "comparisons": comparisons,
        "selected": {
            "attention_backend": _enum_name(engine.get("attention_backend")),
            "attention_config": {
                "mla_prefill_backend": _enum_name(
                    attention_config.get("mla_prefill_backend")
                ),
                "flash_attn_version": attention_config.get("flash_attn_version"),
            },
            "moe_backend": _enum_name(engine.get("moe_backend")),
            "kernel_moe_backend": _enum_name(
                (engine.get("kernel_config") or {}).get("moe_backend")
            ),
            "all2all_backend": engine.get("all2all_backend"),
            "disable_custom_all_reduce": engine.get("disable_custom_all_reduce"),
            "cudagraph_mode": compilation.get("cudagraph_mode"),
        },
    }


def extract_runtime_evidence(
    text: str,
    model_id: str,
    model_contract: dict[str, Any],
    run_spec: dict[str, Any],
    resolved_checks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract selections without claiming component-level timing accuracy."""

    model = run_spec.get("model") or {}
    topology = run_spec.get("topology") or {}
    runtime = run_spec.get("runtime") or {}
    baseline = model_contract.get("baseline") or {}
    prefill = sorted(set(re.findall(r"Using ([A-Z0-9_]+) MLA prefill backend", text)))
    decode = sorted(set(re.findall(r"Using ([A-Z0-9_]+) attention backend", text)))
    moe_matches = re.findall(r"Using '([A-Z0-9_]+)' (NvFp4|Fp8|FP8) MoE backend", text)
    moe = sorted({backend for backend, _ in moe_matches})
    moe_precisions = sorted({precision for _, precision in moe_matches})

    group_observations: dict[str, list[list[str]]] = {}
    collective_pattern = re.compile(
        r"Using (\[[^\]\n]+\]) all-reduce backends "
        r"\(in dispatch order\) for group '([a-z]+):"
    )
    for match in collective_pattern.finditer(text):
        try:
            dispatch = ast.literal_eval(match.group(1))
        except (SyntaxError, ValueError):
            continue
        if not (
            isinstance(dispatch, list)
            and dispatch
            and all(isinstance(value, str) for value in dispatch)
        ):
            continue
        observations = group_observations.setdefault(match.group(2), [])
        if dispatch not in observations:
            observations.append(dispatch)
    group_dispatch = {
        group: values[0] if len(values) == 1 else {"inconsistent_observations": values}
        for group, values in sorted(group_observations.items())
    }
    nccl_versions = sorted(set(re.findall(r"NCCL version ([^\s]+)", text)))
    selected = (resolved_checks or [{}])[0].get("selected") or {}
    return {
        "schema_version": 2,
        "configuration": {
            "architecture": model.get(
                "architecture", model_contract.get("architecture", "unknown")
            ),
            "parallel_mode": _parallel_mode(topology),
            "topology": topology,
            "precision": {
                "weights": model.get("weight_precision", "unknown"),
                "kv_cache": model.get("kv_cache_dtype", "unknown"),
                "moe": model.get("weight_precision", "unknown"),
                "activations": "not_separately_recorded",
            },
            "block_size": runtime.get(
                "block_size", baseline.get("block_size", "unknown")
            ),
            "cudagraph_mode": runtime.get("cudagraph_mode", "unknown"),
            "max_cudagraph_capture_size": runtime.get(
                "max_cudagraph_capture_size", "unknown"
            ),
            "resolved_config_files": len(resolved_checks or []),
        },
        "backends": {
            "attention": {
                "prefill": {
                    "backend": prefill[0]
                    if len(prefill) == 1
                    else prefill or "not_observed",
                    "implementation": (
                        "FA2"
                        if prefill == ["FLASH_ATTN"]
                        and "defaulting to FA version 2" in text
                        else selected.get("attention_config", {}).get(
                            "flash_attn_version"
                        )
                    ),
                    "source": "runtime_log_marker",
                },
                "decode": {
                    "backend": decode[0]
                    if len(decode) == 1
                    else decode or "not_observed",
                    "source": "runtime_log_marker",
                },
            },
            "moe": {
                "backend": moe[0] if len(moe) == 1 else moe or "not_observed",
                "precision": moe_precisions or model.get("weight_precision", "unknown"),
                "source": "runtime_log_marker",
            },
            "communication": {
                "configured_all2all_backend": selected.get("all2all_backend"),
                "disable_custom_all_reduce": selected.get("disable_custom_all_reduce"),
                "library": "NCCL" if nccl_versions else "not_observed",
                "versions": nccl_versions,
                "group_dispatch_order": group_dispatch,
                "dispatch_semantics": "ordered vLLM dispatch list; not one-kernel proof",
            },
        },
        "validation_scope": {
            "level": "integrated_FPM_forward_plus_resolved_config_plus_runtime_log_markers",
            "isolated_backend_microbenchmark": False,
            "profiler_kernel_boundary_verified": False,
        },
    }


def evaluate(
    root: Path,
    aggregate_path: Path,
    logs_dir: Path,
    run_spec_path: Path,
    resolved_config_dir: Path,
) -> dict[str, Any]:
    aggregate = load_json(aggregate_path)
    run_spec = load_json(run_spec_path)
    contracts_path = root / "config/backend_contracts.json"
    contracts = load_json(contracts_path)
    campaign = load_json(root / "config/campaign.json")
    model_id = run_spec["model"]["model_id"]
    model_contract = (contracts.get("models") or {}).get(model_id)
    contract_model_id = model_id
    if model_contract is None:
        model_config = load_json(root / f"config/models/{model_id}.json")
        contract_model_id = model_config.get("aic_case_source_model_id", model_id)
        model_contract = (contracts.get("models") or {}).get(contract_model_id)
    if model_contract is None:
        raise ValueError(
            f"no backend contract for {model_id} or source {contract_model_id}"
        )
    logs = sorted(logs_dir.glob("*.log"))
    if not logs:
        raise ValueError("capability evaluation requires captured Pod logs")
    text = "\n".join(path.read_text(errors="replace") for path in logs)
    variant = run_spec.get("backend_variant") or {}
    if variant.get("static_status") != "eligible_for_runtime_probe":
        raise ValueError(
            "statically blocked backend variant cannot pass a runtime gate"
        )

    measured_keys = {
        (
            result["point"]["point_type"],
            int(result["point"]["local_batch_size"]),
            int(result["point"]["suffix_length"]),
            int(result["point"]["prefix_length"]),
        )
        for result in aggregate.get("results") or []
    }
    cancelled_keys = {
        (str(item[0]), int(item[1]), int(item[2]), int(item[3]))
        for item in aggregate.get("cancelled_points") or []
    }
    requested_keys = measured_keys | cancelled_keys
    active_phases = sorted({key[0] for key in requested_keys})
    if not active_phases:
        raise ValueError("capability evaluation requires requested points")

    marker_aliases = contracts.get("marker_aliases") or {}
    if variant.get("id") == "baseline_auto":
        marker_checks = _auto_attention_marker_checks(
            root, text, active_phases, marker_aliases
        )
    else:
        marker_checks = [
            _present_marker(text, value, marker_aliases.get(value) or [])
            for value in variant.get("expected_markers") or []
        ]
    marker_checks.extend(
        _absent_marker(text, value) for value in variant.get("forbidden_markers") or []
    )
    topology = run_spec["topology"]
    if int(topology["tensor_parallel_size"]) > 1:
        marker_checks.append(
            _present_marker(
                text, "all-reduce backends (in dispatch order) for group 'tp:"
            )
        )
    if int(topology["data_parallel_size"]) > 1:
        marker_checks.append(
            _present_marker(
                text, "all-reduce backends (in dispatch order) for group 'dp:"
            )
        )
    if topology["expert_parallel_enabled"]:
        marker_checks.extend(
            [
                _present_marker(text, "Expert parallelism is enabled."),
                _present_marker(
                    text, "all-reduce backends (in dispatch order) for group 'ep:"
                ),
            ]
        )

    resolved_paths = sorted(resolved_config_dir.glob("resolved-config-node*.json"))
    expected_resolved = int(topology["nodes"])
    resolved_checks = [
        _resolved_config_check(path, run_spec, campaign) for path in resolved_paths
    ]
    resolved_gate = {
        "name": "resolved_runtime_configuration",
        "expected_file_count": expected_resolved,
        "observed_file_count": len(resolved_paths),
        "files": resolved_checks,
        "pass": len(resolved_paths) == expected_resolved
        and all(item["pass"] for item in resolved_checks),
    }

    fpm_check = {
        "name": "validated_nonempty_fpm_forwards",
        "measured_point_count": int(aggregate["measured_point_count"]),
        "pass": int(aggregate["measured_point_count"]) > 0,
    }
    measured_by_phase = {
        phase: sum(key[0] == phase for key in measured_keys) for phase in active_phases
    }
    mandatory_anchors = {
        phase: min(
            (key for key in requested_keys if key[0] == phase),
            key=lambda key: (key[1], key[2] + key[3], key[2], key[3]),
        )
        for phase in active_phases
    }
    capacity_check = {
        "name": "probe_runtime_capacity_partition",
        "cancelled_point_count": len(aggregate.get("cancelled_points") or []),
        "measured_by_phase": measured_by_phase,
        "minimum_measured_per_phase": 2,
        "mandatory_anchor_pass": {
            phase: key in measured_keys for phase, key in mandatory_anchors.items()
        },
    }
    capacity_check["pass"] = all(
        value >= 2 for value in measured_by_phase.values()
    ) and all(capacity_check["mandatory_anchor_pass"].values())
    all_pass = (
        bool(marker_checks)
        and all(item["pass"] for item in marker_checks)
        and resolved_gate["pass"]
        and fpm_check["pass"]
        and capacity_check["pass"]
    )
    runtime_evidence = extract_runtime_evidence(
        text, model_id, model_contract, run_spec, resolved_checks
    )
    return {
        "schema_version": 2,
        "generated_at": utc_now(),
        "status": "passed" if all_pass else "failed",
        "run_id": run_spec["run_id"],
        "candidate_id": run_spec["candidate_id"],
        "model_id": model_id,
        "backend_variant": variant,
        "backend_contract_sha256": sha256_path(contracts_path),
        "backend_contract_model_id": contract_model_id,
        "source_log_sha256": {path.name: sha256_path(path) for path in logs},
        "marker_checks": marker_checks,
        "resolved_config_gate": resolved_gate,
        "fpm_check": fpm_check,
        "runtime_capacity_check": capacity_check,
        "outcome": (
            "passed_with_runtime_capacity_cancellations"
            if all_pass and capacity_check["cancelled_point_count"]
            else (
                "passed_without_runtime_capacity_cancellations"
                if all_pass
                else "failed"
            )
        ),
        "runtime_evidence": runtime_evidence,
        "resolved_semantics": {
            "contract": contracts,
            "variant": variant,
        },
        "limitations": [
            "FPM validates the composite forward but does not isolate attention, MoE, or communication latency.",
            "Resolved EngineArgs and positive log markers prove selection, not numerical equivalence.",
            "Representative Nsight/NVTX evidence remains required before a kernel-boundary claim.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--logs-dir", type=Path, required=True)
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--resolved-config-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        args.root,
        args.aggregate,
        args.logs_dir,
        args.run_spec,
        args.resolved_config_dir,
    )
    write_json(args.output, result)
    print(
        json.dumps({"status": result["status"], "output": str(args.output)}, indent=2)
    )
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
