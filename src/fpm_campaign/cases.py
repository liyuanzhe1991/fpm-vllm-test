from __future__ import annotations

from typing import Any, Iterable


PointKey = tuple[str, int, int, int]


def point_key(point: dict[str, Any]) -> PointKey:
    return (
        str(point["point_type"]),
        int(point["batch_size"]),
        int(point["suffix_length"]),
        int(point["prefix_length"]),
    )


def fpm_point(phase: str, batch: int, length: int) -> dict[str, Any]:
    if phase == "prefill":
        return {
            "point_type": "prefill",
            "batch_size": int(batch),
            "suffix_length": int(length),
            "prefix_length": 0,
        }
    if phase == "decode":
        return {
            "point_type": "decode",
            "batch_size": int(batch),
            "suffix_length": 1,
            "prefix_length": int(length),
        }
    raise ValueError(f"unsupported phase: {phase}")


def counts(shapes: Iterable[dict[str, Any]]) -> dict[str, int]:
    materialized = list(shapes)
    prefill = sum(point_key(item)[0] == "prefill" for item in materialized)
    decode = sum(point_key(item)[0] == "decode" for item in materialized)
    return {"prefill": prefill, "decode": decode, "total": len(materialized)}


def runtime_constraints(
    campaign: dict[str, Any], model: dict[str, Any] | None = None
) -> dict[str, int]:
    runtime = campaign["runtime"]
    max_model_len = int(
        model.get("runtime_max_model_len", runtime["max_model_len"])
        if model
        else runtime["max_model_len"]
    )
    max_decode_prefix = int(
        model.get(
            "runtime_max_decode_prefix_length",
            min(runtime["max_decode_prefix_length"], max_model_len - 2),
        )
        if model
        else runtime["max_decode_prefix_length"]
    )
    return {
        "max_batch_size": int(runtime["max_batch_size"]),
        "max_fresh_tokens_per_forward": int(runtime["max_fresh_tokens_per_forward"]),
        "max_total_logical_tokens": int(runtime["max_total_logical_tokens"]),
        "max_model_len": max_model_len,
        "max_decode_prefix_length": max_decode_prefix,
        "scheduler_block_size": int(
            model.get("runtime_block_size", runtime["scheduler_block_size"])
            if model
            else runtime["scheduler_block_size"]
        ),
    }


def legal_key(key: PointKey, constraints: dict[str, int]) -> tuple[bool, str | None]:
    phase, batch, suffix, prefix = key
    if phase not in {"prefill", "decode"}:
        return False, "unsupported_phase"
    if batch < 1 or suffix < 1 or prefix < 0:
        return False, "non_positive_coordinate"
    if batch > constraints["max_batch_size"]:
        return False, "batch_exceeds_runtime_limit"
    if batch * suffix > constraints["max_fresh_tokens_per_forward"]:
        return False, "fresh_tokens_exceed_runtime_limit"
    if prefix + suffix >= constraints["max_model_len"]:
        return False, "no_output_slot_under_max_model_len"
    if phase == "prefill" and prefix != 0:
        return False, "prefill_requires_zero_prefix"
    if phase == "decode" and (suffix != 1 or prefix < 1):
        return False, "decode_requires_s1_and_positive_prefix"
    logical = batch * (suffix if phase == "prefill" else prefix)
    if logical > constraints["max_total_logical_tokens"]:
        return False, "logical_tokens_exceed_runtime_limit"
    return True, None


def required_capture_sizes(
    shapes: Iterable[dict[str, Any]], base: Iterable[int]
) -> list[int]:
    values = {int(value) for value in base if int(value) > 0}
    for shape in shapes:
        phase, batch, suffix, _ = point_key(shape)
        values.add(batch * suffix if phase == "prefill" else batch)
    return sorted(values)
