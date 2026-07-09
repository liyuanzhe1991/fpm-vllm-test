from __future__ import annotations

import copy
from typing import Any, Iterable

from .cases import point_key
from .validation import validate_config


def select_prefill_boundary_prewarm(
    shapes: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Select one label-free AIC boundary point for Engine prewarming.

    Runtime workspaces can be allocated lazily and retained across forwards.
    Prewarming one maximum-fresh-token point before the measured sweep makes
    that allocation happen before smaller shape-specific caches fragment the
    remaining memory.  The tie break uses the largest batch and then sequence
    length; it depends only on case geometry, never measured latency.
    """

    materialized = [copy.deepcopy(shape) for shape in shapes]
    if not materialized:
        raise ValueError("cannot select prewarm point from an empty domain")
    if any(point_key(shape)[0] != "prefill" for shape in materialized):
        raise ValueError("prefill prewarm domain contains another phase")
    return max(
        materialized,
        key=lambda shape: (
            int(shape["batch_size"]) * int(shape["suffix_length"]),
            int(shape["batch_size"]),
            int(shape["suffix_length"]),
        ),
    )


def with_prefill_boundary_prewarm(
    case: dict[str, Any],
    *,
    eligible_shapes: Iterable[dict[str, Any]],
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a validated formal case with one unmeasured Engine prewarm."""

    value = copy.deepcopy(case)
    contract = validate_config(value)
    if contract["active_phases"] != ["prefill"]:
        raise ValueError("Engine prewarm recovery currently requires prefill-only")
    prewarm = select_prefill_boundary_prewarm(eligible_shapes)
    if point_key(prewarm) not in set(contract["keys"]):
        # The prewarm point need not be a measured sparse/held-out point, but
        # it must be covered by the case's complete capacity domain.  The
        # scheduler validates that relationship against CAPACITY_FILE.
        envelope = value.get("engine_envelope") or {}
        if not envelope.get("derived_from_complete_phase_domain"):
            raise ValueError("prewarm point is outside a case without a full envelope")
    value["engine_prewarm_shapes"] = [prewarm]
    value["engine_prewarm_repeats"] = 1
    forward_tokens = int(prewarm["batch_size"]) * int(prewarm["suffix_length"])
    declared_capture = [
        int(item) for item in value.get("required_cudagraph_capture_sizes") or []
    ]
    capture_limit = int(
        value.get(
            "cudagraph_capture_limit",
            max([*declared_capture, forward_tokens]),
        )
    )
    if forward_tokens <= capture_limit:
        value["required_cudagraph_capture_sizes"] = sorted(
            {
                *(int(item) for item in value["required_cudagraph_capture_sizes"]),
                forward_tokens,
            }
        )
    else:
        value["eager_forward_token_counts"] = sorted(
            {
                *(int(item) for item in value.get("eager_forward_token_counts") or []),
                forward_tokens,
            }
        )
    source = dict(value.get("source") or {})
    source["engine_prewarm"] = {
        "method": "max_fresh_tokens_then_max_batch_aic_boundary",
        "latency_labels_used": False,
        "included_in_formal_results": False,
        "included_in_case_sweep_timing": False,
        "repeats": 1,
        "shape": prewarm,
        **(evidence or {}),
    }
    value["source"] = source
    validate_config(value)
    return value


def with_prefill_staged_prewarm(
    case: dict[str, Any],
    *,
    prewarm_shapes: Iterable[dict[str, Any]],
    eligible_shapes: Iterable[dict[str, Any]],
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay a successful small-to-large probe before formal collection.

    Some backends cannot initialize their largest kernel on the first forward,
    even though the same shape succeeds after smaller probe forwards.  This
    helper preserves the successful probe order as unmeasured Engine prewarm
    shapes.  It uses only coordinates and pass/fail evidence, never latency.
    """

    value = copy.deepcopy(case)
    contract = validate_config(value)
    if contract["active_phases"] != ["prefill"]:
        raise ValueError("staged Engine prewarm requires prefill-only")
    staged = [copy.deepcopy(shape) for shape in prewarm_shapes]
    if not staged:
        raise ValueError("staged Engine prewarm cannot be empty")
    if any(point_key(shape)[0] != "prefill" for shape in staged):
        raise ValueError("staged Engine prewarm contains another phase")
    eligible_keys = {point_key(shape) for shape in eligible_shapes}
    if not {point_key(shape) for shape in staged} <= eligible_keys:
        raise ValueError("staged Engine prewarm is outside the eligible domain")

    value["engine_prewarm_shapes"] = staged
    value["engine_prewarm_repeats"] = 1
    forward_tokens = {
        int(shape["batch_size"]) * int(shape["suffix_length"]) for shape in staged
    }
    declared_capture = [
        int(item) for item in value.get("required_cudagraph_capture_sizes") or []
    ]
    capture_limit = int(
        value.get(
            "cudagraph_capture_limit",
            max([*declared_capture, *forward_tokens]),
        )
    )
    value["required_cudagraph_capture_sizes"] = sorted(
        {
            *(int(item) for item in value["required_cudagraph_capture_sizes"]),
            *(item for item in forward_tokens if item <= capture_limit),
        }
    )
    value["eager_forward_token_counts"] = sorted(
        {
            *(int(item) for item in value.get("eager_forward_token_counts") or []),
            *(item for item in forward_tokens if item > capture_limit),
        }
    )
    source = dict(value.get("source") or {})
    source["engine_prewarm"] = {
        "method": "replay_successful_capacity_probe_small_to_large",
        "latency_labels_used": False,
        "included_in_formal_results": False,
        "included_in_case_sweep_timing": False,
        "repeats_per_shape": 1,
        "shapes": staged,
        **(evidence or {}),
    }
    value["source"] = source
    validate_config(value)
    return value
