# SPDX-License-Identifier: Apache-2.0
"""Explicit-coordinate extension of Dynamo's native FPM benchmark.

Prefill cases use Dynamo's existing ``_bench_inject_prefill(..., n=B)`` and
therefore enter vLLM's normal waiting queue and normal Scheduler.schedule()
path.  AIC prefill past-KV coordinates are intentionally ignored (P=0).

Decode keeps Dynamo's fake-decode design. P is passed as externally-computed
KV so every vLLM KV-cache group can account for model-specific history without
materializing a real prefill. Runtime KV-capacity failures are reported as
cancelled points rather than aborting an otherwise valid sweep.
"""

from __future__ import annotations

import enum
import json
import logging
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.request import Request, RequestStatus

from dynamo.vllm.instrumented_scheduler import (
    InstrumentedScheduler as _BaseInstrumentedScheduler,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager


logger = logging.getLogger(__name__)
ENV_CASE_CONFIG = "DYN_FPM_CASE_CONFIG"
ENV_CAPACITY_CONFIG = "DYN_FPM_CAPACITY_CONFIG"
ENV_RUN_SPEC = "DYN_FPM_RUN_SPEC"


@dataclass(frozen=True)
class CasePoint:
    point_type: str
    batch_size: int
    suffix_length: int
    prefix_length: int

    @property
    def is_prefill(self) -> bool:
        return self.point_type == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.point_type == "decode"


class _CasePhase(enum.Enum):
    INJECT = "inject"
    WAIT = "wait"
    DRAIN = "drain"
    DONE = "done"


class InstrumentedScheduler(_BaseInstrumentedScheduler):
    """Dynamo FPM bench with an explicit AIC-derived case list."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            **kwargs,
        )

    @staticmethod
    def _case_key(point: CasePoint) -> tuple[str, int, int, int]:
        return (
            point.point_type,
            point.batch_size,
            point.suffix_length,
            point.prefix_length,
        )

    def _available_physical_blocks(self) -> int:
        return int(self.kv_cache_manager.block_pool.get_num_free_blocks())

    def _required_physical_blocks_per_request(self, point: CasePoint) -> int:
        return int(
            self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
                request_id=(
                    "__aic_native_capacity_"
                    f"{point.point_type}_{point.batch_size}_"
                    f"{point.suffix_length}_{point.prefix_length}"
                ),
                num_tokens=point.prefix_length + point.suffix_length,
                new_computed_blocks=(
                    self.kv_cache_manager.empty_kv_cache_blocks.blocks
                ),
                num_encoder_tokens=0,
                total_computed_tokens=point.prefix_length,
                num_tokens_main_model=(point.prefix_length + point.suffix_length),
            )
        )

    def _kv_group_layout(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for index, manager in enumerate(
            self.kv_cache_manager.coordinator.single_type_managers
        ):
            spec = manager.kv_cache_spec
            item: dict[str, Any] = {
                "index": index,
                "manager_type": type(manager).__name__,
                "spec_type": type(spec).__name__,
                "block_size": int(manager.block_size),
            }
            sliding_window = getattr(spec, "sliding_window", None)
            if sliding_window is not None:
                item["sliding_window"] = int(sliding_window)
            groups.append(item)
        return groups

    def _validate_case(self, point: CasePoint) -> int:
        b, s, p = point.batch_size, point.suffix_length, point.prefix_length
        if point.point_type not in ("prefill", "decode"):
            raise ValueError(f"invalid point type: {point.point_type!r}")
        if b < 1 or s < 1 or p < 0:
            raise ValueError(f"invalid point: {point}")
        if point.is_prefill and p != 0:
            raise ValueError(f"native prefill requires P=0: {point}")
        if point.is_decode and (s != 1 or p < 1):
            raise ValueError(f"decode requires S=1 and P>=1: {point}")
        if b > self.max_num_running_reqs:
            raise ValueError(
                f"{point} exceeds max_num_running_reqs={self.max_num_running_reqs}"
            )
        if b * s > self.max_num_scheduled_tokens:
            raise ValueError(
                f"{point} exceeds max_num_scheduled_tokens="
                f"{self.max_num_scheduled_tokens}"
            )
        if p + s >= self.max_model_len:
            raise ValueError(
                f"{point} leaves no output slot under max_model_len="
                f"{self.max_model_len}"
            )
        per_request = self._required_physical_blocks_per_request(point)
        required = b * per_request
        available = self._available_physical_blocks()
        if required > available:
            raise ValueError(
                f"{point} requires {required} physical blocks "
                f"({per_request} per request), available={available}"
            )
        return required

    def _bench_init(self, vllm_config: "VllmConfig") -> None:
        # Preserve Dynamo's benchmark config parsing, output-path handling,
        # publisher setup, and FPM accumulation.
        super()._bench_init(vllm_config)
        if not self._bench_active:
            return
        if bool(getattr(vllm_config.scheduler_config, "async_scheduling", False)):
            raise ValueError("explicit-case FPM bench requires sync scheduling")
        if bool(getattr(vllm_config.cache_config, "enable_prefix_caching", True)):
            raise ValueError(
                "explicit-case native prefill requires prefix caching disabled"
            )
        self._case_pipeline_parallel_size = int(
            vllm_config.parallel_config.pipeline_parallel_size
        )
        # With PP, a long-running synthetic decode request can be scheduled for
        # its next token before the first pipeline result reaches the scheduler.
        # Limit PP cases to the single output token being measured so each case
        # has exactly one target SchedulerOutput/FPM pair.  Non-PP behavior is
        # unchanged to preserve the established TEP/DEP measurement contract.
        self._case_decode_max_tokens = (
            1 if self._case_pipeline_parallel_size > 1 else 100_000
        )

        case_path = os.environ.get(ENV_CASE_CONFIG)
        if not case_path:
            raise ValueError(f"{ENV_CASE_CONFIG} is required")
        case_config = json.loads(Path(case_path).read_text())
        requested_points = [CasePoint(**item) for item in case_config["shapes"]]
        prewarm_points = [
            CasePoint(**item) for item in case_config.get("engine_prewarm_shapes", [])
        ]
        prewarm_repeats = int(case_config.get("engine_prewarm_repeats", 0))
        self._case_warmups = int(case_config.get("warmup_repeats", 2))
        self._case_repeats = int(case_config.get("measured_repeats", 5))
        self._case_purpose = str(case_config.get("purpose", "unspecified"))
        self._case_allow_runtime_filter = bool(
            case_config.get("allow_runtime_capacity_filter", True)
        )
        if not requested_points:
            raise ValueError("case list is empty")
        if self._case_warmups < 0 or self._case_repeats < 1:
            raise ValueError("invalid warmup/measured repeat counts")
        if prewarm_points and prewarm_repeats < 1:
            raise ValueError("engine prewarm shapes require positive repeats")
        if not prewarm_points and prewarm_repeats != 0:
            raise ValueError("engine prewarm repeats require prewarm shapes")
        if any(not point.is_prefill for point in prewarm_points):
            raise ValueError("engine prewarm currently supports prefill only")

        capacity_path = os.environ.get(ENV_CAPACITY_CONFIG, case_path)
        capacity_config = json.loads(Path(capacity_path).read_text())
        capacity_points = [CasePoint(**item) for item in capacity_config["shapes"]]
        self._case_capacity_requirements: dict[tuple[str, int, int, int], int] = {}
        capacity_cancelled: list[dict[str, Any]] = []
        for point in capacity_points:
            key = self._case_key(point)
            if key in self._case_capacity_requirements:
                raise ValueError(f"duplicate capacity point: {point}")
            try:
                self._case_capacity_requirements[key] = self._validate_case(point)
            except ValueError as exc:
                capacity_cancelled.append(
                    {
                        "point": asdict(point),
                        "reason_type": type(exc).__name__,
                        "reason": str(exc),
                    }
                )

        requested_keys = {self._case_key(point) for point in requested_points}
        capacity_keys = {self._case_key(point) for point in capacity_points} | {
            self._case_key(CasePoint(**item["point"])) for item in capacity_cancelled
        }
        missing = [
            point
            for point in requested_points
            if self._case_key(point) not in capacity_keys
        ]
        if missing:
            raise ValueError(f"capacity config does not cover cases: {missing[:3]}")
        missing_prewarm = [
            point
            for point in prewarm_points
            if self._case_key(point) not in self._case_capacity_requirements
        ]
        if missing_prewarm:
            raise ValueError(
                "engine prewarm cases are not runtime-capacity eligible: "
                f"{missing_prewarm[:3]}"
            )
        self._case_cancelled_points = [
            item
            for item in capacity_cancelled
            if self._case_key(CasePoint(**item["point"])) in requested_keys
        ]
        if self._case_cancelled_points and not self._case_allow_runtime_filter:
            raise ValueError(
                "runtime capacity filter disabled and requested cases are illegal: "
                f"{self._case_cancelled_points[:3]}"
            )
        self._case_requested_points = requested_points
        self._case_points = [
            point
            for point in requested_points
            if self._case_key(point) in self._case_capacity_requirements
        ]
        if not self._case_points:
            raise ValueError("runtime capacity scan cancelled every requested point")

        max_required = max(self._case_capacity_requirements.values())
        self._case_capacity_summary = {
            "config_path": capacity_path,
            "requested_point_count": len(capacity_points),
            "eligible_point_count": len(self._case_capacity_requirements),
            "cancelled_point_count": len(capacity_cancelled),
            "cancelled_points": capacity_cancelled,
            "available_physical_blocks": self._available_physical_blocks(),
            "max_required_physical_blocks": max_required,
            "max_required_points": [
                asdict(point)
                for point in capacity_points
                if self._case_key(point) in self._case_capacity_requirements
                and self._case_capacity_requirements[self._case_key(point)]
                == max_required
            ],
            "kv_cache_groups": self._kv_group_layout(),
        }
        run_spec_path = os.environ.get(ENV_RUN_SPEC)
        self._case_run_spec = (
            json.loads(Path(run_spec_path).read_text()) if run_spec_path else None
        )

        self._case_index = 0
        self._case_prewarm_points = prewarm_points
        self._case_prewarm_repeats = prewarm_repeats
        self._case_prewarm_index = 0
        self._case_prewarm_completed_observations = 0
        self._case_in_prewarm = bool(prewarm_points)
        self._case_repeat_index = 0 if self._case_in_prewarm else -self._case_warmups
        self._case_phase = _CasePhase.INJECT
        self._bench_phase = self._case_phase
        self._case_current_snapshots: list[dict[str, Any]] = []
        self._case_errors: list[str] = []
        self._case_result_written = False
        self._case_sweep_started_monotonic_ns: int | None = None
        self._case_sweep_started_unix_ns: int | None = None
        self._case_results = [
            {
                "point": asdict(point),
                "fpms": [],
                "scheduler_outputs": [],
                "allocation_checks": [],
            }
            for point in self._case_points
        ]
        # Disable the base global warmup/grid; warmups are per case here.
        self._bench_current_fpms = []
        self._bench_active_req_ids = set()
        self._schedule_times.clear()
        self._last_update_time = 0.0
        logger.info(
            "Explicit FPM bench: requested=%d selected=%d cancelled=%d "
            "prefill=%d decode=%d warmups=%d repeats=%d capacity_points=%d "
            "max_required=%d engine_prewarm_points=%d "
            "engine_prewarm_repeats=%d dp_rank=%d",
            len(self._case_requested_points),
            len(self._case_points),
            len(self._case_cancelled_points),
            sum(point.is_prefill for point in self._case_points),
            sum(point.is_decode for point in self._case_points),
            self._case_warmups,
            self._case_repeats,
            len(capacity_points),
            max_required,
            len(self._case_prewarm_points),
            self._case_prewarm_repeats,
            int(self._fpm_dp_rank),
        )

    def _reset_target_state(self) -> None:
        self._bench_current_fpms.clear()
        self._case_current_snapshots.clear()
        self._schedule_times.clear()
        self._last_update_time = 0.0

    def _current_point(self) -> CasePoint:
        if self._case_in_prewarm:
            return self._case_prewarm_points[self._case_prewarm_index]
        return self._case_points[self._case_index]

    def schedule(self, *args: Any, **kwargs: Any):
        output = super().schedule(*args, **kwargs)
        if (
            self._bench_active
            and self._case_phase == _CasePhase.WAIT
            and output.total_num_scheduled_tokens > 0
        ):
            self._case_current_snapshots.append(
                {
                    "scheduled_new_req_count": len(output.scheduled_new_reqs),
                    "scheduled_cached_req_count": len(
                        output.scheduled_cached_reqs.req_ids
                    ),
                    "total_num_scheduled_tokens": (output.total_num_scheduled_tokens),
                    "num_scheduled_tokens": dict(output.num_scheduled_tokens),
                    "new_req_num_computed_tokens": [
                        request.num_computed_tokens
                        for request in output.scheduled_new_reqs
                    ],
                    "num_common_prefix_blocks": list(output.num_common_prefix_blocks),
                }
            )
        return output

    def _inject_group_aware_decode(self, point: CasePoint) -> SchedulerOutput:
        new_requests: list[NewRequestData] = []
        scheduled_tokens: dict[str, int] = {}
        free_before = self._available_physical_blocks()
        prompt_length = point.prefix_length + 1

        for lane in range(point.batch_size):
            req_id = (
                f"__aic_native_decode_c{self._case_index}_"
                f"r{self._case_repeat_index}_l{lane}_{self._bench_seq}"
            )
            prompt = [0] * prompt_length
            request = Request(
                request_id=req_id,
                prompt_token_ids=prompt,
                sampling_params=SamplingParams(
                    max_tokens=self._case_decode_max_tokens,
                    temperature=0.0,
                    ignore_eos=True,
                ),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                cache_salt=req_id,
            )
            blocks = self.kv_cache_manager.allocate_slots(
                request,
                1,
                num_external_computed_tokens=point.prefix_length,
                delay_cache_blocks=True,
                has_scheduled_reqs=False,
            )
            if blocks is None:
                raise RuntimeError(
                    f"decode KV allocation failed for {point} after {lane} lanes"
                )
            request.num_computed_tokens = point.prefix_length
            request.status = RequestStatus.RUNNING
            self.requests[req_id] = request
            self.running.append(request)  # type: ignore[has-type]
            self._bench_active_req_ids.add(req_id)
            self._bench_seq += 1

            full_blocks = self.kv_cache_manager.get_blocks(req_id)
            new_requests.append(
                NewRequestData(
                    req_id=req_id,
                    prompt_token_ids=prompt,
                    mm_features=[],
                    sampling_params=request.sampling_params,
                    pooling_params=None,
                    block_ids=full_blocks.get_block_ids(),
                    num_computed_tokens=point.prefix_length,
                    lora_request=None,
                    prefill_token_ids=request._all_token_ids,
                )
            )
            scheduled_tokens[req_id] = 1

        allocated = free_before - self._available_physical_blocks()
        predicted = self._case_capacity_requirements[self._case_key(point)]
        if allocated != predicted:
            raise RuntimeError(
                f"decode allocation mismatch for {point}: "
                f"predicted={predicted} actual={allocated}"
            )
        self._case_results[self._case_index]["allocation_checks"].append(
            {
                "repeat": self._case_repeat_index,
                "free_physical_blocks_before": free_before,
                "allocated_physical_blocks": allocated,
                "predicted_physical_blocks": predicted,
            }
        )

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None)
            if getattr(self, "needs_kv_cache_zeroing", False)
            else None
        )
        output = SchedulerOutput(
            scheduled_new_reqs=new_requests,
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=scheduled_tokens,
            total_num_scheduled_tokens=point.batch_size,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=([0] * self.kv_cache_manager.num_kv_cache_groups),
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
            new_block_ids_to_zero=new_block_ids_to_zero,
        )
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        if self.ec_connector is not None:
            output.ec_connector_metadata = self.ec_connector.build_connector_meta(
                output
            )
        return output

    def _bench_new_request_counts_as_decode(self, req_id: str) -> bool:
        if not (
            self._bench_active
            and self._case_phase == _CasePhase.WAIT
            and req_id in self._bench_active_req_ids
        ):
            return False
        return self._current_point().is_decode

    def _validate_snapshot(self, point: CasePoint, snapshot: dict[str, Any]) -> None:
        expected = {
            "scheduled_new_req_count": point.batch_size,
            "scheduled_cached_req_count": 0,
            "total_num_scheduled_tokens": (point.batch_size * point.suffix_length),
        }
        mismatches = {
            key: (snapshot.get(key), value)
            for key, value in expected.items()
            if snapshot.get(key) != value
        }
        values = sorted((snapshot.get("num_scheduled_tokens") or {}).values())
        if values != [point.suffix_length] * point.batch_size:
            mismatches["num_scheduled_tokens"] = (
                values,
                [point.suffix_length] * point.batch_size,
            )
        computed = snapshot.get("new_req_num_computed_tokens") or []
        if computed != [point.prefix_length] * point.batch_size:
            mismatches["num_computed_tokens"] = (
                computed,
                [point.prefix_length] * point.batch_size,
            )
        common = snapshot.get("num_common_prefix_blocks") or []
        if point.is_decode and any(common):
            mismatches["num_common_prefix_blocks"] = (common, "all zero")
        if mismatches:
            raise ValueError(f"SchedulerOutput mismatch for {point}: {mismatches}")

    @staticmethod
    def _nonzero_numbers(value: dict[str, Any]) -> dict[str, Any]:
        return {
            key: item
            for key, item in value.items()
            if isinstance(item, (int, float)) and item != 0
        }

    def _validate_fpm(self, point: CasePoint, fpm: dict[str, Any]) -> None:
        scheduled = fpm.get("scheduled_requests") or {}
        if point.is_prefill:
            expected = {
                "num_prefill_requests": point.batch_size,
                "sum_prefill_tokens": point.batch_size * point.suffix_length,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
            }
        else:
            expected = {
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": point.batch_size,
                "sum_decode_kv_tokens": point.batch_size * point.prefix_length,
            }
        mismatches = {
            key: (scheduled.get(key), value)
            for key, value in expected.items()
            if scheduled.get(key) != value
        }
        if mismatches:
            raise ValueError(f"FPM mismatch for {point}: {mismatches}")
        queued = self._nonzero_numbers(fpm.get("queued_requests") or {})
        if queued:
            raise ValueError(f"FPM has queued work for {point}: {queued}")
        if float(fpm.get("wall_time", 0.0)) <= 0.0:
            raise ValueError(f"FPM has non-positive wall_time for {point}")

    def _complete_current(self) -> None:
        point = self._current_point()
        if len(self._bench_current_fpms) != 1:
            raise ValueError(
                f"{point} emitted {len(self._bench_current_fpms)} FPMs; expected 1"
            )
        if len(self._case_current_snapshots) != 1:
            raise ValueError(
                f"{point} emitted {len(self._case_current_snapshots)} "
                "non-empty SchedulerOutputs; expected 1"
            )
        fpm = self._bench_current_fpms[0]
        snapshot = self._case_current_snapshots[0]
        self._validate_snapshot(point, snapshot)
        self._validate_fpm(point, fpm)
        measured = not self._case_in_prewarm and self._case_repeat_index >= 0
        if measured:
            result = self._case_results[self._case_index]
            result["fpms"].append(fpm)
            result["scheduler_outputs"].append(snapshot)

        if self._case_in_prewarm:
            logger.info(
                "AIC native engine prewarm complete: prewarm=%d type=%s "
                "B=%d S=%d P=%d repeat=%d measured=False wall_time=%.9f",
                self._case_prewarm_index,
                point.point_type,
                point.batch_size,
                point.suffix_length,
                point.prefix_length,
                self._case_repeat_index,
                float(fpm["wall_time"]),
            )
        else:
            logger.info(
                "AIC native target complete: case=%d type=%s B=%d S=%d P=%d "
                "repeat=%d measured=%s wall_time=%.9f",
                self._case_index,
                point.point_type,
                point.batch_size,
                point.suffix_length,
                point.prefix_length,
                self._case_repeat_index,
                measured,
                float(fpm["wall_time"]),
            )
        super()._bench_cleanup_requests()
        free_after_cleanup = self._available_physical_blocks()
        expected_free = int(self._case_capacity_summary["available_physical_blocks"])
        if free_after_cleanup != expected_free:
            raise ValueError(
                f"KV cleanup leak after {point}: "
                f"free={free_after_cleanup} expected={expected_free}"
            )
        self._reset_target_state()

        self._case_repeat_index += 1
        if self._case_in_prewarm:
            self._case_prewarm_completed_observations += 1
            if self._case_repeat_index >= self._case_prewarm_repeats:
                self._case_prewarm_index += 1
                self._case_repeat_index = 0
            if self._case_prewarm_index >= len(self._case_prewarm_points):
                self._case_in_prewarm = False
                self._case_repeat_index = -self._case_warmups
        elif self._case_repeat_index >= self._case_repeats:
            self._case_index += 1
            self._case_repeat_index = -self._case_warmups
        self._case_phase = (
            _CasePhase.DONE
            if not self._case_in_prewarm and self._case_index >= len(self._case_points)
            else _CasePhase.DRAIN
        )
        self._bench_phase = self._case_phase

    def _case_step(self) -> SchedulerOutput | None:
        if self._case_phase == _CasePhase.DONE:
            self._write_case_results("passed")
            self._bench_active = False
            logger.info("AIC native FPM benchmark complete")
            return None

        if self._case_phase == _CasePhase.DRAIN:
            self._case_phase = _CasePhase.INJECT
            self._bench_phase = self._case_phase
            return None

        point = self._current_point()
        if self._case_phase == _CasePhase.INJECT:
            if (
                not self._case_in_prewarm
                and self._case_sweep_started_monotonic_ns is None
            ):
                self._case_sweep_started_monotonic_ns = time.monotonic_ns()
                self._case_sweep_started_unix_ns = time.time_ns()
            self._reset_target_state()
            self._case_phase = _CasePhase.WAIT
            self._bench_phase = self._case_phase
            if self._case_in_prewarm:
                logger.info(
                    "AIC native engine prewarm: prewarm=%d type=%s B=%d "
                    "S=%d P=%d repeat=%d",
                    self._case_prewarm_index,
                    point.point_type,
                    point.batch_size,
                    point.suffix_length,
                    point.prefix_length,
                    self._case_repeat_index,
                )
            else:
                logger.info(
                    "AIC native target: case=%d type=%s B=%d S=%d P=%d repeat=%d",
                    self._case_index,
                    point.point_type,
                    point.batch_size,
                    point.suffix_length,
                    point.prefix_length,
                    self._case_repeat_index,
                )
            if point.is_prefill:
                # This is the key native path: Dynamo creates B Requests and
                # vLLM's ordinary Scheduler.schedule() builds SchedulerOutput.
                super()._bench_inject_prefill(
                    prompt_len=point.suffix_length,
                    max_tokens=1,
                    n=point.batch_size,
                )
                return None
            return self._inject_group_aware_decode(point)

        if self._case_phase == _CasePhase.WAIT:
            if not self._bench_current_fpms:
                return None
            if point.is_prefill and any(
                req_id in self.requests for req_id in self._bench_active_req_ids
            ):
                return None
            self._complete_current()
            return None
        raise RuntimeError(f"unknown case phase: {self._case_phase}")

    def _bench_step(self) -> SchedulerOutput | None:
        try:
            return self._case_step()
        except Exception as exc:
            logger.exception("AIC native FPM benchmark failed")
            self._case_errors.append(f"{type(exc).__name__}: {exc}")
            self._write_case_results("failed")
            try:
                super()._bench_cleanup_requests()
            except Exception:
                logger.exception("benchmark failure cleanup also failed")
            self._bench_active = False
            self._case_phase = _CasePhase.DONE
            self._bench_phase = self._case_phase
            return None

    def _write_case_results(self, status: str) -> None:
        if self._case_result_written:
            return
        finished_monotonic_ns = time.monotonic_ns()
        finished_unix_ns = time.time_ns()
        for result in self._case_results:
            values = [float(item["wall_time"]) for item in result["fpms"]]
            if values:
                mean = statistics.fmean(values)
                std = statistics.pstdev(values)
                result["stats"] = {
                    "count": len(values),
                    "min_seconds": min(values),
                    "median_seconds": statistics.median(values),
                    "mean_seconds": mean,
                    "max_seconds": max(values),
                    "std_seconds": std,
                    "cv_percent": 100.0 * std / mean,
                }
            else:
                result["stats"] = {"count": 0}

        output = {
            "schema_version": 2,
            "status": status,
            "methods": {
                "prefill": (
                    "dynamo_native_bench_inject_prefill_n_requests_then_"
                    "vllm_normal_schedule"
                ),
                "decode": ("dynamo_fake_decode_with_group_aware_external_prefix_fix"),
            },
            "timing_boundary": (
                "dynamo_instrumented_scheduler_schedule_to_update_from_output_"
                "engine_wall_time"
            ),
            "case_sweep_timing": {
                "scope": "first_case_start_to_result_write",
                "started_at_unix_ns": self._case_sweep_started_unix_ns,
                "finished_at_unix_ns": finished_unix_ns,
                "elapsed_seconds": (
                    (finished_monotonic_ns - self._case_sweep_started_monotonic_ns)
                    / 1e9
                    if self._case_sweep_started_monotonic_ns is not None
                    else 0.0
                ),
                "elapsed_clock": "monotonic_ns",
                "measured_forward_seconds_sum": sum(
                    float(item["wall_time"])
                    for result in self._case_results
                    for item in result["fpms"]
                ),
                "completed_measured_observations": sum(
                    len(result["fpms"]) for result in self._case_results
                ),
            },
            "config": {
                "purpose": self._case_purpose,
                "warmup_repeats": self._case_warmups,
                "measured_repeats": self._case_repeats,
                "output_path": self._bench_config.output_path,
                "dp_rank": int(self._fpm_dp_rank),
                "requested_point_count": len(self._case_requested_points),
                "selected_point_count": len(self._case_points),
                "cancelled_point_count": len(self._case_cancelled_points),
                "allow_runtime_capacity_filter": self._case_allow_runtime_filter,
                "pipeline_parallel_size": self._case_pipeline_parallel_size,
                "decode_max_tokens": self._case_decode_max_tokens,
                "engine_prewarm_point_count": len(self._case_prewarm_points),
                "engine_prewarm_repeats": self._case_prewarm_repeats,
            },
            "engine_prewarm": {
                "points": [asdict(point) for point in self._case_prewarm_points],
                "completed_observations": (self._case_prewarm_completed_observations),
                "included_in_results": False,
                "included_in_case_sweep_timing": False,
            },
            "run_spec": self._case_run_spec,
            "requested_points": [
                asdict(point) for point in self._case_requested_points
            ],
            "cancelled_points": self._case_cancelled_points,
            "limits": {
                "max_num_scheduled_tokens": self.max_num_scheduled_tokens,
                "max_num_running_reqs": self.max_num_running_reqs,
                "max_model_len": self.max_model_len,
                "scheduler_block_size": self.block_size,
                "num_gpu_blocks": self.cache_config.num_gpu_blocks,
                "available_physical_blocks": self._available_physical_blocks(),
            },
            "capacity_scan": self._case_capacity_summary,
            "results": self._case_results,
            "errors": self._case_errors,
        }
        destination = Path(self._bench_config.output_path)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(output, indent=2) + "\n")
        temporary.replace(destination)
        self._case_result_written = True
