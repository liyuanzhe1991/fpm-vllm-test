#!/usr/bin/env bash
set -Eeuo pipefail

rank="${LWS_WORKER_INDEX:-0}"
master="${LWS_LEADER_ADDRESS:-127.0.0.1}"
run_id="${FPM_RUN_ID:?FPM_RUN_ID is required}"
spec=/opt/fpm-bench/run-spec.json
case_config=/opt/fpm-bench/cases.json
capacity_config=/opt/fpm-bench/capacity.json
validator=/opt/fpm-bench/scripts/validate_result.py
timing=/results/run-timing-node${rank}.json
export DYN_FPM_WORKER_ID="${POD_NAME:-${run_id}-node${rank}}"

ulimit -l unlimited
ulimit -n 1048576
test -r "${spec}"
test -r "${case_config}"
test -r "${capacity_config}"
python3 - /opt/fpm-bench/runtime-api-contract.json <<'PY'
import hashlib
import json
import pathlib
import sys
contract = json.load(open(sys.argv[1]))
for name, expected in contract["source_files"].items():
    path = pathlib.Path(name)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"runtime API hash mismatch: {name} {actual} != {expected}")
print("FPM_RUNTIME_API_CONTRACT_PASS")
PY
python3 "${validator}" "${case_config}"
python3 "${validator}" "${capacity_config}"

mapfile -t common < <(python3 - "${spec}" "${rank}" "${master}" <<'PY'
import json
import sys

spec = json.load(open(sys.argv[1]))
node_rank = int(sys.argv[2])
master = sys.argv[3]
model = spec["model"]
topology = spec["topology"]
runtime = spec["runtime"]
args = [
    "--model", model["model_path"],
    "--served-model-name", model["served_model_name"],
    "--kv-cache-dtype", model["kv_cache_dtype"],
    "--block-size", str(runtime["block_size"]),
    "--gpu-memory-utilization", str(runtime["gpu_memory_utilization"]),
    "--max-model-len", str(runtime["max_model_len"]),
    "--max-num-batched-tokens", str(runtime["max_num_batched_tokens"]),
    "--max-num-seqs", str(runtime["max_num_seqs"]),
    "--tensor-parallel-size", str(topology["tensor_parallel_size"]),
    "--pipeline-parallel-size", str(topology["pipeline_parallel_size"]),
    "--distributed-executor-backend", "mp",
    "--distributed-timeout-seconds", "1800",
    "--no-async-scheduling",
    "--no-enable-prefix-caching",
    "--no-enable-log-requests",
    "--scheduler-cls", "explicit_case_scheduler.InstrumentedScheduler",
    "--compilation-config", json.dumps({
        "cudagraph_mode": runtime["cudagraph_mode"],
        "custom_ops": ["all"],
        "cudagraph_capture_sizes": runtime["cudagraph_capture_sizes"],
        "max_cudagraph_capture_size": runtime["max_cudagraph_capture_size"],
    }, separators=(",", ":")),
    "--benchmark-mode", "agg",
    "--benchmark-prefill-granularity", "1",
    "--benchmark-decode-length-granularity", "1",
    "--benchmark-decode-batch-granularity", "1",
    "--benchmark-warmup-iterations", "0",
    "--benchmark-output-path", "/results/benchmark.json",
    "--benchmark-timeout", str(runtime["benchmark_timeout_seconds"]),
    "--dump-config-to", f"/results/resolved-config-node{node_rank}.json",
]
dp = int(topology["data_parallel_size"])
nodes = int(topology["nodes"])
gpus_per_node = int(topology["gpus_per_node"])
if dp > 1:
    args.extend(["--data-parallel-size", str(dp), "--data-parallel-backend", "mp"])
    if nodes > 1:
        args.extend([
            "--data-parallel-size-local", str(gpus_per_node),
            "--data-parallel-start-rank", str(node_rank * gpus_per_node),
            "--data-parallel-address", master,
            "--data-parallel-rpc-port", "29510",
        ])
if topology["expert_parallel_enabled"]:
    args.append("--enable-expert-parallel")
if dp == 1 and nodes > 1:
    args.extend([
        "--nnodes", str(nodes),
        "--node-rank", str(node_rank),
        "--master-addr", master,
        "--master-port", "29500",
    ])
args.extend(str(value) for value in model.get("runtime_extra_args") or [])
args.extend(str(value) for value in spec.get("backend_variant", {}).get("runtime_args") or [])
for value in args:
    if "\n" in value:
        raise SystemExit("argument contains newline")
    print(value)
PY
)

read -r dp_size nodes gpus_per_node < <(python3 - "${spec}" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))["topology"]
print(t["data_parallel_size"], t["nodes"], t["gpus_per_node"])
PY
)

echo "FPM_NODE_START run_id=${run_id} node_rank=${rank} master=${master} dp=${dp_size}"
if (( dp_size == 1 && nodes > 1 && rank > 0 )); then
  exec python3 -m dynamo.vllm "${common[@]}" --headless
fi

reuse_validated_timing=0
if [[ -s "${timing}" ]] && python3 - "${timing}" <<'PY'
import json
import sys
value = json.load(open(sys.argv[1]))
raise SystemExit(0 if value.get("validation_status") == "passed" else 1)
PY
then
  reuse_validated_timing=1
fi
if (( reuse_validated_timing == 0 )); then
python3 - "${timing}" "${spec}" "${rank}" <<'PY'
import datetime
import json
import pathlib
import sys
import time
spec = json.load(open(sys.argv[2]))
now = time.time_ns()
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "schema_version": 1,
    "run_id": spec["run_id"],
    "candidate_id": spec["candidate_id"],
    "stage": spec["stage"],
    "node_rank": int(sys.argv[3]),
    "scope": "node_command_start_to_all_local_dp_results_validated",
    "started_at_unix_ns": now,
    "started_at_monotonic_ns": time.monotonic_ns(),
    "started_at_utc": datetime.datetime.fromtimestamp(now / 1e9, tz=datetime.timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
fi

engine_pid=""
stop_engine() {
  if [[ -n "${engine_pid}" ]] && kill -0 "${engine_pid}" 2>/dev/null; then
    kill -TERM "${engine_pid}" 2>/dev/null || true
    wait "${engine_pid}" 2>/dev/null || true
  fi
}
trap stop_engine EXIT INT TERM

python3 -m dynamo.vllm "${common[@]}" &
engine_pid=$!

mapfile -t expected_results < <(python3 - "${spec}" "${rank}" <<'PY'
import json
import sys
spec = json.load(open(sys.argv[1]))
rank = int(sys.argv[2])
t = spec["topology"]
dp = int(t["data_parallel_size"])
if dp == 1:
    print("/results/benchmark.json")
else:
    local = dp if int(t["nodes"]) == 1 else int(t["gpus_per_node"])
    start = rank * local
    for value in range(start, start + local):
        print("/results/benchmark.json" if value == 0 else f"/results/benchmark_dp{value}.json")
PY
)

deadline=$((SECONDS + $(python3 -c 'import json; print(json.load(open("/opt/fpm-bench/run-spec.json"))["runtime"]["benchmark_timeout_seconds"] + 600)')))
while true; do
  ready=1
  for path in "${expected_results[@]}"; do
    [[ -s "${path}" ]] || ready=0
  done
  (( ready == 1 )) && break
  if ! kill -0 "${engine_pid}" 2>/dev/null; then
    wait "${engine_pid}"
    echo "ENGINE_EXITED_BEFORE_RESULTS" >&2
    exit 43
  fi
  (( SECONDS < deadline )) || { echo "BENCHMARK_RESULT_TIMEOUT" >&2; exit 44; }
  sleep 5
done

stop_engine
engine_pid=""
for path in "${expected_results[@]}"; do
  python3 "${validator}" "${case_config}" "${path}" --capacity-config "${capacity_config}"
done

python3 - "${timing}" "${spec}" "${case_config}" "${capacity_config}" "${expected_results[@]}" <<'PY'
import datetime
import hashlib
import json
import pathlib
import sys
import time
timing_path = pathlib.Path(sys.argv[1])
spec_path = pathlib.Path(sys.argv[2])
case_path = pathlib.Path(sys.argv[3])
capacity_path = pathlib.Path(sys.argv[4])
results = [pathlib.Path(value) for value in sys.argv[5:]]
payload = json.loads(timing_path.read_text())
finished = time.time_ns()
finished_mono = time.monotonic_ns()
payload.update({
    "finished_at_unix_ns": finished,
    "finished_at_monotonic_ns": finished_mono,
    "finished_at_utc": datetime.datetime.fromtimestamp(finished / 1e9, tz=datetime.timezone.utc).isoformat(),
    "elapsed_seconds": (finished_mono - payload["started_at_monotonic_ns"]) / 1e9,
    "elapsed_clock": "monotonic_ns",
    "validation_status": "passed",
    "case_config_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
    "capacity_config_sha256": hashlib.sha256(capacity_path.read_bytes()).hexdigest(),
    "run_spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
    "local_result_files": [path.name for path in results],
    "local_dp_ranks": [json.loads(path.read_text())["config"]["dp_rank"] for path in results],
})
timing_path.write_text(json.dumps(payload, indent=2) + "\n")
PY

python3 - /results <<'PY'
import base64
import gzip
import hashlib
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
paths = sorted(
    list(root.glob("benchmark*.json"))
    + list(root.glob("resolved-config*.json"))
    + list(root.glob("run-timing*.json"))
)
for path in paths:
    raw = path.read_bytes()
    encoded = base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")
    digest = hashlib.sha256(raw).hexdigest()
    print(f"FPM_ARTIFACT_BEGIN {path.name} {digest} gzip-base64")
    for index in range(0, len(encoded), 76):
        print(encoded[index:index + 76])
    print(f"FPM_ARTIFACT_END {path.name}")
PY

trap - EXIT INT TERM
echo "FPM_CAMPAIGN_BENCH_COMPLETE run_id=${run_id} node_rank=${rank}"
result_grace_seconds="${FPM_RESULT_GRACE_SECONDS:-300}"
if (( result_grace_seconds > 0 )); then
  echo "FPM_RESULT_GRACE run_id=${run_id} seconds=${result_grace_seconds}"
  sleep "${result_grace_seconds}"
fi
