#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SPEC="${RUN_SPEC:?RUN_SPEC is required}"
CASE_FILE="${CASE_FILE:?CASE_FILE is required}"
CAPACITY_FILE="${CAPACITY_FILE:-${CASE_FILE}}"
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY NO_PROXY all_proxy https_proxy http_proxy no_proxy

read -r run_id expected_pods dp_size timeout NAMESPACE < <(python3 - "${RUN_SPEC}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
print(d["run_id"],d["expected"]["pod_count"],d["topology"]["data_parallel_size"],
      d["runtime"]["controller_timeout_seconds"],d["cluster"]["namespace"])
PY
)
selector="fpm.nvidia.com/run-id=${run_id}"
created=0
evidence_saved=0
finalize() {
  status=$?
  trap - EXIT INT TERM
  if (( created == 1 && evidence_saved == 0 )); then
    RUN_SPEC="${RUN_SPEC}" CASE_FILE="${CASE_FILE}" CAPACITY_FILE="${CAPACITY_FILE}" \
      "${ROOT}/scripts/download_run.sh" --best-effort || true
  fi
  if (( created == 1 )); then
    if ! RUN_ID="${run_id}" "${ROOT}/scripts/cleanup_run.sh"; then
      echo "cleanup failed for ${run_id}" >&2
      (( status == 0 )) && status=1
    fi
  fi
  exit "${status}"
}
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

RUN_SPEC="${RUN_SPEC}" CASE_FILE="${CASE_FILE}" CAPACITY_FILE="${CAPACITY_FILE}" \
  "${ROOT}/scripts/launch_run.sh"
created=1

started=$SECONDS
last_report=-30
while true; do
  pods_json="$(tsh kubectl get pods -n "${NAMESPACE}" -l "${selector}" -o json)"
  verdict="$(PODS_JSON="${pods_json}" python3 - "${expected_pods}" "${dp_size}" <<'PY'
import json
import os
import sys
expected=int(sys.argv[1])
dp=int(sys.argv[2])
pods=json.loads(os.environ["PODS_JSON"]).get("items") or []
if len(pods) != expected:
    print(f"WAIT count={len(pods)}")
    raise SystemExit
states=[]
for pod in pods:
    metadata=pod.get("metadata") or {}
    name=metadata.get("name")
    index=int((metadata.get("labels") or {}).get("leaderworkerset.sigs.k8s.io/worker-index",-1))
    phase=(pod.get("status") or {}).get("phase","Unknown")
    statuses=(pod.get("status") or {}).get("containerStatuses") or []
    status=statuses[0] if statuses else {}
    terminated=(status.get("state") or {}).get("terminated")
    source="state"
    if terminated is None and int(status.get("restartCount",0)) > 0:
        terminated=(status.get("lastState") or {}).get("terminated")
        source="lastState"
    code=None if terminated is None else int(terminated.get("exitCode",-1))
    states.append((name,index,phase,code,int(status.get("restartCount",0)),source))
if any(code not in (None,0) for _,_,_,code,_,_ in states):
    print("FAIL "+repr(states))
elif dp > 1 and all(code == 0 for _,_,_,code,_,_ in states):
    print("PASS_ALL "+repr(states))
else:
    leaders=[item for item in states if item[1] == 0]
    if len(leaders)==1 and leaders[0][3]==0:
        print("LEADER_DONE "+leaders[0][0]+" "+leaders[0][5]+" "+repr(states))
    else:
        print("WAIT "+repr(states))
PY
)"
  if [[ "${verdict}" == FAIL* ]]; then
    echo "stage failed: ${verdict}" >&2
    exit 1
  fi
  # A vLLM worker can die or OOM while the parent container remains Running.
  # Treat only explicit fatal signatures as terminal; generic ERROR lines are
  # not sufficient because optional plugin import failures are non-fatal in
  # the pinned image.
  fatal=""
  while IFS= read -r fatal_pod; do
    [[ -n "${fatal_pod}" ]] || continue
    fatal="$({ tsh kubectl logs "${fatal_pod}" -n "${NAMESPACE}" --tail=800 2>/dev/null || true; } \
      | grep -E -m1 'torch\.OutOfMemoryError: CUDA out of memory|runtime capacity filter disabled and requested cases are illegal|Engine core initialization failed' || true)"
    [[ -z "${fatal}" ]] || break
  done < <(PODS_JSON="${pods_json}" python3 - <<'PY'
import json, os
for pod in json.loads(os.environ["PODS_JSON"]).get("items") or []:
    print(pod["metadata"]["name"])
PY
)
  if [[ -n "${fatal}" ]]; then
    echo "stage fatal signature detected: ${fatal}" >&2
    exit 1
  fi
  required_markers="${expected_pods}"
  (( dp_size == 1 )) && required_markers=1
  marker_count=0
  while IFS= read -r marker_pod; do
    [[ -n "${marker_pod}" ]] || continue
    marker_found="$({ tsh kubectl logs "${marker_pod}" -n "${NAMESPACE}" --tail=50 2>/dev/null || true; } \
      | grep -F -c "FPM_CAMPAIGN_BENCH_COMPLETE run_id=${run_id}" || true)"
    if (( marker_found == 0 )); then
      marker_found="$({ tsh kubectl logs "${marker_pod}" -n "${NAMESPACE}" --previous --tail=50 2>/dev/null || true; } \
        | grep -F -c "FPM_CAMPAIGN_BENCH_COMPLETE run_id=${run_id}" || true)"
    fi
    (( marker_found > 0 )) && marker_count=$((marker_count + 1))
  done < <(PODS_JSON="${pods_json}" python3 - "${dp_size}" <<'PY'
import json
import os
import sys
dp = int(sys.argv[1])
for pod in json.loads(os.environ["PODS_JSON"]).get("items") or []:
    labels = (pod.get("metadata") or {}).get("labels") or {}
    index = int(labels.get("leaderworkerset.sigs.k8s.io/worker-index", -1))
    if dp > 1 or index == 0:
        print(pod["metadata"]["name"])
PY
)
  if (( marker_count == required_markers )); then
    echo "stage result marker success: markers=${marker_count}/${required_markers} ${verdict}"
    break
  fi
  # Large DP artifacts can rotate the CRI log before the completion marker is
  # visible in its tail.  During the pod's result-grace window, accept the
  # mounted result volume only when run_engine.sh has already validated the
  # exact local DP-rank file set and finalized the node timing.  download_run.sh
  # performs the independent hash/config/result validation after this check.
  volume_ready_count=0
  while IFS=$'\t' read -r result_pod worker_index; do
    [[ -n "${result_pod}" ]] || continue
    volume_ready="$({ tsh kubectl exec "${result_pod}" -n "${NAMESPACE}" -- \
      python3 -c '
import json, pathlib, sys
rank = int(sys.argv[1])
spec = json.load(open("/opt/fpm-bench/run-spec.json"))
timing_path = pathlib.Path(f"/results/run-timing-node{rank}.json")
if not timing_path.is_file():
    raise SystemExit(1)
timing = json.load(open(timing_path))
topology = spec["topology"]
dp = int(topology["data_parallel_size"])
nodes = int(topology["nodes"])
local = dp if nodes == 1 else int(topology["gpus_per_node"])
start = rank * local
expected = (
    ["benchmark.json"]
    if dp == 1
    else ["benchmark.json" if value == 0 else f"benchmark_dp{value}.json"
          for value in range(start, start + local)]
)
if timing.get("validation_status") != "passed":
    raise SystemExit(1)
for key in ("run_id", "candidate_id", "stage"):
    if timing.get(key) != spec.get(key):
        raise SystemExit(1)
if sorted(timing.get("local_result_files") or []) != sorted(expected):
    raise SystemExit(1)
if any(not (pathlib.Path("/results") / name).is_file()
       or (pathlib.Path("/results") / name).stat().st_size == 0
       for name in expected):
    raise SystemExit(1)
print("READY")
' "${worker_index}" 2>/dev/null || true; })"
    [[ "${volume_ready}" == READY ]] && volume_ready_count=$((volume_ready_count + 1))
  done < <(PODS_JSON="${pods_json}" python3 - "${dp_size}" <<'PY'
import json
import os
import sys
dp = int(sys.argv[1])
for pod in json.loads(os.environ["PODS_JSON"]).get("items") or []:
    labels = (pod.get("metadata") or {}).get("labels") or {}
    index = int(labels.get("leaderworkerset.sigs.k8s.io/worker-index", -1))
    if dp > 1 or index == 0:
        print(f"{pod['metadata']['name']}\t{index}")
PY
)
  if (( volume_ready_count == required_markers )); then
    echo "stage result volume success: validated_nodes=${volume_ready_count}/${required_markers} ${verdict}"
    break
  fi
  if [[ "${verdict}" == PASS_ALL* ]]; then
    echo "stage terminal success: ${verdict}"
    break
  fi
  if [[ "${verdict}" == LEADER_DONE* ]]; then
    read -r _ leader terminal_source _ <<<"${verdict}"
    if [[ "${terminal_source}" == lastState ]]; then
      marker_found="$({ tsh kubectl logs "${leader}" -n "${NAMESPACE}" --previous 2>/dev/null || true; } \
        | grep -F -c "FPM_CAMPAIGN_BENCH_COMPLETE run_id=${run_id}" || true)"
    else
      marker_found="$({ tsh kubectl logs "${leader}" -n "${NAMESPACE}" 2>/dev/null || true; } \
        | grep -F -c "FPM_CAMPAIGN_BENCH_COMPLETE run_id=${run_id}" || true)"
    fi
    if (( marker_found > 0 )); then
      echo "stage leader terminal success: ${verdict}"
      break
    fi
  fi
  if (( SECONDS - started >= timeout )); then
    echo "stage timeout elapsed=$((SECONDS-started))" >&2
    exit 124
  fi
  if (( SECONDS - last_report >= 30 )); then
    echo "stage waiting elapsed=$((SECONDS-started)) ${verdict}"
    last_report=$SECONDS
  fi
  sleep 15
done

RUN_SPEC="${RUN_SPEC}" CASE_FILE="${CASE_FILE}" CAPACITY_FILE="${CAPACITY_FILE}" \
  "${ROOT}/scripts/download_run.sh"
evidence_saved=1
echo "stage evidence saved for ${run_id}"
