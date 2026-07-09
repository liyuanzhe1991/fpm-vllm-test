#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SPEC="${RUN_SPEC:?RUN_SPEC is required}"
CASE_FILE="${CASE_FILE:?CASE_FILE is required}"
CAPACITY_FILE="${CAPACITY_FILE:-${CASE_FILE}}"
BEST_EFFORT=0
[[ "${1:-}" == --best-effort ]] && BEST_EFFORT=1
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY NO_PROXY all_proxy https_proxy http_proxy no_proxy

read -r run_id candidate_id stage attempt_id expected_pods NAMESPACE < <(python3 - "${RUN_SPEC}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
print(d["run_id"],d["candidate_id"],d["stage"],d["attempt_id"],
      d["expected"]["pod_count"],d["cluster"]["namespace"])
PY
)
run_root="${ROOT}/runs/${candidate_id}/${stage}/${attempt_id}"
raw_dir="${run_root}/raw"
logs_dir="${raw_dir}/pod-logs"
artifacts_dir="${raw_dir}/artifacts"
derived_dir="${ROOT}/derived/${candidate_id}/${stage}/${attempt_id}"
aggregate_output="${derived_dir}/aggregate.json"
mkdir -p "${raw_dir}" "${logs_dir}" "${artifacts_dir}" "${derived_dir}"
selector="fpm.nvidia.com/run-id=${run_id}"
temporary="$(mktemp -d)"
trap 'rm -rf "${temporary}"' EXIT

save_immutable() {
  local source="$1" destination="$2"
  if [[ -e "${destination}" ]]; then
    cmp -s "${source}" "${destination}" || {
      echo "refusing to overwrite different evidence: ${destination}" >&2
      return 1
    }
  else
    cp "${source}" "${destination}"
  fi
}
capture() {
  local destination="$1"
  shift
  local temp="${temporary}/$(basename "${destination}").tmp"
  if "$@" > "${temp}"; then
    save_immutable "${temp}" "${destination}"
  elif (( BEST_EFFORT == 0 )); then
    return 1
  fi
}

capture "${raw_dir}/lws.json" tsh kubectl get leaderworkerset "${run_id}" -n "${NAMESPACE}" -o json
capture "${raw_dir}/pods.json" tsh kubectl get pods -n "${NAMESPACE}" -l "${selector}" -o json
pods=()
while IFS= read -r pod; do
  [[ -n "${pod}" ]] && pods+=("${pod}")
done < <(python3 - "${raw_dir}/pods.json" <<'PY'
import json, sys
for item in json.load(open(sys.argv[1])).get("items") or []:
    print(item["metadata"]["name"])
PY
)
if (( ${#pods[@]} != expected_pods )); then
  echo "expected ${expected_pods} Pods, found ${#pods[@]}" >&2
  (( BEST_EFFORT == 1 )) || exit 1
fi
if (( ${#pods[@]} > 0 )); then
for pod in "${pods[@]}"; do
  # The CRI log can rotate when four large DP-rank JSON files are emitted.
  # Copy the validated result volume directly during the result grace window;
  # log-embedded artifacts remain a fallback and an independent hash check.
  # DP result JSON compresses by more than 10x.  Compress in the pod so a
  # transient Teleport stream carries a small bundle instead of tens of MiB of
  # repetitive JSON; the archive is still validated before extraction and
  # every extracted artifact is hash-checked downstream.
  result_tar="${temporary}/${pod}-results.tar.gz"
  result_dir="${temporary}/${pod}-results"
  result_transfer_ok=0
  for transfer_attempt in 1 2; do
    rm -f "${result_tar}"
    rm -rf "${result_dir}"
    mkdir -p "${result_dir}"
    if tsh kubectl exec "${pod}" -n "${NAMESPACE}" -- \
        tar -C /results -czf - . > "${result_tar}" \
        && gzip -t "${result_tar}" \
        && tar -tzf "${result_tar}" >/dev/null \
        && tar -xzf "${result_tar}" -C "${result_dir}"; then
      result_transfer_ok=1
      break
    fi
    echo "warning: direct /results transfer attempt ${transfer_attempt}/2 failed for ${pod}" >&2
  done
  if (( result_transfer_ok == 1 )); then
    while IFS= read -r -d '' artifact; do
      save_immutable "${artifact}" "${artifacts_dir}/$(basename "${artifact}")"
    done < <(find "${result_dir}" -maxdepth 1 -type f \
      \( -name 'benchmark*.json' -o -name 'resolved-config*.json' -o -name 'run-timing*.json' \) \
      -print0)
  else
    echo "warning: direct /results transfer exhausted retries for ${pod}; using log fallback" >&2
  fi
  capture "${logs_dir}/${pod}.log" tsh kubectl logs "${pod}" -n "${NAMESPACE}"
  restart_count="$(python3 - "${raw_dir}/pods.json" "${pod}" <<'PY'
import json, sys
for item in json.load(open(sys.argv[1])).get("items") or []:
    if item["metadata"]["name"] == sys.argv[2]:
        statuses=item.get("status",{}).get("containerStatuses") or []
        print(statuses[0].get("restartCount",0) if statuses else 0)
        break
PY
)"
  if (( restart_count > 0 )); then
    capture "${logs_dir}/${pod}-previous.log" tsh kubectl logs "${pod}" -n "${NAMESPACE}" --previous
  fi
  capture "${raw_dir}/${pod}-events.json" tsh kubectl get events -n "${NAMESPACE}" --field-selector "involvedObject.name=${pod}" -o json
done
fi
capture "${raw_dir}/configmap.json" tsh kubectl get configmap "${run_id}-code" -n "${NAMESPACE}" -o json
capture "${raw_dir}/dynamo-worker-metadata.json" tsh kubectl get dynamoworkermetadatas.nvidia.com -n "${NAMESPACE}" -l "${selector}" -o json
capture "${raw_dir}/lws-events.json" tsh kubectl get events -n "${NAMESPACE}" --field-selector "involvedObject.name=${run_id}" -o json
save_immutable "${RUN_SPEC}" "${raw_dir}/run-spec.json"
save_immutable "${CASE_FILE}" "${raw_dir}/cases.json"
save_immutable "${CAPACITY_FILE}" "${raw_dir}/capacity.json"

if ! python3 "${ROOT}/scripts/extract_artifacts.py" \
  --logs-dir "${logs_dir}" \
  --output-dir "${raw_dir}" \
  --config "${CASE_FILE}" \
  --capacity-config "${CAPACITY_FILE}" \
  --run-spec "${RUN_SPEC}" \
  --aggregate-output "${aggregate_output}"; then
  if (( BEST_EFFORT == 1 )); then
    chmod -R a-w "${raw_dir}"
    exit 0
  fi
  exit 1
fi
if (( BEST_EFFORT == 0 )); then
  python3 "${ROOT}/scripts/resource_timing.py" \
    --lws "${raw_dir}/lws.json" \
    --pods "${raw_dir}/pods.json" \
    --run-spec "${RUN_SPEC}" \
    --artifacts-dir "${raw_dir}/artifacts" \
    --output "${raw_dir}/resource-wall-clock.json"
fi
chmod -R a-w "${raw_dir}"
echo "run evidence downloaded and validated: ${raw_dir}"
