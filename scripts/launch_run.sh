#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SPEC="${RUN_SPEC:?RUN_SPEC is required}"
CASE_FILE="${CASE_FILE:?CASE_FILE is required}"
CAPACITY_FILE="${CAPACITY_FILE:-${CASE_FILE}}"
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY NO_PROXY all_proxy https_proxy http_proxy no_proxy

read -r run_id candidate_id stage attempt_id campaign_id NAMESPACE PULL_SECRET_NAMESPACE PULL_SECRET_NAME < <(python3 - "${RUN_SPEC}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
c=d["cluster"]
print(d["run_id"], d["candidate_id"], d["stage"], d["attempt_id"], d["campaign_id"],
      c["namespace"], c["pull_secret_source_namespace"], c["pull_secret_source_name"])
PY
)
run_root="${ROOT}/runs/${candidate_id}/${stage}/${attempt_id}"
control_dir="${run_root}/control"
mkdir -p "${control_dir}"
rendered="${control_dir}/rendered-k8s.yaml"
preflight="${control_dir}/cluster-preflight.json"
configmap="${run_id}-code"
pull_secret="${run_id}-pull"
selector="fpm.nvidia.com/run-id=${run_id}"

RUN_SPEC="${RUN_SPEC}" OUTPUT="${preflight}" "${ROOT}/scripts/cluster_preflight.sh"
python3 "${ROOT}/scripts/render_k8s.py" \
  --run-spec "${RUN_SPEC}" \
  --template "${ROOT}/k8s/run.yaml.tpl" \
  --output "${rendered}"
tsh kubectl apply --dry-run=server -f "${rendered}" >/dev/null

existing="$(tsh kubectl get leaderworkerset,pod,service,configmap,secret,role,rolebinding,dynamoworkermetadatas.nvidia.com \
  -n "${NAMESPACE}" -l "${selector}" -o name)"
[[ -z "${existing}" ]] || { echo "owned resources already exist: ${existing}" >&2; exit 1; }

created=0
launch_complete=0
cleanup_on_failure() {
  status=$?
  trap - EXIT INT TERM
  if (( status != 0 && created == 1 )); then
    tsh kubectl get pods -n "${NAMESPACE}" -l "${selector}" -o wide > "${control_dir}/launch-failure-pods.txt" 2>&1 || true
    for pod in $(tsh kubectl get pods -n "${NAMESPACE}" -l "${selector}" -o name 2>/dev/null); do
      tsh kubectl logs -n "${NAMESPACE}" "${pod}" --tail=500 > "${control_dir}/launch-failure-${pod##*/}.log" 2>&1 || true
    done
    RUN_ID="${run_id}" "${ROOT}/scripts/cleanup_run.sh" || true
  fi
  exit "${status}"
}
trap cleanup_on_failure EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

tsh kubectl get secret "${PULL_SECRET_NAME}" -n "${PULL_SECRET_NAMESPACE}" -o json | python3 -c '
import json, sys
name, namespace, run_id, candidate, stage, campaign = sys.argv[1:]
source = json.load(sys.stdin)
candidate_label = candidate[:63].rstrip("-_.")
if not candidate_label:
    raise SystemExit("candidate label became empty")
json.dump({
  "apiVersion": "v1", "kind": "Secret",
  "metadata": {"name": name, "namespace": namespace, "labels": {
    "app.kubernetes.io/managed-by": "codex",
    "fpm.nvidia.com/campaign": campaign,
    "fpm.nvidia.com/run-id": run_id,
    "fpm.nvidia.com/candidate-id": candidate_label,
    "fpm.nvidia.com/stage": stage}},
  "type": source["type"], "data": source["data"]}, sys.stdout)
' "${pull_secret}" "${NAMESPACE}" "${run_id}" "${candidate_id}" "${stage}" "${campaign_id}" | tsh kubectl create -f -
tsh kubectl get secret "${pull_secret}" -n "${NAMESPACE}" >/dev/null
created=1

tsh kubectl create configmap "${configmap}" -n "${NAMESPACE}" \
  --from-file=explicit_case_scheduler.py="${ROOT}/scheduler/explicit_case_scheduler.py" \
  --from-file=run_engine.sh="${ROOT}/scheduler/run_engine.sh" \
  --from-file=validate_result.py="${ROOT}/scripts/validate_result.py" \
  --from-file=package_init.py="${ROOT}/src/fpm_campaign/__init__.py" \
  --from-file=cases.py="${ROOT}/src/fpm_campaign/cases.py" \
  --from-file=validation.py="${ROOT}/src/fpm_campaign/validation.py" \
  --from-file=run-spec.json="${RUN_SPEC}" \
  --from-file=cases.json="${CASE_FILE}" \
  --from-file=capacity.json="${CAPACITY_FILE}" \
  --from-file=runtime-api-contract.json="${ROOT}/config/runtime_api_contract.json" \
  --dry-run=client -o json | python3 -c '
import json, sys
run_id, candidate, stage, campaign = sys.argv[1:]
d=json.load(sys.stdin)
candidate_label=candidate[:63].rstrip("-_.")
if not candidate_label:
    raise SystemExit("candidate label became empty")
d["metadata"]["labels"]={
  "app.kubernetes.io/managed-by":"codex",
  "fpm.nvidia.com/campaign":campaign,
  "fpm.nvidia.com/run-id":run_id,
  "fpm.nvidia.com/candidate-id":candidate_label,
  "fpm.nvidia.com/stage":stage}
json.dump(d,sys.stdout)
' "${run_id}" "${candidate_id}" "${stage}" "${campaign_id}" | tsh kubectl create -f -
tsh kubectl get configmap "${configmap}" -n "${NAMESPACE}" >/dev/null

tsh kubectl apply -f "${rendered}"
tsh kubectl get leaderworkerset "${run_id}" -n "${NAMESPACE}" >/dev/null
launch_complete=1
echo "run launched: ${run_id}"
trap - EXIT INT TERM
