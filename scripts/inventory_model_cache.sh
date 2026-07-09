#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAMESPACE="${NAMESPACE:-yuanli-aic}"
KUBE_CLUSTER="${KUBE_CLUSTER:-dynamo-nscale-dev-cluster}"
MODEL_CACHE_CLAIM="${MODEL_CACHE_CLAIM:-shared-model-cache}"
PULL_SECRET_NAMESPACE="${PULL_SECRET_NAMESPACE:-sungsooh-dsv4}"
PULL_SECRET_NAME="${PULL_SECRET_NAME:-nvcr-pull}"
RUN_ID="${RUN_ID:-fpm-cache-inv-$(date -u +%Y%m%dt%H%M%Sz)}"
PULL_SECRET="${RUN_ID}-pull"
SELECTOR="fpm.nvidia.com/run-id=${RUN_ID}"
EVIDENCE_DIR="${ROOT}/inventory/model_cache/${RUN_ID}"
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY NO_PROXY all_proxy https_proxy http_proxy no_proxy

mkdir -p "${EVIDENCE_DIR}"
created=0
capture_done=0
finalize() {
  status=$?
  trap - EXIT INT TERM
  if (( created == 1 && capture_done == 0 )); then
    tsh kubectl get pod "${RUN_ID}" -n "${NAMESPACE}" -o json > "${EVIDENCE_DIR}/pod.json" 2>/dev/null || true
    tsh kubectl logs "${RUN_ID}" -n "${NAMESPACE}" > "${EVIDENCE_DIR}/pod.log" 2>&1 || true
  fi
  if (( created == 1 )); then
    RUN_ID="${RUN_ID}" "${ROOT}/scripts/cleanup_run.sh" || status=1
  fi
  exit "${status}"
}
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

tsh status | grep -F "Kubernetes cluster: \"${KUBE_CLUSTER}\"" >/dev/null
[[ "$(tsh kubectl auth can-i create pods -n "${NAMESPACE}")" == yes ]]
[[ "$(tsh kubectl auth can-i delete pods -n "${NAMESPACE}")" == yes ]]
[[ "$(tsh kubectl get pvc "${MODEL_CACHE_CLAIM}" -n "${NAMESPACE}" -o jsonpath='{.status.phase}')" == Bound ]]
existing="$(tsh kubectl get pod,secret -n "${NAMESPACE}" -l "${SELECTOR}" -o name)"
[[ -z "${existing}" ]] || { echo "inventory run ID already exists: ${existing}" >&2; exit 1; }

tsh kubectl get secret "${PULL_SECRET_NAME}" -n "${PULL_SECRET_NAMESPACE}" -o json | python3 -c '
import json, sys
name, namespace, run_id = sys.argv[1:]
source = json.load(sys.stdin)
json.dump({
  "apiVersion": "v1", "kind": "Secret",
  "metadata": {"name": name, "namespace": namespace, "labels": {
    "app.kubernetes.io/managed-by": "codex",
    "fpm.nvidia.com/campaign": "glm52-aic-fpm-nvfp4-fp8-w4-w8-w16-b200-20260707",
    "fpm.nvidia.com/run-id": run_id}},
  "type": source["type"], "data": source["data"]}, sys.stdout)
' "${PULL_SECRET}" "${NAMESPACE}" "${RUN_ID}" | tsh kubectl create -f -
created=1

sed -e "s/__RUN_ID__/${RUN_ID}/g" \
  -e "s/__PULL_SECRET__/${PULL_SECRET}/g" \
  -e "s/__NAMESPACE__/${NAMESPACE}/g" \
  -e "s/__MODEL_CACHE_CLAIM__/${MODEL_CACHE_CLAIM}/g" \
  "${ROOT}/k8s/model_inventory.yaml.tpl" | tsh kubectl apply -f -

deadline=$((SECONDS + 1800))
while true; do
  phase="$(tsh kubectl get pod "${RUN_ID}" -n "${NAMESPACE}" -o jsonpath='{.status.phase}')"
  if [[ "${phase}" == Succeeded ]]; then
    break
  fi
  if [[ "${phase}" == Failed ]]; then
    echo "model inventory Pod failed" >&2
    exit 1
  fi
  (( SECONDS < deadline )) || { echo "model inventory timed out" >&2; exit 124; }
  sleep 5
done

tsh kubectl get pod "${RUN_ID}" -n "${NAMESPACE}" -o json > "${EVIDENCE_DIR}/pod.json"
tsh kubectl get events -n "${NAMESPACE}" --field-selector "involvedObject.name=${RUN_ID}" -o json > "${EVIDENCE_DIR}/events.json"
tsh kubectl logs "${RUN_ID}" -n "${NAMESPACE}" > "${EVIDENCE_DIR}/pod.log"
python3 - "${EVIDENCE_DIR}/pod.log" "${EVIDENCE_DIR}/inventory.json" <<'PY'
import json
import pathlib
import sys
text = pathlib.Path(sys.argv[1]).read_text()
begin = "MODEL_CACHE_INVENTORY_JSON_BEGIN\n"
end = "\nMODEL_CACHE_INVENTORY_JSON_END"
if text.count(begin) != 1 or text.count(end) != 1:
    raise SystemExit("inventory JSON markers are missing or ambiguous")
payload = text.split(begin, 1)[1].split(end, 1)[0]
value = json.loads(payload)
pathlib.Path(sys.argv[2]).write_text(json.dumps(value, indent=2) + "\n")
PY
capture_done=1
chmod -R a-w "${EVIDENCE_DIR}"
echo "model cache inventory captured: ${EVIDENCE_DIR}/inventory.json"
