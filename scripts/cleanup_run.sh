#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAMESPACE="${NAMESPACE:-yuanli-aic}"
RUN_ID="${RUN_ID:?RUN_ID is required}"
SELECTOR="fpm.nvidia.com/run-id=${RUN_ID}"
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY NO_PROXY all_proxy https_proxy http_proxy no_proxy

if ! [[ "${RUN_ID}" =~ ^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$ ]]; then
  echo "invalid RUN_ID: ${RUN_ID}" >&2
  exit 2
fi

tsh kubectl delete leaderworkerset -n "${NAMESPACE}" "${RUN_ID}" --ignore-not-found --wait=true
tsh kubectl delete job,pod,service -n "${NAMESPACE}" -l "${SELECTOR}" --ignore-not-found --wait=true
tsh kubectl delete dynamoworkermetadatas.nvidia.com -n "${NAMESPACE}" -l "${SELECTOR}" --ignore-not-found --wait=true
tsh kubectl delete configmap,secret,role,rolebinding -n "${NAMESPACE}" -l "${SELECTOR}" --ignore-not-found --wait=true

remaining="$(tsh kubectl get leaderworkerset,job,pod,service,configmap,secret,role,rolebinding,dynamoworkermetadatas.nvidia.com \
  -n "${NAMESPACE}" -l "${SELECTOR}" -o name)"
if [[ -n "${remaining}" ]]; then
  echo "cleanup incomplete for ${RUN_ID}:" >&2
  echo "${remaining}" >&2
  exit 1
fi
mkdir -p "${ROOT}/inventory/cleanup"
proof="${ROOT}/inventory/cleanup/${RUN_ID}.txt"
temporary="$(mktemp)"
printf '%s\n' "run_id=${RUN_ID}" "verified_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" "remaining=0" > "${temporary}"
if [[ -e "${proof}" ]]; then
  # A repeated verification may have a different timestamp. Preserve the first
  # immutable proof rather than rewriting history.
  rm -f "${temporary}"
else
  mv "${temporary}" "${proof}"
  chmod a-w "${proof}"
fi
echo "cleanup verified: no resources remain for ${RUN_ID}"
