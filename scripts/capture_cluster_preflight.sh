#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SPEC="${RUN_SPEC:?RUN_SPEC is required}"
snapshot="${SNAPSHOT_ID:-$(date -u +%Y%m%dt%H%M%Sz)}"
output="${ROOT}/inventory/cluster/${snapshot}"
[[ ! -e "${output}" ]] || { echo "cluster snapshot already exists: ${output}" >&2; exit 1; }
mkdir -p "${output}"
cp "${RUN_SPEC}" "${output}/run-spec.json"
set +e
RUN_SPEC="${output}/run-spec.json" OUTPUT="${output}/preflight.json" \
  "${ROOT}/scripts/cluster_preflight.sh" > "${output}/preflight.log" 2>&1
status=$?
set -e
chmod -R a-w "${output}"
echo "cluster preflight captured: ${output}/preflight.json status=${status}"
exit "${status}"
