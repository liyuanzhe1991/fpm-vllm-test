#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAMESPACE="${NAMESPACE:-yuanli-aic}"
CAMPAIGN_ID="${CAMPAIGN_ID:-$(python3 - "${ROOT}/config/campaign.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["campaign_id"])
PY
)}"
SELECTOR="fpm.nvidia.com/campaign=${CAMPAIGN_ID}"
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY NO_PROXY all_proxy https_proxy http_proxy no_proxy

remaining="$(tsh kubectl get \
  leaderworkerset,job,pod,service,configmap,secret,role,rolebinding,dynamoworkermetadatas.nvidia.com \
  -n "${NAMESPACE}" -l "${SELECTOR}" -o name)"
if [[ -n "${remaining}" ]]; then
  echo "campaign cleanup verification failed:" >&2
  echo "${remaining}" >&2
  exit 1
fi
timestamp="$(date -u +%Y%m%dt%H%M%Sz)"
proof="${ROOT}/inventory/cleanup/campaign-zero-residue-${timestamp}.txt"
printf '%s\n' \
  "campaign_id=${CAMPAIGN_ID}" \
  "namespace=${NAMESPACE}" \
  "verified_at=${timestamp}" \
  "remaining=0" > "${proof}"
chmod a-w "${proof}"
echo "campaign cleanup verified: ${proof}"
