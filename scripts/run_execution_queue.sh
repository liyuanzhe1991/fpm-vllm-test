#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "${CONFIRM_FPM_CAMPAIGN:-}" == yes ]] || {
  echo "refusing to allocate cluster resources; set CONFIRM_FPM_CAMPAIGN=yes" >&2
  exit 2
}
limit="${MAX_CANDIDATES:-0}"
candidates=()
while IFS= read -r candidate; do
  [[ -n "${candidate}" ]] && candidates+=("${candidate}")
done < <(python3 - "${ROOT}/manifests/execution_queue.json" <<'PY'
import json, sys
for item in json.load(open(sys.argv[1]))['entries']:
    if item['status'] == 'pending_runtime_gates':
        print(item['candidate_id'])
PY
)

completed=0
for candidate in "${candidates[@]}"; do
  if (( limit > 0 && completed >= limit )); then
    break
  fi
  echo "campaign candidate start: ${candidate}"
  CANDIDATE_ID="${candidate}" "${ROOT}/scripts/run_candidate_pipeline.sh"
  completed=$((completed + 1))
  echo "campaign candidate complete: ${candidate}"
done

python3 "${ROOT}/scripts/generate_report.py"
python3 "${ROOT}/scripts/inventory_assets.py"
echo "FPM_EXECUTION_QUEUE_COMPLETE candidates=${completed}"
