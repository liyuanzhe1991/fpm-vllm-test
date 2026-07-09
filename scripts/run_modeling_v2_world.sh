#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MATRIX="${FPM_MATRIX_PATH:-${ROOT}/manifests/fpm_modeling_v2_matrix.json}"
WORLD_SIZE="${WORLD_SIZE:?WORLD_SIZE is required}"
BACKEND_VARIANT="${BACKEND_VARIANT:-baseline_auto}"
MODEL_ID="${MODEL_ID:-}"
MODE="${MODE:-}"
PHASE="${PHASE:-}"
VALIDATION_MODE="${VALIDATION_MODE:-split_engine}"
LOG_DIR="${ROOT}/execution/fpm_modeling_v2/w${WORLD_SIZE}/${BACKEND_VARIANT}"
mkdir -p "${LOG_DIR}"
export FPM_MATRIX_PATH="${MATRIX}"

case "${VALIDATION_MODE}" in
  split_engine)
    runner="${ROOT}/scripts/run_modeling_v2_candidate.sh"
    ;;
  combined)
    runner="${ROOT}/scripts/run_modeling_v2_candidate_combined.sh"
    ;;
  *)
    echo "unsupported VALIDATION_MODE=${VALIDATION_MODE}; expected split_engine or combined" >&2
    exit 2
    ;;
esac

candidates=()
while IFS= read -r candidate; do
  candidates+=("${candidate}")
done < <(python3 - "${MATRIX}" "${WORLD_SIZE}" "${BACKEND_VARIANT}" "${MODEL_ID}" "${MODE}" "${PHASE}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1])); world=int(sys.argv[2]); backend=sys.argv[3]
model, mode, phase = sys.argv[4:7]
rows=[x for x in d["candidates"] if x["world_size"]==world and x["backend_variant"]["id"]==backend]
if model:
    rows=[x for x in rows if x["model_id"] == model]
if mode:
    rows=[x for x in rows if x["mode"] == mode]
if phase:
    rows=[x for x in rows if x["phase"] == phase]
for x in sorted(rows, key=lambda y:(y["model_id"], y["mode"], y["phase"])):
    print(x["candidate_id"])
PY
)

failed=0
for candidate in "${candidates[@]}"; do
  slug="$(printf '%s' "${candidate}" | shasum -a 256 | cut -c1-12)"
  log="${LOG_DIR}/${slug}.log"
  echo "FPM_V2_CANDIDATE_START ${candidate}" | tee -a "${LOG_DIR}/world.log"
  CANDIDATE_ID="${candidate}" "${runner}" \
    > >(tee "${log}") 2>&1
  rc=$?
  if (( rc == 0 )); then
    outcome=passed
  elif (( rc == 42 )); then
    outcome=statically_blocked_or_no_cluster_capacity
  else
    outcome=failed
    failed=$((failed + 1))
  fi
  printf 'FPM_V2_CANDIDATE_END status=%s exit=%d candidate=%s\n' \
    "${outcome}" "${rc}" "${candidate}" | tee -a "${LOG_DIR}/world.log"
done

exit "${failed}"
