#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MATRIX_FILE="${FPM_MATRIX_PATH:-${ROOT}/manifests/matrix.json}"
[[ -f "${MATRIX_FILE}" ]] || { echo "matrix not found: ${MATRIX_FILE}" >&2; exit 1; }
CANDIDATE_ID="${CANDIDATE_ID:?CANDIDATE_ID is required}"
STAGE="${STAGE:?STAGE is required}"
model_id="${CANDIDATE_ID%%__*}"
if [[ -z "${BUDGET:-}" ]]; then
  BUDGET="$(python3 - "${ROOT}/manifests/sampling_design.json" "${ROOT}/config/models/${model_id}.json" <<'PY'
import json, sys
design=json.load(open(sys.argv[1]))
model=json.load(open(sys.argv[2]))
source_model_id=model.get("aic_case_source_model_id", model["model_id"])
print(design["models"][source_model_id]["selected_budget"])
PY
)"
fi
case "${STAGE}" in
  probe) case_file="${ROOT}/config/cases/${model_id}/probe_10.json" ;;
  profile) case_file="${ROOT}/config/cases/${model_id}/probe_10.json" ;;
  correctness) case_file="${ROOT}/config/cases/${model_id}/probe_10.json" ;;
  sparse) case_file="${ROOT}/config/cases/${model_id}/anchors_halton_workload_maximin_${BUDGET}.json" ;;
  sampler_union) case_file="${ROOT}/config/cases/${model_id}/sampler_union_${BUDGET}.json" ;;
  sampler_comparison)
    method="${METHOD:?METHOD is required for sampler_comparison}"
    case_file="${ROOT}/config/cases/${model_id}/${method}_${BUDGET}.json"
    ;;
  full) case_file="${ROOT}/config/cases/${model_id}/full_static_legal.json" ;;
  audit) case_file="${ROOT}/config/cases/${model_id}/heldout_primary.json" ;;
  cv_rerun) case_file="${CASE_FILE:?CASE_FILE is required for cv_rerun}" ;;
  aligned_validation) case_file="${CASE_FILE:?CASE_FILE is required for aligned_validation}" ;;
  decode_probe) case_file="${CASE_FILE:?CASE_FILE is required for decode_probe}" ;;
  decode_sparse) case_file="${CASE_FILE:?CASE_FILE is required for decode_sparse}" ;;
  decode_audit) case_file="${CASE_FILE:?CASE_FILE is required for decode_audit}" ;;
  *) echo "unsupported stage: ${STAGE}" >&2; exit 2 ;;
esac
case_file="${CASE_FILE:-${case_file}}"
[[ -f "${case_file}" ]] || { echo "case config not found: ${case_file}" >&2; exit 1; }
capacity_file="${CAPACITY_FILE:-${ROOT}/config/cases/${model_id}/full_static_legal.json}"
[[ -f "${capacity_file}" ]] || { echo "capacity config not found: ${capacity_file}" >&2; exit 1; }

attempt=1
while [[ -e "${ROOT}/runs/${CANDIDATE_ID}/${STAGE}/attempt-${attempt}" ]]; do
  attempt=$((attempt + 1))
done
attempt_id="attempt-${attempt}"
short_model="${model_id//_/-}"
mode="$(python3 - "${MATRIX_FILE}" "${CANDIDATE_ID}" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
matches=[x for x in d["candidates"] if x["candidate_id"]==sys.argv[2]]
if len(matches)!=1: raise SystemExit("candidate not found")
x=matches[0]
if x["static_assessment"]["status"]=="blocked": raise SystemExit(f"candidate statically blocked: {x['static_assessment']['blocking_reasons']}")
print(f"{x['mode']}{x['world_size']}")
PY
)"
timestamp="$(date -u +%Y%m%dt%H%M%Sz)"
stage_slug="${STAGE//_/-}"
candidate_hash="$(printf '%s' "${CANDIDATE_ID}" | shasum -a 256 | cut -c1-6)"
run_id="fpm-${short_model}-${mode}-${candidate_hash}-${stage_slug}-a${attempt}-${timestamp}"
# LWS uses the run ID as the leader Pod name, then derives a worker
# controller-revision label by appending ``-0-`` plus a 10-character hash.
# Keep the owned prefix at most 50 characters so the derived value remains a
# valid Kubernetes label (50 + 3 + 10 = 63).  The previous 52-character cap
# was sufficient for single-node groups but made every multi-node worker Pod
# fail admission with a 65-character label.
run_id="${run_id:0:50}"
run_id="${run_id%-}"
control="${ROOT}/runs/${CANDIDATE_ID}/${STAGE}/${attempt_id}/control"
spec="${control}/run-spec.json"
mkdir -p "${control}"
python3 "${ROOT}/scripts/make_run_spec.py" \
  --candidate "${CANDIDATE_ID}" --stage "${STAGE}" --cases "${case_file}" \
  --run-id "${run_id}" --attempt "${attempt_id}" --output "${spec}" \
  --matrix "${MATRIX_FILE}"
controller_log="${control}/controller.log"
set +e
RUN_SPEC="${spec}" CASE_FILE="${case_file}" CAPACITY_FILE="${capacity_file}" \
  "${ROOT}/scripts/execute_stage.sh" \
  > >(tee "${controller_log}") 2>&1
execute_status=$?
set -e
if (( execute_status != 0 )); then
  python3 "${ROOT}/scripts/record_attempt_failure.py" \
    --run-spec "${spec}" --exit-code "${execute_status}" \
    --controller-log "${controller_log}"
  exit "${execute_status}"
fi
python3 "${ROOT}/scripts/postprocess_stage.py" --run-spec "${spec}"
