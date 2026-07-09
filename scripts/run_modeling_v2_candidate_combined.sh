#!/usr/bin/env bash
set -Eeuo pipefail

# Validation-only fast path: collect the capacity-eligible AIC phase domain in
# one Engine, then split the immutable aggregate into the already-frozen sparse
# and held-out coordinate sets.  Held-out labels are not used by selection.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MATRIX="${FPM_MATRIX_PATH:-${ROOT}/manifests/fpm_modeling_v2_matrix.json}"
CANDIDATE_ID="${CANDIDATE_ID:?CANDIDATE_ID is required}"
export FPM_MATRIX_PATH="${MATRIX}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

one_match() {
  python3 - "$1" <<'PY'
import glob, sys
rows=glob.glob(sys.argv[1])
if len(rows) != 1: raise SystemExit(f"expected one match for {sys.argv[1]}, got {rows}")
print(rows[0])
PY
}

read -r model mode world phase backend status < <(python3 - "${MATRIX}" "${CANDIDATE_ID}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
rows=[x for x in d["candidates"] if x["candidate_id"] == sys.argv[2]]
if len(rows) != 1: raise SystemExit("candidate not found or ambiguous")
x=rows[0]
print(x["model_id"], x["mode"], x["world_size"], x["phase"],
      x["backend_variant"]["id"], x["static_assessment"]["status"])
PY
)
if [[ "${status}" == blocked ]]; then
  echo "candidate statically blocked: ${CANDIDATE_ID}" >&2
  exit 42
fi

accuracy_dir="${ROOT}/derived/${CANDIDATE_ID}/accuracy/${phase}-capacity-frozen"
accuracy_file="${accuracy_dir}/accuracy.json"
if [[ -s "${accuracy_file}" ]] && python3 - "${accuracy_file}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
raise SystemExit(0 if d.get("primary", {}).get("overall_pass") is True else 1)
PY
then
  echo "candidate already has passing frozen accuracy: ${CANDIDATE_ID}"
  exit 0
fi

phase_dir="${ROOT}/config/experiments/fpm_modeling_v2/${model}/${phase}_only"
full="$(one_match "${phase_dir}/${phase}_only_full_*.json")"
sparse_design="$(one_match "${phase_dir}/${phase}_only_sparse_*.json")"
probe="$(one_match "${phase_dir}/${phase}_only_probe_*.json")"
capacity_dir="${ROOT}/config/experiments/fpm_modeling_v2/runtime_capacity/${model}/${mode}/w${world}/${phase}/${backend}"
discovery_probe="${capacity_dir}/${phase}_capacity_discovery_probe.json"
python3 "${ROOT}/scripts/build_capacity_discovery_case.py" \
  --root "${ROOT}" --input "${probe}" --output "${discovery_probe}"

latest_passed_attempt() {
  local stage="$1"
  python3 - "${ROOT}" "${CANDIDATE_ID}" "${stage}" <<'PY'
import pathlib, sys
base=pathlib.Path(sys.argv[1])/"derived"/sys.argv[2]/sys.argv[3]
rows=[]
for p in base.glob("attempt-*/aggregate.json"):
    try: n=int(p.parent.name.split("-",1)[1])
    except ValueError: continue
    rows.append((n,p.parent.name))
if not rows: raise SystemExit(1)
print(max(rows)[1])
PY
}

run_stage_if_missing() {
  local stage="$1" cases="$2" capacity="$3"
  if latest_passed_attempt "${stage}" >/dev/null 2>&1; then
    echo "stage already has validated evidence: ${stage} $(latest_passed_attempt "${stage}")"
    return
  fi
  CANDIDATE_ID="${CANDIDATE_ID}" STAGE="${stage}" CASE_FILE="${cases}" \
    CAPACITY_FILE="${capacity}" "${ROOT}/scripts/run_candidate_stage.sh"
}

run_stage_if_missing probe "${discovery_probe}" "${full}"
probe_attempt="$(latest_passed_attempt probe)"
python3 "${ROOT}/scripts/repair_phase_capacity.py" \
  --root "${ROOT}" --candidate "${CANDIDATE_ID}" \
  --probe-attempt "${probe_attempt}" --phase "${phase}" \
  --full "${full}" --sparse "${sparse_design}" --output-dir "${capacity_dir}"

formal_sparse="$(one_match "${capacity_dir}/${phase}_capacity_sparse_*.json")"
heldout="$(one_match "${capacity_dir}/${phase}_capacity_heldout_*.json")"
eligible_full="$(one_match "${capacity_dir}/${phase}_capacity_eligible_full_*.json")"

# The selection and validation sets are frozen before this collection.  Their
# union is exactly the eligible phase domain, so one Engine can measure both.
run_stage_if_missing full "${eligible_full}" "${eligible_full}"
full_attempt="$(latest_passed_attempt full)"
full_aggregate="${ROOT}/derived/${CANDIDATE_ID}/full/${full_attempt}/aggregate.json"
split_dir="${ROOT}/derived/${CANDIDATE_ID}/combined-validation/${full_attempt}"
mkdir -p "${split_dir}"
python3 -m fpm_campaign.subset \
  --aggregate "${full_aggregate}" --config "${formal_sparse}" \
  --output "${split_dir}/sparse-aggregate.json"
python3 -m fpm_campaign.subset \
  --aggregate "${full_aggregate}" --config "${heldout}" \
  --output "${split_dir}/heldout-aggregate.json"

python3 -m fpm_campaign.analysis \
  --root "${ROOT}" \
  --training "anchors_halton_workload_maximin=${split_dir}/sparse-aggregate.json" \
  --validation "${split_dir}/heldout-aggregate.json" \
  --validation-config "${heldout}" \
  --method-freeze-status frozen_before_validation \
  --measurement-quality-policy record_only_not_an_acceptance_gate \
  --output-dir "${accuracy_dir}"

python3 - "${accuracy_file}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
print(json.dumps({
  "candidate_id": d["candidate_id"],
  "collection_mode": "single_engine_eligible_union_then_frozen_coordinate_split",
  "active_phases": d["active_phases"],
  "primary": d["primary"],
}, indent=2))
raise SystemExit(0 if d["primary"]["overall_pass"] else 3)
PY
