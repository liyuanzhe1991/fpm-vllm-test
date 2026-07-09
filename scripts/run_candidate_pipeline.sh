#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CANDIDATE_ID="${CANDIDATE_ID:?CANDIDATE_ID is required}"
model_id="${CANDIDATE_ID%%__*}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

latest_attempt() {
  python3 - "${ROOT}" "${CANDIDATE_ID}" "$1" <<'PY'
import pathlib, re, sys
root, candidate, stage = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
values=[]
for path in (root / "runs" / candidate / stage).glob("attempt-*"):
    match=re.fullmatch(r"attempt-([1-9][0-9]*)", path.name)
    if match: values.append((int(match.group(1)), path.name))
if not values: raise SystemExit(f"no attempt found for {candidate} {stage}")
print(max(values)[1])
PY
}

latest_passed_attempt() {
  python3 - "${ROOT}" "${CANDIDATE_ID}" "$1" "${2:-}" <<'PY'
import hashlib, json, pathlib, re, sys
root, candidate, stage, budget = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
model=candidate.split('__',1)[0]
case_names={
    'probe': 'probe_10.json',
    'sampler_union': f'sampler_union_{budget}.json',
    'full': 'full_static_legal.json',
    'audit': 'audit_heldout_128.json',
}
current_case=root/'config'/'cases'/model/case_names[stage]
current_hash=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
campaign=json.load(open(root/'config'/'campaign.json'))
model_config=json.load(open(root/'config'/'models'/f'{model}.json'))
matrix=json.load(open(root/'manifests'/'matrix.json'))
matrix_item=next(item for item in matrix['candidates'] if item['candidate_id']==candidate)
expected_topology={
    'world_size': matrix_item['world_size'],
    'tensor_parallel_size': matrix_item['tensor_parallel_size'],
    'pipeline_parallel_size': matrix_item['pipeline_parallel_size'],
    'data_parallel_size': matrix_item['data_parallel_size'],
    'expert_parallel_enabled': matrix_item['expert_parallel_enabled'],
    'nodes': matrix_item['nodes'],
    'gpus_per_node': matrix_item['gpus_per_node'],
}
expected_implementation={
    'scheduler_sha256': current_hash(root/'scheduler'/'explicit_case_scheduler.py'),
    'runtime_entrypoint_sha256': current_hash(root/'scheduler'/'run_engine.sh'),
    'validator_sha256': current_hash(root/'src'/'fpm_campaign'/'validation.py'),
    'case_contract_sha256': current_hash(root/'src'/'fpm_campaign'/'cases.py'),
    'runtime_api_contract_sha256': current_hash(root/'config'/'runtime_api_contract.json'),
    'k8s_template_sha256': current_hash(root/'k8s'/'run.yaml.tpl'),
    'model_config_sha256': current_hash(root/'config'/'models'/f'{model}.json'),
    'campaign_config_sha256': current_hash(root/'config'/'campaign.json'),
}
override_path=root/'config'/'candidate_runtime_overrides.json'
if override_path.exists():
    override_config=json.load(open(override_path))
    if candidate in (override_config.get('candidates') or {}):
        expected_implementation['candidate_runtime_overrides_sha256']=current_hash(override_path)
values=[]
for manifest in (root / "derived" / candidate / stage).glob("attempt-*/postprocess-manifest.json"):
    match=re.fullmatch(r"attempt-([1-9][0-9]*)", manifest.parent.name)
    if not match: continue
    value=json.load(open(manifest))
    if value.get('status') != 'passed': continue
    spec_path=root/'runs'/candidate/stage/manifest.parent.name/'control'/'run-spec.json'
    spec=json.load(open(spec_path))
    if spec.get('implementation') != expected_implementation: continue
    if spec.get('case_config',{}).get('sha256') != current_hash(current_case): continue
    if spec.get('image') != campaign['runtime']['image']: continue
    if spec.get('topology') != expected_topology: continue
    if spec.get('model',{}).get('model_path') != model_config['model_path']: continue
    if spec.get('model',{}).get('checkpoint_bytes') != model_config['checkpoint_bytes']: continue
    values.append((int(match.group(1)), manifest.parent.name))
if values: print(max(values)[1])
PY
}

ensure_stage() {
  local stage="$1" budget="${2:-68}"
  LAST_ATTEMPT="$(latest_passed_attempt "${stage}" "${budget}")"
  if [[ -n "${LAST_ATTEMPT}" ]]; then
    echo "reusing passed stage candidate=${CANDIDATE_ID} stage=${stage} attempt=${LAST_ATTEMPT}"
    return
  fi
  CANDIDATE_ID="${CANDIDATE_ID}" STAGE="${stage}" BUDGET="${budget}" \
    "${ROOT}/scripts/run_candidate_stage.sh"
  LAST_ATTEMPT="$(latest_attempt "${stage}")"
}

refine_high_cv_once() {
  local source_stage="$1" source_attempt="$2" source_cases="$3"
  local source_derived="${ROOT}/derived/${CANDIDATE_ID}/${source_stage}/${source_attempt}"
  local base="${source_derived}/aggregate.json"
  local rerun_cases="${source_derived}/cv-rerun-cases.json"
  local merged="${source_derived}/aggregate-cv-merged.json"
  if [[ -s "${merged}" ]]; then
    REFINED_AGGREGATE="${merged}"
    return
  fi
  python3 -m fpm_campaign.cv generate \
    --aggregate "${base}" --config "${source_cases}" --output "${rerun_cases}"
  if [[ ! -s "${rerun_cases}" ]]; then
    REFINED_AGGREGATE="${base}"
    return
  fi
  local rerun_attempt
  rerun_attempt="$(python3 - "${ROOT}" "${CANDIDATE_ID}" "${rerun_cases}" <<'PY'
import hashlib, json, pathlib, re, sys
root, candidate, wanted = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
source_run=json.load(open(wanted))['cv_rerun']['source_run_id']
values=[]
for aggregate in (root/'derived'/candidate/'cv_rerun').glob('attempt-*/aggregate.json'):
    match=re.fullmatch(r'attempt-([1-9][0-9]*)', aggregate.parent.name)
    cases=root/'runs'/candidate/'cv_rerun'/aggregate.parent.name/'raw'/'cases.json'
    if not match or not cases.exists(): continue
    value=json.load(open(cases))
    if (value.get('cv_rerun') or {}).get('source_run_id') == source_run:
        values.append((int(match.group(1)), aggregate.parent.name))
if values: print(max(values)[1])
PY
)"
  if [[ -z "${rerun_attempt}" ]]; then
    CANDIDATE_ID="${CANDIDATE_ID}" STAGE=cv_rerun CASE_FILE="${rerun_cases}" \
      CAPACITY_FILE="${source_cases}" "${ROOT}/scripts/run_candidate_stage.sh"
    rerun_attempt="$(latest_attempt cv_rerun)"
  else
    echo "reusing CV rerun candidate=${CANDIDATE_ID} source=${source_stage}/${source_attempt} attempt=${rerun_attempt}"
  fi
  python3 -m fpm_campaign.cv merge \
    --base "${base}" \
    --rerun "${ROOT}/derived/${CANDIDATE_ID}/cv_rerun/${rerun_attempt}/aggregate.json" \
    --output "${merged}"
  REFINED_AGGREGATE="${merged}"
}

# Stage 1: a successful probe must pass both backend-marker and projected-time
# gates before the pipeline allocates more GPU time.
ensure_stage probe
probe_attempt="${LAST_ATTEMPT}"
probe_derived="${ROOT}/derived/${CANDIDATE_ID}/probe/${probe_attempt}"
read -r budget validation_stage < <(python3 - "${probe_derived}" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
cap=json.load(open(root/'capability.json'))
timing=json.load(open(root/'timing-policy.json'))
if cap['status'] != 'passed': raise SystemExit('capability gate failed')
if timing['status'] != 'ready': raise SystemExit('timing gate blocked')
print(timing['sparse']['selected_budget'], timing['validation']['selected_mode'])
PY
)

# Stage 2: collect the union once, then derive equal-budget primary,
# linear-stride, and Halton-only samples without repeated model initialization.
ensure_stage sampler_union "${budget}"
union_attempt="${LAST_ATTEMPT}"
union_cases="${ROOT}/config/cases/${model_id}/sampler_union_${budget}.json"
refine_high_cv_once sampler_union "${union_attempt}" "${union_cases}"
union_aggregate="${REFINED_AGGREGATE}"
union_spec="${ROOT}/runs/${CANDIDATE_ID}/sampler_union/${union_attempt}/control/run-spec.json"
if [[ "${union_aggregate}" != */aggregate.json ]]; then
  python3 "${ROOT}/scripts/postprocess_stage.py" \
    --run-spec "${union_spec}" --aggregate "${union_aggregate}"
fi

# Stage 3: run either the full AIC-derived legal grid or the independently
# frozen 128-point audit selected by the probe projection.
ensure_stage "${validation_stage}"
validation_attempt="${LAST_ATTEMPT}"
if [[ "${validation_stage}" == full ]]; then
  validation_case_name=full_static_legal
else
  validation_case_name=audit_heldout_128
fi
validation_cases="${ROOT}/config/cases/${model_id}/${validation_case_name}.json"
refine_high_cv_once "${validation_stage}" "${validation_attempt}" "${validation_cases}"
validation_aggregate="${REFINED_AGGREGATE}"

# Stage 4: evaluate all equal-budget sampling methods with frozen statistical
# predictors.  Validation overlaps are excluded inside analysis.py.
subset_dir="${ROOT}/derived/${CANDIDATE_ID}/sampler_union/${union_attempt}/subsets"
accuracy_dir="${ROOT}/derived/${CANDIDATE_ID}/accuracy/${validation_stage}-budget${budget}"
python3 -m fpm_campaign.analysis \
  --training "anchors_halton_workload_maximin=${subset_dir}/anchors_halton_workload_maximin_${budget}.json" \
  --training "linear_stride=${subset_dir}/linear_stride_${budget}.json" \
  --training "halton_only=${subset_dir}/halton_only_${budget}.json" \
  --validation "${validation_aggregate}" \
  --validation-config "${validation_cases}" \
  --output-dir "${accuracy_dir}"

set +e
python3 - "${accuracy_dir}/accuracy.json" <<'PY'
import json, sys
value=json.load(open(sys.argv[1]))['primary']
if not value['overall_pass']:
    raise SystemExit('accuracy or measurement-quality gate failed; see accuracy.json')
print('FPM_ACCURACY_GATE_PASS')
PY
accuracy_status=$?
set -e

if (( accuracy_status == 0 )); then
  python3 -m fpm_campaign.aic_export \
    --aggregate "${subset_dir}/anchors_halton_workload_maximin_${budget}.json" \
    --run-spec "${union_spec}" \
    --output-dir "${accuracy_dir}/aic-export-primary"
  echo "FPM_CANDIDATE_PIPELINE_COMPLETE candidate=${CANDIDATE_ID} accuracy_gate=passed"
fi

python3 "${ROOT}/scripts/generate_report.py"
python3 "${ROOT}/scripts/inventory_assets.py"
exit "${accuracy_status}"
