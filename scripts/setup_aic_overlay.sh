#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AIC_ROOT="${AIC_REPO:-${ROOT}/external/aiconfigurator}"
OVERLAY_ROOT="${ROOT}/vendor/aic-overlay"
EXPECTED_COMMIT="2cd0c07f2dd8ef0efa7e3ba4cfafe04d7b087413"

[[ -d "${AIC_ROOT}/.git" || -f "${AIC_ROOT}/.git" ]] || {
  echo "AIC submodule is missing; run git submodule update --init --recursive" >&2
  exit 1
}
actual_commit="$(git -C "${AIC_ROOT}" rev-parse HEAD)"
[[ "${actual_commit}" == "${EXPECTED_COMMIT}" ]] || {
  echo "AIC commit mismatch: expected ${EXPECTED_COMMIT}, got ${actual_commit}" >&2
  exit 1
}

files=(
  "collector/cases/models/GlmMoeDsaForCausalLM_cases.yaml"
  "src/aiconfigurator/model_configs/nvidia--GLM-5.2-NVFP4_config.json"
  "src/aiconfigurator/model_configs/zai-org--GLM-5.2-FP8_config.json"
)

for relative in "${files[@]}"; do
  source="${OVERLAY_ROOT}/${relative}"
  destination="${AIC_ROOT}/${relative}"
  [[ -f "${source}" ]] || { echo "overlay source missing: ${source}" >&2; exit 1; }
  if [[ -e "${destination}" ]] && ! cmp -s "${source}" "${destination}"; then
    if ! git -C "${AIC_ROOT}" cat-file -e "HEAD:${relative}" 2>/dev/null \
      || ! git -C "${AIC_ROOT}" diff --quiet -- "${relative}"; then
      echo "refusing to replace locally modified AIC file: ${destination}" >&2
      exit 1
    fi
  fi
  mkdir -p "$(dirname "${destination}")"
  cp "${source}" "${destination}"
  cmp -s "${source}" "${destination}" || {
    echo "overlay verification failed: ${relative}" >&2
    exit 1
  }
done

echo "AIC GLM-5.2 overlay applied to ${EXPECTED_COMMIT}"
