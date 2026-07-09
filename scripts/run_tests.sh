#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
python3 -m py_compile src/fpm_campaign/*.py scheduler/explicit_case_scheduler.py scripts/*.py tests/*.py
bash -n scripts/*.sh scheduler/run_engine.sh
python3 -m unittest discover -s tests -v
