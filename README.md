# GLM-5.2 FPM campaign (no prefill past KV)

This repository is a reproducible snapshot of the GLM-5.2 Forward Pass Model
(FPM) campaign on NVIDIA B200 GPUs. It contains the collection code, frozen
configuration, AIC-derived candidate and sparse point designs, interpolation
and validation code, derived results, and HTML reports.

## Scope boundary

This is deliberately the **no-prefill-past-KV** campaign:

- Prefill candidates come from AIC context shapes, but the AIC `(B,S,P)` domain
  is projected to `(B,S,P=0)` and de-duplicated over `P`.
- Decode candidates preserve AIC generation shapes as `(B,S=1,P)`.
- The vLLM Engine is started with `--no-enable-prefix-caching`.
- Prefill prefix caching and the later Dynamo PR 11150 experiment are not part
  of this repository.

The frozen campaign covers GLM-5.2 NVFP4 and FP8 checkpoints, B200 world sizes
4/8/16, representative TP/TEP/DEP/PP configurations, and Attention/MoE/
communication backend variants. The configuration remains the source of truth
for what was eligible, blocked, completed, or incomplete.

## Repository contents

- `scheduler/`: the explicit-case Scheduler subclass and Engine entrypoint.
- `src/fpm_campaign/`: case contracts, matrix generation, collection
  post-processing, interpolation, validation, and reporting.
- `scripts/`: deterministic design, cluster execution, cleanup, and report tools.
- `config/`: model, backend, case, capacity, and runtime contracts.
- `manifests/`: frozen sampling, validation, matrix, and queue designs.
- `derived/`: compact post-processed experiment evidence and accuracy results.
- `reports/`: human-readable HTML reports and machine-readable summaries.
- `provenance/`: the observed shared-model-cache inventory used to verify the
  AIC/checkpoint architecture mapping.
- `data/raw-runs-manifest.json`: hashes for the separately stored raw run evidence.
- `external/aiconfigurator`: Git submodule pinned by `config/aic_fpm_contract.json`.
- `vendor/aic-overlay/`: three explicit GLM-5.2 case/config additions used by
  the original campaign but not present in the pinned public AIC commit.

Raw `runs/` are intentionally excluded from Git because they contain 3,250
files and about 851 MiB of logs and Kubernetes evidence. They remain read-only
in the source campaign and are independently verifiable with the checked-in
content manifest; see [docs/reproduction.md](docs/reproduction.md).

## Local verification

Python 3.11 or newer is required.

```bash
git clone --recurse-submodules <repo-url> glm52-fpm-no-pastkv
cd glm52-fpm-no-pastkv
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
bash scripts/setup_aic_overlay.sh
bash scripts/run_tests.sh
python scripts/preflight.py --all
```

For an existing clone without the submodule:

```bash
git submodule update --init --recursive
bash scripts/setup_aic_overlay.sh
```

The primary current status report is
[`reports/glm52-modeling-progress-report.html`](reports/glm52-modeling-progress-report.html).
It should be read together with its JSON summary; incomplete rows are not
silently promoted to successful experiments.

## Rebuilding the deterministic design

Run these commands in a disposable clone or worktree because they regenerate
frozen JSON outputs and update generation timestamps:

```bash
python scripts/propose_aic_attention_sampling.py
python scripts/bootstrap_campaign.py
python scripts/build_modeling_v2_matrix.py
python scripts/plan_execution_queue.py
bash scripts/run_tests.sh
python scripts/preflight.py --all
```

The point selector never reads latency labels. It performs AIC candidate
filtering, forced anchors, Halton projection, workload-space maximin, and then
capacity-aware deterministic repair. The methodology is described in
[docs/reproduction.md](docs/reproduction.md).

`setup_aic_overlay.sh` is intentionally explicit: it verifies the public AIC
base commit, refuses to overwrite conflicting local edits, and then installs
the exact three overlay files whose hashes are checked by preflight. This
campaign must not be described as reproducible from the public AIC commit alone.

## Cluster execution

Cluster execution requires Teleport access, the configured Kubernetes CRDs,
the shared model-cache PVC, and permission to copy the configured image-pull
secret. No secret data is stored in this repository. Before launch, review
`config/campaign.json` and the cleanup contract in `scripts/cleanup_run.sh`.

An eligible candidate is executed with:

```bash
tsh login --proxy=nv-prd-dgxc.teleport.sh:443
tsh kube login dynamo-nscale-dev-cluster
export CANDIDATE_ID='<candidate-id-from-manifests/fpm_modeling_v2_matrix.json>'
bash scripts/run_modeling_v2_candidate.sh
```

The runner performs probe, capacity repair, sparse collection, held-out audit,
interpolation validation, evidence download, and owned-resource cleanup. Every
created resource is labeled by `fpm.nvidia.com/run-id`; interruption and failure
paths preserve diagnostics before invoking cleanup.

The pinned runtime image and every CUDA Graph setting are in
`config/campaign.json`. Do not substitute an image tag without recording a new
campaign: the frozen image digest is part of the experiment identity.
