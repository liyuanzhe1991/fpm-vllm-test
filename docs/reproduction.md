# Reproduction and evidence contract

## 1. What can be reproduced locally

Local reproduction validates the finite AIC candidate domain, the no-past-KV
projection, sampling budgets, model/checkpoint mapping, topology/backend matrix,
case schemas, interpolation code, report generation, and cleanup invariants.
It does not claim to reproduce B200 latency without access to the frozen runtime
image, model cache, and cluster.

The AIC dependency is pinned to commit
`2cd0c07f2dd8ef0efa7e3ba4cfafe04d7b087413`. The proposal generator records the
commit and SHA-256 of every AIC/campaign input. `scripts/preflight.py --all`
recomputes those hashes and fails on source drift.

The original campaign also used three GLM-5.2 additions that were uncommitted in
the AIC working tree: one model-case YAML update and two model-config JSON files.
Their exact content is preserved under `vendor/aic-overlay/`. Apply it with
`bash scripts/setup_aic_overlay.sh`; the script verifies the public base commit
and refuses to overwrite unrelated local changes. This overlay is part of the
experiment identity and is not claimed to be available in upstream AIC at the
pinned commit.

## 2. Candidate and sparse point construction

The candidate domain comes only from AIC's vLLM DSA attention cases:

- Prefill: AIC context `(B,S,P)` is projected to `(B,S,P=0)`, then duplicate
  `(B,S)` points are removed.
- Decode: AIC generation `(B,KV)` becomes `(B,S=1,P=KV)`.
- AIC token-budget constraints are applied before selection.

Each phase has a budget of 48 points and the total budget may not exceed half
of the 306-point candidate domain. Selection is latency-independent:

1. Forced anchors cover global corners, short-length landmarks, and batch-wise
   legal lower/upper boundaries.
2. Halton base `(2,3)` targets are projected to the nearest unselected AIC point.
3. Maximin fills remaining budget at the largest uncovered distance in the
   normalized workload coordinates
   `log2(B)`, `sqrt(normalized(log2(L)))`, and `log2(B*L)`.
4. After the real Engine capacity probe, filtered selected points are replaced
   from the same AIC domain without consulting latency. Anchor roles are repaired
   first, then Halton targets, then maximin coverage. If legal candidates cannot
   fill the budget, the phase fails instead of silently shrinking.

Selected points train the frozen predictors. The remaining AIC points are the
held-out validation set. The primary predictor is the 12-neighbor local
quadratic regression in workload coordinates on log latency; IDW variants are
retained as comparisons. Pass thresholds are MAPE below 10% and P95 APE below
30%, as recorded in `config/campaign.json`.

## 3. Runtime collection contract

The Engine is real vLLM running inside the pinned Dynamo image. The benchmark
does not send HTTP traffic: `scheduler/explicit_case_scheduler.py` injects
synthetic requests into the Scheduler and calls the normal Engine forward path.
The custom Scheduler controls only explicit case injection, capacity filtering,
measurement repeats, and artifact recording; the vLLM model runner and kernels
remain the runtime under test.

Important fixed settings:

- Runtime image: see the digest in `config/campaign.json`.
- vLLM version: `0.24.0` in the frozen image.
- Warmup/measured repeats: `2/5`.
- CUDA Graph mode: `FULL_AND_PIECEWISE`, explicit sizes up to `8192`.
- Prefix caching: disabled; prefill `P` is always zero in this campaign.

For one candidate, `scripts/run_modeling_v2_candidate.sh` executes:

1. Build a small capacity-discovery probe.
2. Render a run spec and Kubernetes LeaderWorkerSet.
3. Start the Engine and collect probe evidence.
4. Repair the sparse set against measured capacity, without latency access.
5. Collect sparse training points.
6. Collect held-out points in an audit stage.
7. Fit frozen interpolation methods and calculate MAPE/P95 APE.
8. Download immutable raw evidence and aggregate it under `derived/`.
9. Delete every owned cluster resource and verify zero remain.

## 4. Raw evidence outside Git

The raw run tree is not committed. To verify a separately copied tree:

```bash
python scripts/external_data_manifest.py verify \
  --source /path/to/runs \
  --manifest data/raw-runs-manifest.json \
  --strict
```

To rebuild the manifest from the original read-only evidence:

```bash
python scripts/external_data_manifest.py build \
  --source /path/to/runs \
  --output /tmp/raw-runs-manifest.json
cmp data/raw-runs-manifest.json /tmp/raw-runs-manifest.json
```

The manifest records relative paths, byte sizes, and SHA-256 values but never
records workstation-specific absolute paths.

## 5. Cluster assumptions and cleanup

The checked-in campaign uses the internal `dynamo-nscale-dev-cluster`, namespace
`yuanli-aic`, PVC `shared-model-cache`, and an image-pull secret copied at launch
from the configured source namespace. These are explicit environment inputs,
not portable defaults. Edit `config/campaign.json` for another environment and
create a new campaign identity; do not rewrite historical derived evidence.

Launch scripts trap normal failure, timeout, and interruption. Before teardown
they attempt to capture Pod state, logs, events, run specs, case files, and
result artifacts. Cleanup uses the run-id label and verifies no owned
LeaderWorkerSet, Job, Pod, Service, ConfigMap, Secret, Role, RoleBinding, or
DynamoWorkerMetadata remains.
