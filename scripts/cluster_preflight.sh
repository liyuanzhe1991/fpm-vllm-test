#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SPEC="${RUN_SPEC:?RUN_SPEC is required}"
OUTPUT="${OUTPUT:-/dev/stdout}"
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY NO_PROXY all_proxy https_proxy http_proxy no_proxy

read -r NAMESPACE KUBE_CLUSTER MODEL_CACHE_CLAIM PULL_SECRET_NAMESPACE PULL_SECRET_NAME GPU_PRODUCT < <(python3 - "${RUN_SPEC}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))["cluster"]
print(d["namespace"], d["kubernetes_cluster"], d["model_cache_claim"],
      d["pull_secret_source_namespace"], d["pull_secret_source_name"],
      d["gpu_product_label"])
PY
)

tmp_nodes="$(mktemp)"
tmp_pods="$(mktemp)"
tmp_permissions="$(mktemp -d)"
trap 'rm -f "${tmp_nodes}" "${tmp_pods}"; rm -rf "${tmp_permissions}"' EXIT

tsh status | grep -F "Kubernetes cluster: \"${KUBE_CLUSTER}\"" >/dev/null
capabilities=(
  "create leaderworkersets.leaderworkerset.x-k8s.io" \
  "get leaderworkersets.leaderworkerset.x-k8s.io" \
  "delete leaderworkersets.leaderworkerset.x-k8s.io" \
  "create configmaps" "delete configmaps" \
  "create secrets" "delete secrets" \
  "create roles.rbac.authorization.k8s.io" \
  "delete roles.rbac.authorization.k8s.io" \
  "create rolebindings.rbac.authorization.k8s.io" \
  "delete rolebindings.rbac.authorization.k8s.io" \
  "get pods" "list pods" "delete pods" "get pods/log" "create pods/exec" \
  "get services" "list services" "delete services" \
  "list dynamoworkermetadatas.nvidia.com" \
  "delete dynamoworkermetadatas.nvidia.com"
)
pids=()
for index in "${!capabilities[@]}"; do
  read -r verb resource <<<"${capabilities[$index]}"
  (
    tsh kubectl auth can-i "${verb}" "${resource}" -n "${NAMESPACE}" \
      > "${tmp_permissions}/${index}.txt"
  ) &
  pids+=("$!")
done
permission_process_failure=0
for pid in "${pids[@]}"; do
  wait "${pid}" || permission_process_failure=1
done
(( permission_process_failure == 0 )) || {
  echo "cluster preflight permission query failed" >&2
  exit 1
}
for index in "${!capabilities[@]}"; do
  [[ "$(<"${tmp_permissions}/${index}.txt")" == yes ]] || {
    echo "cluster preflight missing permission: ${capabilities[$index]}" >&2
    exit 1
  }
done
[[ "$(tsh kubectl auth can-i get "secret/${PULL_SECRET_NAME}" -n "${PULL_SECRET_NAMESPACE}")" == yes ]]
[[ "$(tsh kubectl get pvc "${MODEL_CACHE_CLAIM}" -n "${NAMESPACE}" -o jsonpath='{.status.phase}')" == Bound ]]

tsh kubectl get nodes -l "nvidia.com/gpu.product=${GPU_PRODUCT}" -o json > "${tmp_nodes}"
tsh kubectl get pods -A -o json > "${tmp_pods}"
python3 - "${RUN_SPEC}" "${tmp_nodes}" "${tmp_pods}" "${OUTPUT}" <<'PY'
import datetime
import json
import pathlib
import re
import sys

spec = json.load(open(sys.argv[1]))
nodes = json.load(open(sys.argv[2])).get("items") or []
pods = json.load(open(sys.argv[3])).get("items") or []
required_nodes = int(spec["topology"]["nodes"])
required_per_node = int(spec["topology"]["gpus_per_node"])
required_memory = int(spec["resources"]["pod_memory_request_gib"]) * 1024**3

def quantity(value):
    text = str(value or "0")
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([EPTGMK]i?|m)?", text)
    if not match:
        raise ValueError(f"unsupported Kubernetes quantity: {text}")
    number = float(match.group(1))
    suffix = match.group(2) or ""
    binary = {"Ki": 1024, "Mi": 1024**2, "Gi": 1024**3, "Ti": 1024**4, "Pi": 1024**5, "Ei": 1024**6}
    decimal = {"K": 1000, "M": 1000**2, "G": 1000**3, "T": 1000**4, "P": 1000**5, "E": 1000**6, "m": 0.001}
    return int(number * (binary.get(suffix) or decimal.get(suffix) or 1))

def gpu_value(resources):
    requests = (resources or {}).get("requests") or {}
    limits = (resources or {}).get("limits") or {}
    return int(requests.get("nvidia.com/gpu", limits.get("nvidia.com/gpu", 0)))

usage = {}
memory_usage = {}
owners = {}
dra_owners = {}
for pod in pods:
    if (pod.get("status") or {}).get("phase") in {"Succeeded", "Failed"}:
        continue
    node = (pod.get("spec") or {}).get("nodeName")
    if not node:
        continue
    containers = (pod.get("spec") or {}).get("containers") or []
    init = (pod.get("spec") or {}).get("initContainers") or []
    requested = max(
        sum(gpu_value(item.get("resources")) for item in containers),
        max([gpu_value(item.get("resources")) for item in init] or [0]),
    )
    if requested:
        usage[node] = usage.get(node, 0) + requested
    container_memory = sum(quantity(((item.get("resources") or {}).get("requests") or {}).get("memory")) for item in containers)
    init_memory = max([quantity(((item.get("resources") or {}).get("requests") or {}).get("memory")) for item in init] or [0])
    requested_memory = max(container_memory, init_memory)
    memory_usage[node] = memory_usage.get(node, 0) + requested_memory
    if requested or requested_memory:
        owners.setdefault(node, []).append({
            "namespace": pod["metadata"]["namespace"],
            "name": pod["metadata"]["name"],
            "requested_gpus": requested,
            "requested_memory_bytes": requested_memory,
        })
    pod_spec = pod.get("spec") or {}
    has_claim = bool(pod_spec.get("resourceClaims")) or any(
        bool((item.get("resources") or {}).get("claims"))
        for item in [*containers, *init]
    )
    if has_claim:
        dra_owners.setdefault(node, []).append({
            "namespace": pod["metadata"]["namespace"],
            "name": pod["metadata"]["name"],
        })

node_rows = []
eligible = []
for node in nodes:
    name = node["metadata"]["name"]
    ready = any(
        item.get("type") == "Ready" and item.get("status") == "True"
        for item in (node.get("status") or {}).get("conditions") or []
    )
    allocatable = int((node.get("status") or {}).get("allocatable", {}).get("nvidia.com/gpu", 0))
    allocatable_memory = quantity((node.get("status") or {}).get("allocatable", {}).get("memory"))
    used = usage.get(name, 0)
    used_memory = memory_usage.get(name, 0)
    free = allocatable - used
    free_memory = allocatable_memory - used_memory
    untolerated_taints = [
        item
        for item in (node.get("spec") or {}).get("taints") or []
        if item.get("effect") in {"NoSchedule", "NoExecute"}
        and item.get("key") not in {"nvidia.com/gpu", "dra"}
    ]
    reasons = []
    if not ready:
        reasons.append("node_not_ready")
    if free < required_per_node:
        reasons.append("insufficient_extended_gpu_requests")
    if free_memory < required_memory:
        reasons.append("insufficient_requested_memory")
    if untolerated_taints:
        reasons.append("untolerated_reserved_taint")
    if dra_owners.get(name):
        reasons.append("active_dra_resource_claim")
    row = {
        "name": name,
        "ready": ready,
        "allocatable_gpus": allocatable,
        "requested_gpus": used,
        "free_gpus": free,
        "allocatable_memory_bytes": allocatable_memory,
        "requested_memory_bytes": used_memory,
        "free_memory_bytes": free_memory,
        "gpu_pods": owners.get(name, []),
        "dra_claim_pods": dra_owners.get(name, []),
        "untolerated_taints": untolerated_taints,
        "ineligible_reasons": reasons,
        "eligible": not reasons,
    }
    node_rows.append(row)
    if row["eligible"]:
        eligible.append(name)
report = {
    "schema_version": 1,
    "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "run_id": spec["run_id"],
    "candidate_id": spec["candidate_id"],
    "required_nodes": required_nodes,
    "required_gpus_per_node": required_per_node,
    "required_memory_bytes_per_node": required_memory,
    "eligible_node_count": len(eligible),
    "eligible_nodes": sorted(eligible),
    "pass": len(eligible) >= required_nodes,
    "nodes": sorted(node_rows, key=lambda item: item["name"]),
}
payload = json.dumps(report, indent=2) + "\n"
if sys.argv[4] == "/dev/stdout":
    print(payload, end="")
else:
    path = pathlib.Path(sys.argv[4])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload)
if not report["pass"]:
    raise SystemExit(42)
PY
