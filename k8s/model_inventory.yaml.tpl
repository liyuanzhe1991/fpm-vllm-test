apiVersion: v1
kind: Pod
metadata:
  name: __RUN_ID__
  namespace: __NAMESPACE__
  labels:
    app.kubernetes.io/managed-by: codex
    fpm.nvidia.com/campaign: glm52-aic-fpm-nvfp4-fp8-w4-w8-w16-b200-20260707
    fpm.nvidia.com/run-id: __RUN_ID__
    fpm.nvidia.com/purpose: model-inventory
spec:
  restartPolicy: Never
  activeDeadlineSeconds: 1800
  securityContext:
    runAsUser: 0
    runAsGroup: 0
    fsGroup: 0
  imagePullSecrets:
    - name: __PULL_SECRET__
  containers:
    - name: inventory
      image: nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly@sha256:67c4e55999cfd1f79cb5b5d59fcc20def55e6f465f819f4dbdb69c08613a6b4c
      imagePullPolicy: IfNotPresent
      securityContext:
        runAsUser: 0
        runAsGroup: 0
      command: ["/bin/bash", "-lc"]
      args:
        - |
          set -Eeuo pipefail
          python3 - <<'PY'
          import hashlib
          import json
          import os
          import struct
          from pathlib import Path

          cache_root = Path("/model-cache")
          roots = sorted(
              (
                  path
                  for path in cache_root.iterdir()
                  if "glm" in path.name.casefold()
              ),
              key=lambda path: path.name.casefold(),
          )

          def sha(path):
              digest = hashlib.sha256()
              with path.open("rb") as handle:
                  for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                      digest.update(chunk)
              return digest.hexdigest()

          def tree_size(path):
              total = 0
              count = 0
              for base, _, files in os.walk(path, followlinks=False):
                  for name in files:
                      item = Path(base) / name
                      try:
                          total += item.stat(follow_symlinks=False).st_size
                          count += 1
                      except FileNotFoundError:
                          pass
              return total, count

          def tensor_layout(path):
              categories = {
                  "routed_expert": {"tensor_count": 0, "data_bytes": 0, "sample_names": []},
                  "other": {"tensor_count": 0, "data_bytes": 0, "sample_names": []},
              }
              file_count = 0
              tensor_bytes = 0
              for tensor_file in sorted(path.glob("*.safetensors")):
                  file_count += 1
                  with tensor_file.open("rb") as handle:
                      raw_length = handle.read(8)
                      if len(raw_length) != 8:
                          raise ValueError(f"truncated safetensors header length: {tensor_file}")
                      header_length = struct.unpack("<Q", raw_length)[0]
                      if header_length <= 0 or header_length > 1024 ** 3:
                          raise ValueError(f"invalid safetensors header length: {tensor_file} {header_length}")
                      header = json.loads(handle.read(header_length))
                  for name, metadata in header.items():
                      if name == "__metadata__":
                          continue
                      offsets = metadata.get("data_offsets")
                      if not isinstance(offsets, list) or len(offsets) != 2:
                          raise ValueError(f"tensor lacks data_offsets: {tensor_file} {name}")
                      size = int(offsets[1]) - int(offsets[0])
                      if size < 0:
                          raise ValueError(f"negative tensor size: {tensor_file} {name}")
                      # Routed expert parameters and their quantization scales
                      # carry `.experts.` in both observed checkpoints. Shared
                      # experts deliberately remain in the non-routed bucket.
                      category = (
                          "routed_expert"
                          if ".experts." in name and ".shared_experts." not in name
                          else "other"
                      )
                      item = categories[category]
                      item["tensor_count"] += 1
                      item["data_bytes"] += size
                      if len(item["sample_names"]) < 12:
                          item["sample_names"].append(name)
                      tensor_bytes += size
              return {
                  "safetensors_file_count": file_count,
                  "tensor_data_bytes": tensor_bytes,
                  "categories": categories,
                  "classification_rule": "name contains .experts. and not .shared_experts. => routed_expert",
              }

          found = []
          seen = set()
          roots_status = []
          for root in roots:
              roots_status.append({
                  "path": str(root),
                  "exists": root.exists(),
                  "top_level": sorted(item.name for item in root.iterdir())[:200] if root.is_dir() else [],
              })
              if not root.is_dir():
                  continue
              for config_path in root.rglob("config.json"):
                  model_dir = config_path.parent.resolve()
                  if model_dir in seen:
                      continue
                  seen.add(model_dir)
                  try:
                      config = json.loads(config_path.read_text())
                  except Exception as exc:
                      found.append({"model_dir": str(model_dir), "config_path": str(config_path), "error": repr(exc)})
                      continue
                  size, file_count = tree_size(model_dir)
                  index_path = model_dir / "model.safetensors.index.json"
                  found.append({
                      "model_dir": str(model_dir),
                      "tree_bytes": size,
                      "file_count": file_count,
                      "config_path": str(config_path),
                      "config_sha256": sha(config_path),
                      "index_path": str(index_path) if index_path.is_file() else None,
                      "index_sha256": sha(index_path) if index_path.is_file() else None,
                      "tensor_layout": tensor_layout(model_dir),
                      "config": config,
                  })
          output = {
              "schema_version": 1,
              "pvc_mount": "/model-cache",
              "roots": roots_status,
              "models": sorted(found, key=lambda item: item["model_dir"]),
          }
          print("MODEL_CACHE_INVENTORY_JSON_BEGIN")
          print(json.dumps(output, indent=2))
          print("MODEL_CACHE_INVENTORY_JSON_END")
          PY
      resources:
        requests:
          cpu: "1"
          memory: 2Gi
        limits:
          cpu: "2"
          memory: 8Gi
      volumeMounts:
        - name: model-cache
          mountPath: /model-cache
          readOnly: true
  volumes:
    - name: model-cache
      persistentVolumeClaim:
        claimName: __MODEL_CACHE_CLAIM__
        readOnly: true
