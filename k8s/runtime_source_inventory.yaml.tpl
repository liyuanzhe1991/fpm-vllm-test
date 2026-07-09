apiVersion: v1
kind: Pod
metadata:
  name: __RUN_ID__
  namespace: __NAMESPACE__
  labels:
    app.kubernetes.io/managed-by: codex
    fpm.nvidia.com/campaign: glm52-be-w4-w8-b200-20260706
    fpm.nvidia.com/run-id: __RUN_ID__
    fpm.nvidia.com/purpose: runtime-source-inventory
spec:
  restartPolicy: Never
  activeDeadlineSeconds: 900
  securityContext:
    runAsUser: 0
    runAsGroup: 0
  imagePullSecrets:
    - name: __PULL_SECRET__
  containers:
    - name: inventory
      image: nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly@sha256:67c4e55999cfd1f79cb5b5d59fcc20def55e6f465f819f4dbdb69c08613a6b4c
      imagePullPolicy: IfNotPresent
      command: ["/bin/bash", "-lc"]
      args:
        - |
          set -Eeuo pipefail
          python3 - <<'PY'
          import hashlib
          import json
          import os
          import shutil
          import subprocess
          import sys
          from pathlib import Path

          root = Path("/usr/local/lib/python3.12/dist-packages/vllm")
          needles = (
              "MoEBackend",
              "moe_backend",
              "AttentionBackend",
              "attention_backend",
              "MLAPrefillBackend",
              "mla_prefill_backend",
              "All2AllBackend",
              "all2all_backend",
              "disable_custom_all_reduce",
              "FLASHINFER_TRTLLM",
              "FLASHINFER_MLA_SPARSE",
              "FLASH_ATTN_MLA",
              "defaulting to FA version",
          )
          files = []
          for path in sorted(root.rglob("*.py")):
              text = path.read_text(errors="replace")
              lines = text.splitlines()
              hit_lines = [index for index, line in enumerate(lines) if any(needle in line for needle in needles)]
              if not hit_lines:
                  continue
              contexts = []
              for index in hit_lines[:80]:
                  start = max(0, index - 8)
                  end = min(len(lines), index + 9)
                  contexts.append({
                      "line": index + 1,
                      "text": "\n".join(f"{number + 1}: {lines[number]}" for number in range(start, end)),
                  })
              files.append({
                  "path": str(path),
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "match_count": len(hit_lines),
                  "contexts": contexts,
              })
          focus_specs = []
          focus_candidates = (
              "config/kernel.py",
              "config/attention.py",
              "config/parallel.py",
              "platforms/cuda.py",
              "model_executor/layers/fused_moe/config.py",
              "model_executor/layers/fused_moe/layer.py",
              "v1/attention/selector.py",
              "v1/attention/backends/mla/flashinfer_mla_sparse.py",
          )
          for relative in focus_candidates:
              path = root / relative
              if not path.exists():
                  continue
              lines = path.read_text(errors="replace").splitlines()
              hit_lines = [
                  index for index, line in enumerate(lines)
                  if any(needle in line for needle in needles)
              ]
              for index in hit_lines:
                  focus_specs.append((relative, max(1, index - 20), min(len(lines), index + 40)))
          focus_slices = []
          for relative, first, last in focus_specs:
              path = root / relative
              lines = path.read_text(errors="replace").splitlines()
              focus_slices.append({
                  "path": str(path),
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "first_line": first,
                  "last_line": last,
                  "text": "\n".join(f"{index + 1}: {lines[index]}" for index in range(first - 1, min(last, len(lines)))),
              })
          help_result = subprocess.run(
              [sys.executable, "-m", "dynamo.vllm", "--help"],
              text=True,
              stdout=subprocess.PIPE,
              stderr=subprocess.STDOUT,
              timeout=120,
              check=False,
          )
          help_lines = help_result.stdout.splitlines()
          relevant_flags = (
              "--attention-backend",
              "--mla-prefill-backend",
              "--flash-attn-version",
              "--moe-backend",
              "--all2all-backend",
              "--disable-custom-all-reduce",
              "--enable-expert-parallel",
              "--enable-layerwise-nvtx-tracing",
              "--profiler-config",
          )
          help_slices = []
          for index, line in enumerate(help_lines):
              if any(flag in line for flag in relevant_flags):
                  start = max(0, index - 2)
                  end = min(len(help_lines), index + 8)
                  value = "\n".join(help_lines[start:end])
                  if value not in help_slices:
                      help_slices.append(value)

          python_modules = {}
          for name in ("flashinfer", "deep_ep", "pplx_kernels", "torch", "vllm"):
              try:
                  module = __import__(name)
                  python_modules[name] = {
                      "importable": True,
                      "version": getattr(module, "__version__", None),
                      "path": getattr(module, "__file__", None),
                  }
              except Exception as error:
                  python_modules[name] = {
                      "importable": False,
                      "error": f"{type(error).__name__}: {error}",
                  }

          output = {
              "schema_version": 1,
              "runtime_root": str(root),
              "needles": list(needles),
              "matched_file_count": len(files),
              "files": files,
              "focus_slices": focus_slices,
              "dynamo_vllm_help": {
                  "exit_code": help_result.returncode,
                  "relevant_slices": help_slices,
              },
              "executables": {
                  name: shutil.which(name)
                  for name in ("nsys", "ncu", "nvprof", "torchrun")
              },
              "python_modules": python_modules,
              "environment": {
                  name: os.environ.get(name)
                  for name in ("CUDA_VERSION", "NVIDIA_REQUIRE_CUDA")
              },
          }
          print("RUNTIME_SOURCE_INVENTORY_JSON_BEGIN")
          print(json.dumps(output, indent=2))
          print("RUNTIME_SOURCE_INVENTORY_JSON_END")
          PY
      resources:
        requests:
          cpu: "1"
          memory: 1Gi
        limits:
          cpu: "2"
          memory: 4Gi
