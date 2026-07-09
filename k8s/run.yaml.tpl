apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: __RUN_ID__-discovery
  namespace: __NAMESPACE__
  labels:
    app.kubernetes.io/managed-by: codex
    fpm.nvidia.com/campaign: __CAMPAIGN_ID__
    fpm.nvidia.com/run-id: __RUN_ID__
    fpm.nvidia.com/candidate-id: __CANDIDATE_LABEL__
    fpm.nvidia.com/stage: __STAGE__
rules:
  - apiGroups: [""]
    resources: ["pods", "services", "endpoints"]
    verbs: ["get", "list", "watch"]
  - apiGroups: ["discovery.k8s.io"]
    resources: ["endpointslices"]
    verbs: ["get", "list", "watch"]
  - apiGroups: ["nvidia.com"]
    resources: ["dynamoworkermetadatas"]
    verbs: ["get", "list", "watch", "create", "update", "patch", "delete"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: __RUN_ID__-discovery
  namespace: __NAMESPACE__
  labels:
    app.kubernetes.io/managed-by: codex
    fpm.nvidia.com/campaign: __CAMPAIGN_ID__
    fpm.nvidia.com/run-id: __RUN_ID__
    fpm.nvidia.com/candidate-id: __CANDIDATE_LABEL__
    fpm.nvidia.com/stage: __STAGE__
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: __RUN_ID__-discovery
subjects:
  - kind: ServiceAccount
    name: default
    namespace: __NAMESPACE__
---
apiVersion: leaderworkerset.x-k8s.io/v1
kind: LeaderWorkerSet
metadata:
  name: __RUN_ID__
  namespace: __NAMESPACE__
  labels: &workloadLabels
    app.kubernetes.io/managed-by: codex
    fpm.nvidia.com/campaign: __CAMPAIGN_ID__
    fpm.nvidia.com/run-id: __RUN_ID__
    fpm.nvidia.com/candidate-id: __CANDIDATE_LABEL__
    fpm.nvidia.com/stage: __STAGE__
spec:
  replicas: 1
  startupPolicy: LeaderCreated
  networkConfig:
    subdomainPolicy: Shared
  leaderWorkerTemplate:
    size: __NODES__
    restartPolicy: None
    leaderTemplate:
      metadata:
        labels: *workloadLabels
      spec: &podSpec
        runtimeClassName: nvidia
        terminationGracePeriodSeconds: 90
        securityContext:
          runAsUser: 0
          runAsGroup: 0
          fsGroup: 0
        nodeSelector:
          nvidia.com/gpu.product: __GPU_PRODUCT__
        affinity:
          podAntiAffinity:
            requiredDuringSchedulingIgnoredDuringExecution:
              - labelSelector:
                  matchLabels:
                    fpm.nvidia.com/run-id: __RUN_ID__
                topologyKey: kubernetes.io/hostname
        imagePullSecrets:
          - name: __PULL_SECRET__
        tolerations:
          - key: nvidia.com/gpu
            operator: Exists
            effect: NoSchedule
          - key: dra
            operator: Exists
            effect: NoSchedule
        containers:
          - name: benchmark
            image: __IMAGE__
            imagePullPolicy: IfNotPresent
            securityContext:
              runAsUser: 0
              runAsGroup: 0
              capabilities:
                add: ["IPC_LOCK", "SYS_RESOURCE"]
            env:
              - name: FPM_RUN_ID
                value: __RUN_ID__
              - name: FPM_STAGE
                value: __STAGE__
              - name: POD_NAME
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.name
              - name: POD_NAMESPACE
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.namespace
              - name: POD_UID
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.uid
              - name: VLLM_ALLOW_LONG_MAX_MODEL_LEN
                value: "1"
              - name: PYTHONPATH
                value: /opt/fpm-bench:/opt/fpm-bench/src
              - name: DYN_FPM_CASE_CONFIG
                value: /opt/fpm-bench/cases.json
              - name: DYN_FPM_CAPACITY_CONFIG
                value: /opt/fpm-bench/capacity.json
              - name: DYN_FPM_RUN_SPEC
                value: /opt/fpm-bench/run-spec.json
              - name: DYN_FPM_BENCHMARK_OUTPUT_PATH
                value: /results/benchmark.json
              - name: DYN_DISCOVERY_BACKEND
                value: kubernetes
              - name: DYN_COMPONENT
                value: worker
              - name: DYN_SYSTEM_PORT
                value: "9190"
              - name: DYN_HEALTH_CHECK_ENABLED
                value: "false"
              - name: DYN_FORWARDPASS_METRIC_PORT
                value: "21380"
              - name: DYN_NAMESPACE
                value: __DYN_NAMESPACE__
              - name: NATS_SERVER
                value: nats://dynamo-platform-nats.dynamo-system.svc.cluster.local:4222
              - name: HF_HOME
                value: /model-cache
              - name: HF_HUB_CACHE
                value: /model-cache
              - name: NCCL_DEBUG
                value: INFO
            command: ["/bin/bash", "/opt/fpm-bench/run_engine.sh"]
            resources:
              requests:
                nvidia.com/gpu: "__GPUS_PER_NODE__"
                memory: __MEMORY_GI__Gi
                ephemeral-storage: 30Gi
              limits:
                nvidia.com/gpu: "__GPUS_PER_NODE__"
            volumeMounts:
              - name: shared-model-cache
                mountPath: /model-cache
                readOnly: true
              - name: shared-memory
                mountPath: /dev/shm
              - name: results
                mountPath: /results
              - name: bench-code
                mountPath: /opt/fpm-bench
                readOnly: true
        volumes:
          - name: shared-model-cache
            persistentVolumeClaim:
              claimName: __MODEL_CACHE_CLAIM__
              readOnly: true
          - name: shared-memory
            emptyDir:
              medium: Memory
              sizeLimit: 200Gi
          - name: results
            emptyDir: {}
          - name: bench-code
            configMap:
              name: __CONFIGMAP__
              items:
                - key: explicit_case_scheduler.py
                  path: explicit_case_scheduler.py
                - key: run_engine.sh
                  path: run_engine.sh
                  mode: 0555
                - key: validate_result.py
                  path: scripts/validate_result.py
                  mode: 0555
                - key: package_init.py
                  path: src/fpm_campaign/__init__.py
                - key: cases.py
                  path: src/fpm_campaign/cases.py
                - key: validation.py
                  path: src/fpm_campaign/validation.py
                - key: run-spec.json
                  path: run-spec.json
                - key: cases.json
                  path: cases.json
                - key: capacity.json
                  path: capacity.json
                - key: runtime-api-contract.json
                  path: runtime-api-contract.json
    workerTemplate:
      metadata:
        labels: *workloadLabels
      spec: *podSpec
