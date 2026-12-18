# Build spec: vLLM inference on EKS (g5/g6) with Karpenter, KEDA, KV-aware routing and a benchmark

Hand this file to a coding agent. Every decision below is final. Where something must be checked at build time, the check and the fallback are both specified, so nothing is left open.

Researched: 18 Dec 2026. Versions are the current releases as of that date.

---

## 0. Goal and scope

Build a minimal, production-quality reference that shows:

1. **Single-GPU deployment**: a model that fits on one GPU, autoscaled on inference saturation metrics (queue depth, KV-cache usage, TTFT), with Karpenter adding and removing GPU nodes.
2. **Multi-GPU deployment**: one model sharded with tensor parallelism across **4 GPUs** on one node, using the same autoscaling.
3. **An inference call** through a router that is aware of KV cache and prefix cache.
4. **A benchmark** that runs the same scenario catalog (Q&A, coding, reasoning, structured output, long context, images, shared prefix) against both deployments.

Keep it minimal. No service mesh, no Gateway API controller, no Grafana, no GitOps tooling, no custom operators.

---

## 1. Fixed decisions and pinned versions

| Area | Decision | Version |
|---|---|---|
| IaC | **AWS CloudFormation only** (no Terraform, no eksctl) | n/a |
| Cluster | Amazon EKS, deployed into an **existing VPC and private subnets** | Kubernetes **1.37** (on EKS since Oct 2026, standard support to 1 Dec 2027; Karpenter 1.15.x is the line that supports it) |
| Node autoscaler | **Self-managed Karpenter** | **1.15.5** (Helm `oci://public.ecr.aws/karpenter/karpenter`) |
| Karpenter IAM, SQS, node role | Karpenter's **official CloudFormation template**, pinned to the same version | 1.15.5 |
| GPU node OS | EKS-optimised **AL2023 NVIDIA** AMI via Karpenter alias | `al2023@<pinned version>` (see 4.2) |
| GPU device plugin | NVIDIA k8s-device-plugin (Helm) | **0.20.0** |
| Inference engine | vLLM official image | `vllm/vllm-openai:v0.35.0` |
| Router (KV and prefix aware) | **llm-d Router, standalone chart** (EPP plus Envoy sidecar; no Gateway API controller) | chart `oci://ghcr.io/llm-d/charts/llm-d-router-standalone` **v1.0.0** |
| InferencePool CRDs | Gateway API Inference Extension CRDs | **v1.6.2** |
| Metrics | kube-prometheus-stack, trimmed to Prometheus Operator and Prometheus only | chart **91.x** (pin latest 91 patch at build time) |
| Pod autoscaler | KEDA (creates and owns the HPA) | chart **2.21.2** |
| Benchmark | GuideLLM, driven by a small Python runner | **0.8.1** |
| Python tooling | `uv`, Python 3.12+, `ruff`, `mypy --strict`, `pytest` | latest |
| GPU instances, 1 GPU | **g6** 1-GPU sizes (L4), **g5** 1-GPU sizes (A10G) as fallback | n/a |
| GPU instances, 4 GPU | **g6.12xlarge** (4×L4), **g5.12xlarge** (4×A10G) as fallback | n/a |
| Models | From the user's S3 bucket, stored as `.tar.gz` | see section 2 |

### Hardware facts the design depends on

- g5 and g6 have **no 2-GPU sizes**. They come in 1, 4 or 8 GPUs per instance. Multi-GPU therefore uses **TP=4 with one pod per g6.12xlarge or g5.12xlarge**.
- One L4 has **22 GiB** of usable memory. A10G is similar.
- g6.12xlarge: 4×L4, 48 vCPU, 192 GiB RAM, 4×940 GB NVMe.
- These instances have **no NVLink**, so TP traffic goes over PCIe. Expect higher inter-token latency than the GPU count suggests. The benchmark measures this.
- A10G (g5) has **no FP8 hardware**. L4 (g6) does.

### Kubernetes 1.37 notes the build must respect
- **SELinux mount labelling is on by default in 1.37.** AL2023 runs SELinux in permissive mode, so it should have no effect. If any pod sits in `ContainerCreating` with SELinux mount events, set `securityContext.seLinuxChangePolicy: Recursive` on that pod.
- **Native HPA scale-to-zero is beta and on by default in 1.37.** Do not use it: KEDA already owns scaling, and the router needs at least one ready pod. Keep `minReplicaCount: 1`.
- **DRA device taints exist in 1.37.** Do not adopt DRA here. The NVIDIA device plugin (`nvidia.com/gpu`) is the simpler choice for whole-GPU pods. Karpenter's DRA support is behind feature gates.
- The EKS cluster version can only move one minor version per upgrade. Create new clusters directly on 1.37.

---

## 2. Models (from the user's bucket of Qwen3.5 `.tar.gz` checkpoints, 0.8B to 35B)

| Deployment | Model | Precision | Weights | Fits because | Instances |
|---|---|---|---|---|---|
| `qwen35-4b` (TP=1) | **Qwen3.5-4B** | BF16 | about 9 GiB | leaves about 10 GiB of an L4 for KV cache | g6 1-GPU, g5 1-GPU fallback |
| `qwen35-27b` (TP=4) | **Qwen3.5-27B** | BF16 | about 52 GiB | about 13 GiB per GPU, leaving about 6 to 7 GiB per GPU for KV cache and activations | g6.12xlarge, g5.12xlarge fallback |

Rejected options, with the reason (so the agent doesn't "improve" them):

- **Qwen3.5-9B on 1 GPU in BF16**: weights are about 19 GiB of the 22 GiB, which leaves almost no KV cache.
- **Qwen3.5-35B-A3B in BF16 on 4×L4**: weights are about 67 GiB of roughly 81 GiB usable, which is too tight. If the user later adds the official `Qwen3.5-35B-A3B-FP8` checkpoint, it becomes the preferred TP=4 model on **g6.12xlarge only** (A10G has no FP8). Make this possible by adding one values file, with no code changes.

Qwen3.5 notes:
- All Qwen3.5 models are natively multimodal (image and text) and use hybrid Gated DeltaNet attention, so KV cache per token is small.
- vLLM recipe flags: `--reasoning-parser qwen3`, and `--enable-auto-tool-choice --tool-call-parser qwen3_coder` for tool calling.
- Thinking is on by default. Non-reasoning requests send `"chat_template_kwargs": {"enable_thinking": false}`.

---

## 3. Architecture

```mermaid
flowchart LR
  subgraph Clients
    CALL[Smoke call / apps<br/>OpenAI-compatible API]
    BENCH[Benchmark Job<br/>GuideLLM 0.8.1]
  end
  subgraph EKS["EKS 1.37"]
    subgraph R4["llm-d Router: qwen35-4b"]
      E1[Envoy :8081] --> P1[EPP<br/>prefix + KV + queue scorers]
    end
    subgraph R27["llm-d Router: qwen35-27b"]
      E2[Envoy :8081] --> P2[EPP]
    end
    subgraph NP1["NodePool gpu-1x (g6, g5 fallback)"]
      A1[vLLM TP=1] 
      A2[vLLM TP=1]
    end
    subgraph NP4["NodePool gpu-4x (g6.12xlarge, g5.12xlarge)"]
      B1[vLLM TP=4]
    end
    PROM[Prometheus] --> KEDA[KEDA ScaledObjects] --> HPA[HPA]
    KARP[Karpenter 1.15.5]
  end
  S3[(S3: Qwen3.5 .tar.gz)]
  CALL --> E1 & E2
  BENCH --> E1 & E2
  P1 --> A1 & A2
  P2 --> B1
  A1 & A2 & B1 -. /metrics .-> PROM
  HPA -->|replicas| A1 & B1
  HPA -. pending pods .-> KARP -->|EC2 Spot / On-Demand| NP1 & NP4
  S3 -->|init container| A1 & B1
```

Request path: client, then Envoy (sidecar in the router pod), then EPP picks the pod (ext-proc), then vLLM.
Scale path: vLLM metrics, then Prometheus, then KEDA, then HPA changes replicas. Pending pods make Karpenter launch a GPU node. Empty nodes are removed.

---

## 4. Repository layout

```
.
├── README.md                    # runbook: prerequisites, make targets, how to call, how to benchmark, teardown
├── Makefile                     # thin wrapper over scripts/
├── config.env.example           # CLUSTER_NAME, AWS_REGION, VPC_ID, PRIVATE_SUBNET_IDS, MODEL_BUCKET, ...
├── versions.env                 # every pinned version from section 1, in one place
├── infra/cfn/cluster.yaml       # the only hand-written CloudFormation template
├── deploy/
│   ├── platform/
│   │   ├── karpenter-values.yaml
│   │   ├── ec2nodeclass-gpu.yaml       # envsubst template
│   │   ├── nodepool-gpu-1x.yaml
│   │   ├── nodepool-gpu-4x.yaml
│   │   ├── device-plugin-values.yaml
│   │   ├── prometheus-values.yaml
│   │   └── keda-values.yaml
│   ├── charts/vllm-model/       # ONE chart for every model
│   │   ├── Chart.yaml
│   │   ├── values.yaml
│   │   ├── values.schema.json
│   │   └── templates/           # deployment, service, podmonitor, scaledobject, pdb, configmap (fetch script)
│   ├── models/
│   │   ├── qwen35-4b.yaml
│   │   └── qwen35-27b.yaml
│   └── router/
│       └── router-values.yaml   # shared llm-d router values (EPP plugin config, resources)
├── scripts/
│   ├── lib.sh                   # logging, require_env, wait helpers
│   ├── 01-infra.sh
│   ├── 02-platform.sh
│   ├── 03-models.sh
│   ├── 04-smoke.sh
│   ├── 05-bench.sh
│   └── 99-destroy.sh
├── bench/                       # Python package (uv), name: infer-bench
│   ├── pyproject.toml
│   ├── Dockerfile               # FROM the guidellm 0.8.1 image, installs infer-bench
│   ├── scenarios.yaml
│   ├── job.yaml                 # Kubernetes Job template
│   ├── src/infer_bench/{__init__,config,guidellm,smoke,fetch_model,cli}.py
│   └── tests/
└── .github/workflows/ci.yaml    # lint and test only (no deploy)
```

Adding a model must mean adding **one file** in `deploy/models/`. Nothing else changes.

---

## 5. Step 1: Infrastructure (CloudFormation)

### 5.1 Prerequisites (document these in README; the scripts check them)
- An existing VPC with at least 2 private subnets in different AZs. They need egress (a NAT gateway, or VPC endpoints for ECR, S3, STS, EKS, EC2, SQS, SSM and CloudWatch Logs).
- The S3 bucket holding the `.tar.gz` model archives.
- Locally: AWS CLI v2, kubectl, Helm 3.x, envsubst, uv, docker.

### 5.2 Stack A: Karpenter's official template (do not hand-write this)
`scripts/01-infra.sh` downloads the template for the pinned version and deploys it:

```
https://raw.githubusercontent.com/aws/karpenter-provider-aws/v${KARPENTER_VERSION}/website/content/en/preview/getting-started/getting-started-with-karpenter/cloudformation.yaml
```

```bash
aws cloudformation deploy --stack-name "Karpenter-${CLUSTER_NAME}" \
  --template-file "$TMP" --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides "ClusterName=${CLUSTER_NAME}"
```

It creates:
- the node role `KarpenterNodeRole-${CLUSTER_NAME}`
- the six controller policies: `KarpenterController{NodeLifecycle,IAMIntegration,EKSIntegration,Interruption,ResourceDiscovery,ZonalShift}Policy-${CLUSTER_NAME}`
- the interruption SQS queue named `${CLUSTER_NAME}`, with its EventBridge rules

Deploy Stack A **before** Stack B, because Stack B references the node role and the policies by name.

### 5.3 Stack B: `infra/cfn/cluster.yaml` (hand-written)
Parameters: `ClusterName`, `KubernetesVersion` (default `1.37`), `VpcId`, `PrivateSubnetIds` (List<AWS::EC2::Subnet::Id>), `SystemInstanceType` (default `m7i.xlarge`), `EndpointPublicAccess` (default `false`), `PublicAccessCidrs`, `AdminRoleArn` (optional), `ModelBucket`, `ModelPrefix`.

Resources:
1. `ClusterRole`: IAM role for EKS, with `AmazonEKSClusterPolicy`.
2. `Cluster` (`AWS::EKS::Cluster`):
   - private endpoint on
   - `AccessConfig.AuthenticationMode: API`
   - `BootstrapClusterCreatorAdminPermissions: true`
   - `BootstrapSelfManagedAddons: false`
   - control-plane logging for `api`, `audit` and `authenticator`
   - `UpgradePolicy.SupportType: STANDARD`
3. Managed add-ons (`AWS::EKS::Addon`): `vpc-cni`, `kube-proxy`, `eks-pod-identity-agent`, `coredns`, `eks-node-monitoring-agent`. Set `ResolveConflicts: OVERWRITE`. `coredns` must `DependsOn` the system node group. The node group must `DependsOn` `vpc-cni` and `kube-proxy`.
4. `SystemNodeRole` with `AmazonEKSWorkerNodePolicy`, `AmazonEKS_CNI_Policy`, `AmazonEC2ContainerRegistryReadOnly` and `AmazonSSMManagedInstanceCore`. Then `SystemNodeGroup` (`AWS::EKS::Nodegroup`): AL2023 x86_64 STANDARD, min/desired 2, max 4, label `role=system`. This group runs Karpenter, KEDA, Prometheus and the routers.
5. `KarpenterNodeAccessEntry` (`AWS::EKS::AccessEntry`): `Type: EC2_LINUX`, principal `arn:${Partition}:iam::${AccountId}:role/KarpenterNodeRole-${ClusterName}`.
6. `KarpenterControllerRole`: trusted by `pods.eks.amazonaws.com` (`sts:AssumeRole`, `sts:TagSession`), with the six policies from 5.2 attached by ARN.
7. `KarpenterPodIdentity` (`AWS::EKS::PodIdentityAssociation`): namespace `kube-system`, service account `karpenter`.
8. `ModelReaderRole`: trusted by `pods.eks.amazonaws.com`. Its inline policy allows `s3:GetObject` on `arn:aws:s3:::${ModelBucket}/${ModelPrefix}*` and `s3:ListBucket` on the bucket, with the prefix condition.
9. `ModelReaderPodIdentity`: namespace `inference`, service account `model-reader`.
10. Optional `AdminAccessEntry` (condition on `AdminRoleArn`): `AmazonEKSClusterAdminPolicy`, cluster scope.

Outputs: `ClusterName`, `ClusterSecurityGroupId`, `ClusterEndpoint`.

### 5.4 Acceptance
- `aws eks update-kubeconfig` works.
- `kubectl get nodes` shows 2 Ready system nodes.
- `kubectl get pods -A` shows the CoreDNS, VPC CNI, kube-proxy, pod identity agent and node monitoring agent pods Running.
- `cfn-lint infra/cfn/cluster.yaml` is clean.

---

## 6. Step 2: Platform

`scripts/02-platform.sh`. Every install is idempotent: `helm upgrade --install ... --version <pinned> --wait`.

### 6.1 Karpenter
```bash
helm upgrade --install karpenter oci://public.ecr.aws/karpenter/karpenter --version "${KARPENTER_VERSION}" \
  -n kube-system -f deploy/platform/karpenter-values.yaml \
  --set settings.clusterName="${CLUSTER_NAME}" --set settings.interruptionQueue="${CLUSTER_NAME}" --wait
```
Set controller requests and limits to 1 CPU and 1Gi. Keep the chart's default affinity, which keeps it off Karpenter-managed nodes.

### 6.2 EC2NodeClass `gpu` (envsubst template)
- `role: KarpenterNodeRole-${CLUSTER_NAME}`
- `amiSelectorTerms: [{alias: al2023@${AL2023_AMI_VERSION}}]`. **Pin a specific version** in `versions.env`, never `@latest`. Use the newest AL2023 release for Kubernetes 1.37 at build time. Recent AL2023 NVIDIA AMIs ship NVIDIA driver 595; record the actual driver version (`nvidia-smi`) in the README.
- `subnetSelectorTerms`: one `- id:` entry per subnet in `PRIVATE_SUBNET_IDS`. The script renders these lines; no subnet tagging is needed.
- `securityGroupSelectorTerms: [{id: ${CLUSTER_SG_ID}}]`, taken from the Stack B output.
- `instanceStorePolicy: RAID0`. Kubelet and containerd then use the NVMe, so the model `emptyDir` lands on fast local disk.
- `blockDeviceMappings`: root gp3 `200Gi`, encrypted. The vLLM image is large.
- `metadataOptions`: IMDSv2 required, `httpPutResponseHopLimit: 1`.

### 6.3 NodePools
Settings that are the **same for both pools**:
- `nodeClassRef` → `gpu`
- taint `nvidia.com/gpu=true:NoSchedule`
- `karpenter.sh/capacity-type In [spot, on-demand]`
- `disruption.consolidationPolicy: WhenEmpty`, `consolidateAfter: 5m`. Never move running GPU pods to repack them; KEDA owns scale-in.
- `budgets: [{nodes: "1"}]`
- `expireAfter: 720h`

| Pool | Instance requirements | Limits |
|---|---|---|
| `gpu-1x` | `karpenter.k8s.aws/instance-family In [g6, g5]`, `karpenter.k8s.aws/instance-gpu-count In ["1"]`, `karpenter.k8s.aws/instance-size NotIn [xlarge]` (the xlarge has only 16 GiB RAM) | `nvidia.com/gpu: 8` |
| `gpu-4x` | `node.kubernetes.io/instance-type In [g6.12xlarge, g5.12xlarge]` | `nvidia.com/gpu: 16` |

Pods select their pool with `nodeSelector: {karpenter.sh/nodepool: gpu-1x | gpu-4x}`.

### 6.4 NVIDIA device plugin 0.20.0
Use Helm repo `https://nvidia.github.io/k8s-device-plugin`, chart `nvidia-device-plugin`. In the values, **replace the default affinity** (it expects Node Feature Discovery labels that won't exist) with:
- a required node affinity on `karpenter.k8s.aws/instance-gpu-manufacturer In [nvidia]`
- a toleration for `nvidia.com/gpu` (Exists, NoSchedule)

### 6.5 kube-prometheus-stack (minimal)
- `fullnameOverride: prom`, so the service is `prom-prometheus.monitoring.svc:9090`.
- Disable alertmanager, grafana, node-exporter, kube-state-metrics, and the default rules and dashboards.
- Set `prometheus.prometheusSpec.podMonitorSelectorNilUsesHelmValues: false` and `serviceMonitorSelectorNilUsesHelmValues: false`.
- Retention 2d. Storage is `emptyDir` (demo scope; note this in the README).

### 6.6 KEDA 2.21.2
Helm repo `https://kedacore.github.io/charts`, chart `keda`, namespace `keda`. Defaults otherwise.

### 6.7 InferencePool CRDs v1.6.2
```bash
kubectl apply -k "https://github.com/kubernetes-sigs/gateway-api-inference-extension/config/crd?ref=v1.6.2"
```

### 6.8 Namespace and service account
Create namespace `inference`, and in it ServiceAccount `model-reader` (bound to `ModelReaderRole` by the pod identity association from 5.3).

### 6.9 Acceptance
- Every Helm release reports `deployed`.
- `kubectl get nodepools,ec2nodeclasses` shows both ready.
- `kubectl get crd inferencepools.inference.networking.k8s.io` exists.
- Scheduling a throwaway pod that requests 1 GPU makes Karpenter launch a g6 node; `nvidia-smi` in that pod shows one L4. Delete the pod, and the node is removed within about 5 minutes.

---

## 7. Step 3: The `vllm-model` Helm chart (one chart, one values file per model)

### 7.1 Values contract (enforce with `values.schema.json`)
```yaml
name: qwen35-4b                 # also the served model name, and the label `model: <name>`
image: vllm/vllm-openai:v0.35.0
nodePool: gpu-1x
gpus: 1                         # = tensor parallel size
resources: {cpu: "6", memory: 24Gi, memoryLimit: 28Gi}
weights:
  format: targz                 # targz | s3prefix
  uri: s3://<bucket>/<prefix>/Qwen3.5-4B.tar.gz
vllm:
  maxModelLen: 32768
  gpuMemoryUtilization: 0.90
  extraArgs: [--reasoning-parser, qwen3, --enable-auto-tool-choice, --tool-call-parser, qwen3_coder]
shmSize: 2Gi
autoscaling:
  minReplicas: 1
  maxReplicas: 4
  queuePerPod: 10               # vllm:num_requests_waiting per pod
  kvCacheUsage: 0.80            # avg vllm:kv_cache_usage_perc
  ttftP95Seconds: 2.0
```

### 7.2 Weights loading
- **`targz` (default, matches the user's bucket).** An init container uses the **same vLLM image** (already on the node, so no extra image) and runs `infer_bench/fetch_model.py`, mounted from a ConfigMap. The script must:
  - download the archive with `boto3` `download_file`, which is multipart and parallel, into an `emptyDir` on the NVMe (`/models/_archive`). Credentials come from pod identity. If `boto3` isn't importable in the image, fail with a clear message; the fallback is to build a tiny fetcher image from `python:3.12-slim` plus boto3.
  - extract with `tarfile.open(..., "r:gz")` and `extractall(filter="data")`, which blocks path traversal
  - find the directory that contains `config.json` and move it to `/models/model`
  - delete the archive
  - write a `.ready` marker
  - log elapsed time and bytes for each phase
- **`s3prefix`** (optional, for faster cold starts later): no init container. Run `vllm serve s3://bucket/prefix --load-format runai_streamer`.

### 7.3 Main container
- `command: ["vllm","serve"]`
- `args`: model path, `--served-model-name <name>`, `--host 0.0.0.0`, `--port 8000`, `--tensor-parallel-size <gpus>`, `--max-model-len`, `--gpu-memory-utilization`, `--enable-prefix-caching`, then the extra args.
- For `gpus > 1`, also add `--mm-encoder-tp-mode data`.
- Resources: `nvidia.com/gpu: <gpus>` in both requests and limits, plus CPU and memory from values.
- `/dev/shm`: an `emptyDir` with `medium: Memory`, `sizeLimit: <shmSize>`. Use 2Gi for TP=1 and 16Gi for TP=4 (NCCL needs it).
- Probes, all on `/health`:
  - `startupProbe`: period 10s, failureThreshold 90 (15 minutes for load and CUDA graph capture)
  - `readinessProbe`: period 5s
  - `livenessProbe`: period 15s, failureThreshold 4
- `lifecycle.preStop: sleep 15`, then `terminationGracePeriodSeconds: 120`. This gives the EPP time to stop routing to the pod.
- `nodeSelector: karpenter.sh/nodepool`, plus the `nvidia.com/gpu` toleration.
- `serviceAccountName: model-reader`
- `securityContext`: `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`

### 7.4 Other templates
- `Service` (ClusterIP, port 8000) for direct access and debugging.
- `PodMonitor`: path `/metrics`, port `http`, interval 15s, `podTargetLabels: [model]`.
- `PodDisruptionBudget`: `maxUnavailable: 1`.
- `ScaledObject` (KEDA):
  - `minReplicaCount` and `maxReplicaCount` from values
  - `pollingInterval: 15`
  - HPA behavior:
    - scale-up: stabilisation 0s, at most 2 pods per 60s
    - scale-down: stabilisation 600s, at most 1 pod per 300s (GPU pods take minutes to become ready)
  - Three Prometheus triggers. All use `serverAddress: http://prom-prometheus.monitoring.svc:9090` and filter `{namespace="inference", model_name="<name>"}` (vLLM puts the served name in `model_name`):

| Trigger | Query | metricType | threshold |
|---|---|---|---|
| Queue (demand) | `sum(vllm:num_requests_waiting{...}) or vector(0)` | AverageValue | `queuePerPod`, `activationThreshold: "1"` |
| KV-cache saturation (the real "memory saturation" signal; GPU memory itself is useless because vLLM preallocates it) | `avg(vllm:kv_cache_usage_perc{...}) or vector(0)` | Value | `kvCacheUsage` |
| TTFT SLO guardrail | `(histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{...}[2m]))) > 0) or vector(0)` | Value | `ttftP95Seconds` |

The `> 0` filter turns the NaN produced at idle into an empty result, so `or vector(0)` applies.

### 7.5 Model values files
- `deploy/models/qwen35-4b.yaml`:
  - `nodePool: gpu-1x`, `gpus: 1`
  - resources `cpu 6`, `memory 24Gi`
  - `maxModelLen 32768`, `gpuMemoryUtilization 0.90`
  - `maxReplicas 4`, `shmSize 2Gi`
- `deploy/models/qwen35-27b.yaml`:
  - `nodePool: gpu-4x`, `gpus: 4`
  - resources `cpu 40`, `memory 150Gi`, `memoryLimit 170Gi`
  - `maxModelLen 32768`, `gpuMemoryUtilization 0.90`
  - `maxReplicas 2`, `shmSize 16Gi`

### 7.6 Acceptance
- `helm lint` passes and `helm template` validates (kubeconform with CRD schemas).
- After install, pods go Running and Ready. Init container logs show the download and extract timings.
- `curl :8000/v1/models` via port-forward lists the served name.
- `kubectl get scaledobject` shows READY True.

---

## 8. Step 4: Router (llm-d Router standalone, one release per model)

```bash
helm upgrade --install "router-${MODEL}" oci://ghcr.io/llm-d/charts/llm-d-router-standalone --version v1.0.0 \
  -n inference -f deploy/router/router-values.yaml \
  --set-string router.modelServers.matchLabels.model="${MODEL}" --wait
```

`router-values.yaml`:
- `router.modelServers.targetPorts: [{number: 8000}]`
- `router.inferencePool.failureMode: FailOpen`
- `router.proxy.proxyType: envoy`, `router.proxy.mode: sidecar`
- Resources: shrink the chart's defaults (4 CPU / 8Gi each for EPP and proxy) to **EPP 500m/1Gi** and **proxy 500m/512Mi** for this demo, and comment why.
- `router.epp.pluginsConfigFile: kv-aware.yaml`, with `router.epp.pluginsCustomConfig."kv-aware.yaml"` set to:

```yaml
apiVersion: inference.networking.x-k8s.io/v1alpha1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters: {blockSizeTokens: 64, maxPrefixBlocksToMatch: 256, lruCapacityPerServer: 31250}
- type: prefix-cache-scorer
- type: kv-cache-utilization-scorer
- type: queue-scorer
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - {pluginRef: prefix-cache-scorer, weight: 3}
  - {pluginRef: kv-cache-utilization-scorer, weight: 2}
  - {pluginRef: queue-scorer, weight: 2}
  - {pluginRef: max-score-picker}
```

Build-time check: run `helm show values` on the pinned chart and confirm the key paths above. If the chart rejects the plugin config, start from the chart's bundled default plugin file and add the three scorers with these weights.

The endpoint is service `router-${MODEL}-epp`, port **8081** (the Envoy listener). Confirm with `kubectl get svc -n inference` and write the result into the README.

Acceptance: EPP logs show endpoint selection for every request. Sending the same long system prompt 20 times with 2 replicas sends most requests to one pod, which shows prefix affinity.

---

## 9. Step 5: The inference call (smoke test)

`scripts/04-smoke.sh MODEL` port-forwards `svc/router-${MODEL}-epp 8081`, then runs `uv run infer-bench smoke --url http://localhost:8081 --model ${MODEL}`.

`smoke.py` uses the **standard library only** (`urllib.request`, `json`). It sends three requests to `/v1/chat/completions` and prints the model output, latency and token usage for each:
1. Plain chat with `chat_template_kwargs.enable_thinking=false` and `max_tokens 128`.
2. Structured output with `response_format: {type: json_schema, json_schema: {name, schema, strict: true}}`. The response must be validated with `json.loads` and its required keys checked.
3. An image request: a small PNG embedded as a base64 data URL, plus the question "Describe this image in one sentence."

Exit code is non-zero if any check fails.

---

## 10. Step 6: Show autoscaling (README walkthrough plus one script)

1. Run a 10-minute load with GuideLLM at a fixed concurrency above one pod's capacity.
2. In parallel, watch `kubectl get hpa,scaledobject,pods,nodeclaims -n inference -w`.
3. Expected: queue and KV triggers go active, replicas go 1→2, Karpenter launches a node, the new pod becomes Ready, and TTFT recovers. After the load stops, scale-in waits through the 10-minute stabilisation window, then the pod goes, then the node goes after 5 minutes empty.

The README documents the measured timings. Cold start is weights download plus extract plus vLLM load. For the 27B archive, expect several minutes; note that `s3prefix` with `runai_streamer` is the optimisation path.

---

## 11. Step 7: Benchmark

### 11.1 Runner (`bench/`)
- `config.py`: typed dataclasses `Target(name, url, model, tokenizer_hf_id)`, `Scenario(...)` and `Slo(ttft_ms, tpot_ms, e2el_ms)`, loaded from `scenarios.yaml` with PyYAML (already a GuideLLM dependency). Validate on load; fail fast with clear errors.
- `guidellm.py`: **pure function** `build_command(target, scenario, mode, results_dir) -> list[str]`. This is the unit-test surface.
- `cli.py` (argparse) subcommands:
  - `smoke`
  - `plan` (prints the commands; dry run)
  - `run` (runs them sequentially through `subprocess`, streams output, and writes per-scenario `benchmarks.json`, `benchmarks.csv` and `benchmarks.html` under `results/<target>/<scenario>/`)
  - `summary` (prints every scenario's CSV rows side by side for both targets, without assuming column names)
- GuideLLM is an optional dependency group: `guidellm[recommended,vision]==0.8.1`.

### 11.2 GuideLLM 0.8.1 syntax to use (v0.7 changed the CLI; don't use the older flags)
- `guidellm run`
- `--backend '{"kind":"openai_http","target":URL,"model":NAME,"request_format":"/v1/chat/completions","extras":{"body":{...}}}'`
- `--tokenizer '{"kind":"huggingface_auto","model":"Qwen/Qwen3.5-4B"}'`. This is required because the served name isn't a Hugging Face id.
- `--data kind=synthetic_text,prompt_tokens=N,output_tokens=M,...` or `--data '{"kind":"huggingface","source":...,"load_kwargs":{"split":...}}'` with `--data-column-mapper`
- Mode `sweep`: `--profile kind=sweep` with `--constraint kind=max_duration,seconds=45`
- Mode `goodput`: `--profile kind=goodput,target_attainment=0.95` with `--metrics '{"kind":"generative","slo":{...}}'`
- One `--output kind=json,path=...` for each format (json, csv, html)
- `--profile` has no default since 0.8.0, so always pass it.

### 11.3 Scenario catalog (`scenarios.yaml`)

| Scenario | Data | Request extras (`extras.body`) | SLO (goodput mode) |
|---|---|---|---|
| `qa` | synthetic, prompt 512 ±128, output 256 ±64 | `enable_thinking: false` | TTFT 500 ms, TPOT 60 ms |
| `coding` | synthetic, prompt 1500 ±300, output 800 ±200 | `enable_thinking: false`, `temperature: 0.2` | TTFT 1000 ms, TPOT 60 ms |
| `reasoning` | synthetic, prompt 256, output 4096 | thinking on | TPOT 60 ms, e2e 300 s |
| `structured` | synthetic, prompt 400, output 300 | `response_format` json_schema (fixed schema in YAML), `ignore_eos: false`, thinking off | TTFT 800 ms, e2e 30 s |
| `long_context` | synthetic, prompt 24000, output 256 | thinking off | TTFT 8000 ms, TPOT 80 ms |
| `images` | HF `lmms-lab/MMBench_EN`, split `test`, columns `image_column: image`, `text_column: question` | thinking off, `max_tokens: 128` | TTFT 1500 ms, TPOT 60 ms |
| `shared_prefix` | synthetic, prompt 256, output 128, `prefix_tokens: 2048`, `prefix_count: 8` | thinking off | TTFT 300 ms, TPOT 60 ms |

`chat_template_kwargs` goes inside `extras.body`. Targets are `qwen35-4b` and `qwen35-27b`, through their router URLs.

### 11.4 In-cluster run
- `bench/Dockerfile`: `FROM ghcr.io/vllm-project/guidellm:v0.8.1` (confirm the exact tag on GHCR at build time), then `pip install .`.
- `scripts/05-bench.sh` builds the image, pushes it to ECR, and applies `job.yaml`. The Job is pinned to the system nodes, with `backoffLimit 0`.
- The Job uploads `results/` to `s3://${MODEL_BUCKET}/bench-results/<timestamp>/` with `aws s3 sync`. Use a pod identity role that has `s3:PutObject` on that prefix only: add `BenchWriterRole` and its association (namespace `inference`, service account `bench`) to `cluster.yaml`.

### 11.5 Acceptance
- `pytest` covers `build_command` for every scenario and both modes, plus config validation errors.
- `infer-bench plan` output matches the snapshot.
- One full `sweep` run completes against both targets, and the HTML reports open.

---

## 12. Step 8: Teardown (`scripts/99-destroy.sh`)
1. Uninstall the model and router releases, and wait for the GPU nodes to drain away (`kubectl get nodeclaims` empty).
2. Delete the NodePools and the EC2NodeClass.
3. Delete Stack B, then Stack A.
4. Ask for confirmation before each stack deletion, with a `--yes` flag for CI.

---

## 13. Engineering standards for the agent
- **Python**: `src/` layout, type hints everywhere, `mypy --strict` clean, `ruff` (lint and format) clean, `pytest` with no network access in unit tests, the `logging` module (no prints except CLI output), dataclasses, small pure functions, and no global state.
- **Shell**: `set -euo pipefail`, `shellcheck` clean, every script idempotent and re-runnable, and `require_env` checks at the top.
- **Pinning**: all versions live only in `versions.env`, and every script sources it. No `latest` tags anywhere.
- **CI** (`.github/workflows/ci.yaml`): `cfn-lint`, `helm lint`, `helm template | kubeconform`, `shellcheck`, `ruff`, `mypy`, `pytest`. No cloud credentials in CI.
- No secrets in the repo. Models come from S3 through pod identity, so no Hugging Face token is needed except for the benchmark's public datasets.
- The README must cover: prerequisites, the order of make targets, how to call each model, how to read the autoscaling, how to run the benchmark, cost notes (g6.12xlarge on-demand is the main cost) and teardown.

## 14. Build-time verification checks (each has a decided fallback)
| Check | Fallback |
|---|---|
| vLLM v0.35.0 image (CUDA 13.2.1) starts on the pinned AL2023 NVIDIA AMI (`nvidia-smi` shows the driver) | Use the vLLM v0.35.0 image variant built for an older CUDA from the release's published tags. Do not change the AMI. |
| Qwen3.5-27B accepts TP=4 (vLLM checks head divisibility at startup) | Switch the 4-GPU model to Qwen3.5-35B-A3B **FP8** on g6.12xlarge only (remove g5 from `gpu-4x`). |
| `boto3` is importable in the vLLM image | Build the fetcher image described in 7.2. |
| The llm-d router chart's value keys match section 8 | Adapt the key paths from `helm show values`. The behaviour stays the same. |
| The device plugin schedules on GPU nodes | Fix the affinity in the values. Never install Node Feature Discovery just for this. |

## 15. Resources
- Karpenter 1.15 (GPU-aware DRA, node repair): https://aws.amazon.com/blogs/containers/karpenter-v1-15-gpu-aware-provisioning-smarter-node-repair-and-more/
- Karpenter getting started (official CFN, policies, Helm): https://karpenter.sh/docs/getting-started/getting-started-with-karpenter/
- Karpenter releases: https://github.com/aws/karpenter-provider-aws/releases
- Karpenter and Kubernetes compatibility matrix: https://karpenter.sh/docs/upgrading/compatibility
- EKS GPU NodePools (Auto Mode vs Karpenter, labels): https://docs.aws.amazon.com/eks/latest/userguide/ml-node-pools.html
- EKS: autoscale inference with KEDA: https://docs.aws.amazon.com/eks/latest/userguide/ml-inference-autoscaling-hpa-keda.html
- EKS: load and serve models (Run:ai streamer from S3): https://docs.aws.amazon.com/eks/latest/userguide/ml-inference-load-serve-model.html
- EKS Kubernetes versions: https://docs.aws.amazon.com/eks/latest/userguide/kubernetes-versions-standard.html
- EC2 accelerated instance specs: https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html
- vLLM releases: https://github.com/vllm-project/vllm/releases
- vLLM metrics: https://docs.vllm.ai/en/latest/design/metrics/
- vLLM Run:ai model streamer: https://docs.vllm.ai/en/latest/models/extensions/runai_model_streamer/
- vLLM recipes, Qwen3.5: https://recipes.vllm.ai/Qwen/Qwen3.5-27B and https://recipes.vllm.ai/Qwen/Qwen3.5-9B
- Qwen3.5 collection: https://huggingface.co/collections/Qwen/qwen35
- llm-d Router (standalone chart): https://github.com/llm-d/llm-d-router and https://llm-d.ai/docs/api-reference/artifacts
- llm-d EPP configuration: https://llm-d.ai/docs/architecture/core/router/epp/configuration
- llm-d 1.0 guides (env.sh pins router v1.0.0, GAIE v1.6.2): https://github.com/llm-d/llm-d/tree/release-1.0/guides
- Gateway API Inference Extension: https://github.com/kubernetes-sigs/gateway-api-inference-extension
- KEDA: https://keda.sh/ and chart releases https://github.com/kedacore/charts/releases
- NVIDIA k8s-device-plugin: https://github.com/NVIDIA/k8s-device-plugin
- GuideLLM docs 0.8: https://vllm-project.github.io/guidellm/0.8.0/ (datasets, backends, SLOs, outputs, images)
- GuideLLM releases: https://github.com/vllm-project/guidellm/releases
- Inference Perf (alternative benchmark from k8s wg-serving): https://github.com/kubernetes-sigs/inference-perf
