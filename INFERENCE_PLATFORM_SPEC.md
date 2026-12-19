# Inference platform build spec (for a coding agent)

**Audience:** an AI coding agent working inside a corporate AWS environment, with a human operator available.
**Written:** 19 December 2026 (version 2). Versions below were current then. You must verify them (see section 3).
**Goal in one line:** a production-grade, low-maintenance LLM inference platform on Amazon EKS (g5/g6 GPUs). It:
- serves one single-GPU model and one 4-GPU tensor-parallel model
- autoscales on inference metrics and routes with KV-cache awareness
- sits behind the company's Envoy AI gateway
- runs in dev, staging and prod accounts through GitLab and Argo CD
- is highly available across AZs in one region
- never stores prompt or output content
- ships with tests, a benchmark, SLOs, dashboards, runbooks and failure drills

---

## 0. How to work with this document

This environment is **behind company infrastructure**. Assume that things which work on the public internet may not work here:
- public registries, GitHub downloads, PyPI, Hugging Face, public Helm repos
- IAM role creation, default AMIs, outbound network access

Some facts in this spec will be wrong for this environment, and some things you'll need are unknown to the author. That is expected. Your job is to **discover, verify, decide and record**.

### 0.1 Operating rules

1. **Discover before you build.** Complete Phase 0 (section 3) before writing infrastructure code. Record every finding in `docs/ENVIRONMENT.md`.
2. **Verify, never assume.** Do not trust any version, image name, chart key, flag, metric name or API field in this spec, or from your own memory, until you have checked it against the real artifact. Use `helm show values`, `--help`, the image itself, `kubectl explain`, the CRD schema, or the running service's `/metrics`.
3. **Use the decision rules.** Where a section offers a default with alternatives, apply its "Decide by" rule. If no rule covers the situation, choose the option that:
   - (a) works in this environment,
   - (b) has the fewest moving parts,
   - (c) is maintained upstream or by the company platform team,
   - (d) is reversible.
4. **Record every decision.** Each non-default choice gets a short decision record in `docs/adr/NNNN-title.md` (template in section 16). Include what you tried, the evidence, the options considered and the choice.
5. **Keep the intent, adapt the means.** The **fixed requirements** in section 2.1 must hold. Everything in section 2.2 is adaptable.
6. **Stop and ask the human only for the escalation cases in section 2.3.** For everything else, decide, record and continue.
7. **No secrets in the repo, no credentials in chat or logs.** Use the company secret store and workload identity.
8. **Small, verifiable increments.** Finish each step's acceptance checks before starting the next. Commit per step.
9. **Never weaken security controls to make something work.** That includes disabling TLS verification, turning off SCP-protected settings, using public endpoints where private ones are required, or running as privileged without need. If a control blocks you, find the sanctioned path or escalate.

---

## 1. What we are building

### 1.1 Scope
1. **Single-GPU serving.** A model that fits on one GPU, with pods autoscaled on inference saturation signals (queue depth, KV-cache usage, TTFT). Karpenter adds and removes GPU nodes.
2. **Multi-GPU serving.** One model sharded with tensor parallelism across **4 GPUs on one node** (TP=4), with the same autoscaling.
3. **KV-aware routing.** A router that sends each request to the best replica using prefix-cache affinity, KV-cache utilisation and queue depth.
4. **An inference call** through that router, proven by automated smoke tests.
5. **A benchmark** that runs one scenario catalog against both deployments: Q&A, coding, reasoning, structured output, long context, images and shared prefix.
6. **Operability.** SLIs and SLOs as code, alerts, GPU saturation visibility, three levels of dashboards, runbooks and CI.
7. **Production front door.** Integration with the company's existing Envoy AI gateway, which handles auth, quotas, PII handling and metering (9.1).
8. **Three environments.** dev, staging and prod in separate AWS accounts, deployed by GitLab pipelines (CloudFormation) and Argo CD (in-cluster), with gated promotion (9.2).
9. **High availability** across AZs in one region, with reserved or on-demand baseline capacity and Spot only for burst (9.3).
10. **Safe model releases:** versioned, checksummed, licence-checked, canaried and quality-gated (9.4).
11. **No content storage:** prompts and outputs are never persisted anywhere, and this is enforced by tests (9.5).
12. **Production operations:** load shedding, security hardening, logs and traces, cost governance, failure drills, runbooks and consumer docs (9.6 to 9.12).

### 1.2 Out of scope
- Multi-region, multi-cloud and prefill/decode disaggregation. The design must not block them later (9.13).
- LoRA serving. Leave a documented extension point (9.13).
- Building the gateway itself. This repo specifies and tests the contract with it (9.1).
- Any public endpoint.

### 1.3 Hardware facts the design depends on
- g5 (A10G, 24 GB) and g6 (L4, about 22 GiB usable) come only in **1, 4 or 8 GPUs per instance**. There are no 2-GPU sizes.
- TP=4 therefore runs as **one pod per g6.12xlarge** (4×L4, 48 vCPU, 192 GiB RAM, local NVMe), with g5.12xlarge as the fallback.
- These instances have **no NVLink**, so tensor-parallel traffic goes over PCIe. Expect higher inter-token latency than the GPU count suggests. The benchmark measures this.
- **A10G (g5) has no FP8 hardware; L4 (g6) does.**

### 1.3a Node OS: Bottlerocket (the only OS available)
All nodes, system and GPU, run **Bottlerocket**. GPU nodes use the **NVIDIA variant** for Kubernetes 1.37 (expected name `aws-k8s-1.37-nvidia`; verify). What that changes:
- **NVIDIA drivers and the NVIDIA device plugin are built into the OS.** Do **not** install the device-plugin Helm chart; it would conflict. Verify that GPU nodes advertise `nvidia.com/gpu` with no chart installed. AWS docs say the 1.37 Bottlerocket NVIDIA AMIs also support driver 595 (580 has been the default on earlier variants). Record the actual version from a node and match the vLLM image's CUDA build to it (15).
- **No shell, no SSH, no package manager.** Node configuration is **TOML user data** (`settings.*`), set in the EC2NodeClass and the system node group's launch template. Debugging uses the control container (SSM) and, only if policy allows, the admin container.
- **Two volumes:** `/dev/xvda` (OS, small) and `/dev/xvdb` (data: container images, kubelet, `emptyDir`). The data volume must be large, because the vLLM image is many GB and model archives land in `emptyDir` unless NVMe is used.
- **Corporate CA, proxy and registry mirrors are OS settings:**
  - `settings.pki.<name>` (trusted CA bundle)
  - `settings.network.https-proxy` and `no-proxy`
  - `settings.container-registry.mirrors`, plus credentials if needed
  These must be set from the Phase 0 findings, or image pulls will fail inside the company network.
- **Kernel and kubelet tuning** goes through `settings.kernel.*` and `settings.kubernetes.*`; never through privileged pods writing to the host.

### 1.4 Models
Model weights are in a company S3 bucket as **`.tar.gz` archives** of Qwen3.5 checkpoints (0.8B to 35B).

| Deployment | Model | Precision | Weights | Instances |
|---|---|---|---|---|
| `qwen35-4b` (TP=1) | Qwen3.5-4B | BF16 | about 9 GiB, leaving about 10 GiB for KV cache on an L4 | g6 1-GPU sizes, g5 fallback |
| `qwen35-27b` (TP=4) | Qwen3.5-27B | BF16 | about 52 GiB, about 13 GiB per GPU | g6.12xlarge, g5.12xlarge fallback |

Rejected options, with reasons (do not "improve" these without an ADR):
- **Qwen3.5-9B on 1 GPU in BF16:** about 19 GiB of weights leaves almost no KV cache.
- **Qwen3.5-35B-A3B in BF16 on 4×L4:** about 67 GiB of weights against roughly 81 GiB usable is too tight. If an FP8 checkpoint exists in the bucket, it may replace the 27B on **g6 only**. That needs an ADR and benchmark evidence.

Qwen3.5 notes:
- The models are multimodal and use hybrid attention.
- vLLM flags to verify: `--reasoning-parser qwen3`, and `--enable-auto-tool-choice --tool-call-parser qwen3_coder` for tools.
- Thinking is on by default. Non-reasoning requests send `chat_template_kwargs: {"enable_thinking": false}`.

**Small model for fast iteration.** Use Qwen3.5-0.8B on 1 GPU for early bring-up (Step 3), because it loads quickly. Switch to the two target models once the path works.

---

## 2. Requirements and decisions

### 2.1 Fixed requirements (must hold)
| # | Requirement |
|---|---|
| F1 | AWS, Amazon EKS, **Kubernetes 1.37** (verify it is offered in the target region; see 3.4). |
| F2 | **CloudFormation is the only infrastructure-as-code** for AWS resources. Kubernetes objects use Helm charts and plain manifests. |
| F3 | **Self-managed Karpenter** for GPU nodes, using the 1.15.x line (the only line that supports Kubernetes 1.37). |
| F4 | **vLLM** as the inference engine, with an OpenAI-compatible API. |
| F5 | One reusable Helm chart serves every model; adding a model means adding one catalog/values file. |
| F6 | Autoscaling on **inference signals** (queue depth, KV-cache usage, TTFT), never on GPU memory. vLLM preallocates GPU memory, so it doesn't change with load. |
| F7 | Routing is **KV-cache and prefix aware**, and simple to operate (no service mesh). |
| F8 | Weights come from the company S3 bucket (`.tar.gz`), read through workload identity. |
| F9 | Every version is pinned in one file (`versions.yaml`). No `latest` tags anywhere. |
| F10 | Python for all code we own: typed, tested, `ruff` and `mypy --strict` clean. |
| F11 | Smoke tests, a benchmark, SLOs, alerts and dashboards are code in the repo. |
| F12 | Everything is idempotent and has a documented teardown. |
| F13 | **GitLab** hosts the repository and runs CI/CD (GitLab CI). There is no GitHub tooling. |
| F14 | **Three environments (dev, staging, prod) in separate AWS accounts**, one region each. CloudFormation goes through GitLab pipelines; everything in-cluster goes through **Argo CD**. Prod changes need approval in a GitLab protected environment. |
| F15 | The **company Envoy AI gateway is the only entry point.** Routers accept traffic only from it, over mTLS (9.1, 9.7). |
| F16 | **High availability in prod:** at least 2 replicas per model across at least 2 AZs; baseline on reserved or on-demand capacity; Spot only for burst (9.3). |
| F17 | **Never store prompt or output content** in logs, traces, metrics, events, dumps, disk caches or results, in any environment. Enforced by automated canary tests (9.5). |
| F18 | Model releases are **versioned, checksum-verified, licence-checked, canaried and quality-gated** (9.4). |
| F19 | **Bottlerocket** is the node OS for all nodes: the NVIDIA variant for GPU nodes, the standard variant for system nodes (1.3a). |

### 2.2 Adaptable decisions: defaults, alternatives and how to decide
| Area | Default | Alternatives | Decide by |
|---|---|---|---|
| Kubernetes version | 1.37 | Newest version the company allows | If 1.37 is blocked by policy or the region, use the newest allowed version, then confirm Karpenter compatibility on karpenter.sh "Compatibility". |
| Bottlerocket image selection | Karpenter alias `bottlerocket@<pinned version>` (Karpenter picks the NVIDIA variant for GPU instances; verify) | Company-approved Bottlerocket AMI IDs or tags, or the SSM parameter `/aws/service/bottlerocket/aws-k8s-1.37-nvidia/x86_64/<version>/image_id` | If the company publishes approved Bottlerocket AMIs, select them by ID or tag. Otherwise pin the alias version. Never use `latest`. |
| Model download location | Local NVMe (instance store) via Karpenter `instanceStorePolicy: RAID0` | A large `/dev/xvdb` data volume (gp3, 300Gi or more) | Use RAID0 if Karpenter supports it for Bottlerocket in the pinned version (verify). Otherwise size `/dev/xvdb` for the image plus 2× the largest archive. |
| Workload identity | EKS Pod Identity | IRSA (OIDC provider) | Use Pod Identity if the `eks-pod-identity-agent` add-on can be installed and policy allows it. Otherwise IRSA. |
| Router | llm-d Router standalone chart (EPP plus Envoy sidecar, no Gateway API controller) | Gateway API Inference Extension `InferencePool` behind an existing company Gateway (Envoy Gateway, kgateway, Istio) | If the company already runs a Gateway API controller that supports InferencePool, use it. Otherwise standalone. Last resort if neither image can be obtained: a plain ClusterIP Service (lose KV-aware routing, record an ADR). |
| Metrics store for autoscaling | In-cluster Prometheus (kube-prometheus-stack, trimmed) | Amazon Managed Prometheus (KEDA queries it with SigV4); company Prometheus; Datadog (KEDA Datadog scaler) | KEDA needs a queryable, low-latency source. Prefer in-cluster unless the company mandates a central system **and** KEDA can query it. Central systems may still receive data via remote-write. |
| Dashboards | Grafana dashboards as code (JSON generated from code in `dashboards/`) | Company Grafana; Amazon Managed Grafana; Datadog dashboards | Target whatever the company already runs. Don't deploy Grafana if one exists. |
| SLO tooling | Sloth (YAML to rules plus burn-rate alerts) | Pyrra; hand-written recording rules (12.3) | Use Sloth if the binary or container can be obtained. Otherwise hand-written rules. |
| Task runner | Taskfile (`task`) | `make` | Use `task` if it can be installed from an approved source. Otherwise Make, with the same target names. |
| Argo CD placement | One Argo CD per cluster (pull model) | Company-managed central Argo CD | Use the central one if the company runs it and has a sanctioned cluster registration process. Otherwise per cluster (9.2). |
| Gateway to router path | In-cluster Service (if the gateway runs in the same cluster) | Internal NLB plus VPC endpoint service (PrivateLink) if the gateway is in another VPC or account | Phase 0 (3.6) decides from where the gateway runs and how it reaches its upstreams. |
| Certificate issuer for mTLS | cert-manager with the company PKI issuer | AWS Private CA issuer; the gateway team's issuer | Use whatever the gateway already trusts. |
| Router to vLLM encryption | Plaintext inside the namespace, protected by NetworkPolicy | vLLM TLS plus Envoy upstream TLS | If company policy requires encryption on every hop, enable TLS (9.7). |
| Tracing and log backends | Company backends | An OpenTelemetry Collector in this repo, exporting to the company backend or AWS X-Ray/CloudWatch | Use company backends; deploy a collector only if none is reachable (9.8). |
| Long-term metrics | Remote-write to the company store | Amazon Managed Prometheus | Use the company store if it accepts remote-write. |
| Base capacity | On-Demand Capacity Reservations in prod | Plain on-demand | Use reservations if Karpenter's pinned version supports them and reservations exist or are approved (9.3). |
| Secrets sync (if any are needed) | External Secrets Operator | Secrets Store CSI driver | Use whichever the company sanctions. |
| Failure injection | AWS Fault Injection Service | Manual cordon, drain and scale actions | Use FIS if Phase 0 shows it's allowed (9.10). |
| Benchmark tool | GuideLLM 0.8.1 | `vllm bench serve` (ships in the vLLM image) | Use GuideLLM if its package or image can be obtained. Otherwise `vllm bench serve` with the same scenarios. |
| Smoke and contract tests | pytest with the `openai` Python SDK | pytest with `httpx` | Use `openai` if it is on the internal index. Otherwise `httpx` (stdlib-only is acceptable too). |
| Weight loading | Init container downloads the tar.gz (multipart) to local NVMe and extracts it | Untarred S3 prefix with `--load-format runai_streamer`; shared FSx for Lustre cache | Keep tar.gz unless cold start is unacceptable (over about 15 minutes for the 27B). Then propose the untar-to-prefix conversion in an ADR. |
| Artifact sources | Public registries | Internal mirror (ECR pull-through cache, private ECR, Artifactory, Nexus, Harbor) | Phase 0 egress probes decide. Mirror everything that isn't reachable (section 4). |

### 2.3 Escalate to the human only when
- A **fixed requirement** (2.1) cannot be met.
- You would need to **create, broaden or bypass** IAM permissions, SCPs, permission boundaries, network rules or security tooling beyond what your role already allows.
- An action **costs significant money** or is **hard to reverse**. This includes:
  - GPU capacity beyond the limits in `environments/<env>/capacity.yaml`
  - in dev, any g6.12xlarge running longer than 2 hours
  - deleting stacks or resources you didn't create
  - anything in a production account
- A required artifact (image, chart, package, AMI, model) is **unobtainable** through every sanctioned route.
- Any data handling question (model weights or prompts leaving the account or region), or any data-handling canary hit (9.5). Treat a hit as a security incident.
- A change is needed in **another team's system**, such as the gateway configuration, PKI, central Argo CD or log pipeline. Prepare it as a merge request or ticket for that team, then escalate.
- Cross-account access (deploy roles, PrivateLink) that doesn't exist yet.
- Prod deployment approval. This always goes through the GitLab protected environment; never bypass it.

When you escalate, give:
- **What is blocked:** the exact error.
- **What you tried.**
- **2 or 3 concrete options,** with trade-offs.
- **Your recommendation.**

Continue with any independent work while you wait.

---

## 3. Phase 0: environment discovery (do this first)

Write findings to `docs/ENVIRONMENT.md` using the template in section 16.1. Every item records: the command run, the result, and the conclusion.

### 3.1 Identity and account
- `aws sts get-caller-identity`: account, role, partition (`aws` or `aws-us-gov` or `aws-cn`), region.
- Can this role create IAM roles and policies? Test with an `iam:SimulatePrincipalPolicy` call, or a dry-run CloudFormation change set. Record:
  - any **required permission boundary**
  - any **required role path or name prefix**
  - **required tags**
  - whether `CAPABILITY_NAMED_IAM` is permitted
- Is there a required **CloudFormation service role** (`--role-arn`)? Are stack policies or termination protection mandated?
- KMS: is a customer-managed key required for EKS secrets, EBS and S3? Record the key ARNs.

### 3.2 Network and egress
Record the proxy settings (`HTTPS_PROXY`, `NO_PROXY`) and the corporate CA bundle path. Then probe each endpoint and record **reachable, blocked or proxied**. Use short timeouts, and never disable TLS verification.

```
public.ecr.aws  ghcr.io  registry-1.docker.io  quay.io  nvcr.io  registry.k8s.io
github.com  raw.githubusercontent.com  objects.githubusercontent.com
pypi.org  files.pythonhosted.org  huggingface.co
nvidia.github.io  kedacore.github.io  prometheus-community.github.io
api.ecr.<region>.amazonaws.com  s3.<region>.amazonaws.com
```

Probe **from the workstation or CI runner and from inside the VPC** (a pod or an SSM session), because they often differ.

Then check the VPC itself:
- **VPC endpoints:** which exist? (`ec2:DescribeVpcEndpoints`: S3 gateway, ECR api/dkr, STS, EKS, EKS Auth, EC2, SQS, SSM, CloudWatch Logs, Elastic Load Balancing, KMS.)
- **Private subnets:** which have NAT egress and which are isolated? Record their AZs and free IP addresses.

### 3.3 Artifact sources
- Is there an internal **container registry or mirror** (ECR pull-through cache rules, Artifactory, Nexus, Harbor)? What are the naming conventions, and how does authentication work from nodes and CI?
- Is there an internal **PyPI index**? Record its URL and the config for uv (`UV_DEFAULT_INDEX` or `uv.toml`) and pip (`pip.conf`).
- Is there an internal **Helm/OCI chart** repository?
- Is there a **Hugging Face mirror**? This decides tokenizer and dataset sourcing for the benchmark.
- Are **approved base images** required for images we build?

### 3.4 EKS and EC2 capability
- `aws eks describe-cluster-versions` (or the console): is 1.37 offered here, and when does its standard support end?
- `aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=g6.2xlarge,g6.4xlarge,g6.12xlarge,g5.2xlarge,g5.12xlarge`: which AZs have them? Intersect with your subnets' AZs.
- Service Quotas: "Running On-Demand G and VT instances" (L-DB2E81BA) and "All G and VT Spot Instance Requests" (L-3819A6DF), in vCPUs. You need at least 64 On-Demand.
- **Bottlerocket:**
  - Which variants and versions are approved (an SCP `ec2:ImageId` condition, approved AMI lists, SSM parameters)? Confirm that an NVIDIA variant for Kubernetes 1.37 is available in the region.
  - Is the admin container allowed?
  - Which `settings.*` keys does the company mandate (PKI, proxy, mirrors, NTP, kernel lockdown, logging)? Is there a company base TOML to merge with ours?
- Is there an existing EKS cluster you should use instead of creating one? If so, record its version, add-ons, existing Karpenter and existing Prometheus or Argo CD.

### 3.5 Model artifacts
- List the bucket prefix. Record the archive names and sizes.
- **Inspect the archive structure without extracting it fully:** `aws s3 cp s3://.../Qwen3.5-4B.tar.gz - | tar -tzf - | head -50`. Record:
  - whether there is a top-level directory
  - where `config.json` and `tokenizer*` files sit
  - whether the archive is really gzip (it may be zstd or plain tar)
- Is the bucket encrypted with a KMS key? The weight-reader role then needs `kms:Decrypt`.

### 3.6 Observability and operations
- What does the company use for metrics, logs, traces, dashboards and paging (Prometheus, AMP, Datadog, Splunk, Grafana, PagerDuty, Opsgenie)?
- Is there a required log shipper or agent DaemonSet? It must tolerate the GPU taint.

### 3.6a Front door and platform services
- **The Envoy AI gateway:**
  - where it runs (cluster, VPC, account)
  - how it reaches upstreams (in-cluster Service, internal NLB, PrivateLink)
  - whether it supports mTLS to upstreams, and which CA it trusts
  - whether it supports weighted traffic splits between model versions
  - which headers it sets (tenant, tier, request id, `traceparent`)
  - how tenants, quotas and limits are configured (its config format and repository)
  - whether it can consume a saturation signal for load shedding
  - who the owning team is
- **Argo CD:** is there a central instance? Otherwise, is a per-cluster install allowed?
- **PKI:** cert-manager present? A company issuer? AWS Private CA?
- **Log platform and agent, OpenTelemetry Collector endpoint, tracing backend, long-term metrics store** (remote-write URL and authentication).
- **Secrets:** the sanctioned secret store and sync mechanism.
- **AWS Fault Injection Service:** is it allowed, and in which accounts?
- **Capacity reservations:** do On-Demand Capacity Reservations for g6.2xlarge and g6.12xlarge exist in prod, or can they be requested?
- **Approved licences** for model weights (for `catalog/licences.yaml`).

### 3.7 Policy in the cluster
- Is admission policy enforced (Kyverno, Gatekeeper, Pod Security Admission level)? Record the rules that will affect us:
  - non-root
  - read-only root filesystem
  - registry allow-lists
  - required labels and resource limits
  - privileged DaemonSets, which the DCGM exporter needs (the device plugin is built into Bottlerocket)

### 3.8 Source control and CI (GitLab)
- **Runners:** GitLab version and runner types (shared or group runners, tags). Is there a runner **inside each AWS account's VPC**? Private EKS endpoints need one, or SSM-based access.
- **AWS authentication:** is GitLab OIDC (`id_tokens`) trusted by AWS in each account? What are the deploy role names?
- **Protected branches and environments,** merge request approval rules, CODEOWNERS support (`.gitlab/CODEOWNERS`).
- **Security templates:** which are available and mandated (SAST, Dependency Scanning, Container Scanning, Secret Detection, licence compliance)?
- **Renovate:** is a Renovate bot available on the GitLab instance? Is the GitLab container registry allowed for our images, or must they go to ECR or Artifactory?

### 3.9 Phase 0 exit criteria
- `docs/ENVIRONMENT.md` answers every item above.
- `versions.yaml` is updated with **verified** versions (3.10) and the **resolved source** for each artifact: public URL or internal mirror path.
- ADRs exist for every adaptable decision that departs from its default.

### 3.10 Version verification rules
- Start from the pins in section 17. For each one, check the actual latest **patch** in the same minor version through the sanctioned source.
- Taking a newer **patch** is fine.
- A newer **minor** version needs an ADR with release-note review (breaking changes, CRD changes) and compatibility checks:
  - Karpenter against Kubernetes
  - vLLM image CUDA version against the GPU driver on the AMI
  - llm-d router against the InferencePool CRD version
- If a pinned version **does not exist**, find the closest real version and record it. The author's information may be wrong.

---

## 4. Mirroring and supply chain (if Phase 0 found blocked sources)

Create `scripts/mirror.py` (Python, typed) plus a task `mirror`. It:
1. Reads `versions.yaml`, which lists charts and their versions.
2. For each chart, pulls it from the sanctioned source and **renders it with our values** (`helm template ... -f our-values.yaml`). From the render it extracts **every** `image:` reference, including init containers and sidecars. Do not hand-maintain the image list; derive it.
3. Copies each image to the internal registry, keeping the digest. Use `crane`, `skopeo` or `oras`, whichever is approved and available.
4. Pushes charts to the internal OCI registry.
5. Writes `mirror-lock.yaml`: source, destination, digest and date.

Charts and manifests then reference images through one value, `global.registry`, or per-chart image repository overrides. **Pin images by digest** in production values.

Other blocked downloads:
- **Karpenter's CloudFormation template** comes from GitHub raw (Step 2). **Vendor it** into `infra/cfn/vendor/karpenter-<version>.yaml`, recording the source URL and SHA-256 in `versions.yaml`. If GitHub is blocked, ask the human to supply the file, or fetch it from an approved mirror.
- **InferencePool CRDs** are fetched with `kubectl apply -k` from GitHub. **Vendor** the rendered CRD YAML into `platform/crds/gaie-<version>.yaml`.
- **The corporate CA** must be trusted by every image we build (bench image, any fetcher image) and by Python tools (`SSL_CERT_FILE`, or `UV_NATIVE_TLS=true` for uv).
- **Bottlerocket nodes** must trust the CA and use the mirrors through `settings.pki` and `settings.container-registry.mirrors` (1.3a). That applies to every EC2NodeClass and to the system node group's launch template.

---

## 5. Architecture

```mermaid
flowchart LR
  subgraph Clients
    APPS[Internal apps]
    SMOKE[Smoke tests / probes<br/>pytest CronJob]
    BENCH[Benchmark Job<br/>GuideLLM]
  end
  GW[Company Envoy AI gateway<br/>auth, quotas, PII, metering, splits]
  subgraph EKS["EKS (private endpoint)"]
    subgraph R1["Router: qwen35-4b"]
      E1[Envoy] --> X1[EPP: prefix + KV + queue]
    end
    subgraph R2["Router: qwen35-27b"]
      E2[Envoy] --> X2[EPP]
    end
    subgraph NP1["GPU class 1x: base + burst pools, g6 1-GPU, g5 fallback"]
      A1[vLLM TP=1]:::p
      A2[vLLM TP=1]:::p
    end
    subgraph NP4["GPU class 4x: base + burst pools, g6.12xlarge, g5.12xlarge"]
      B1[vLLM TP=4]:::p
    end
    PROM[Prometheus] --> KEDA[KEDA] --> HPA[HPA]
    DCGM[DCGM exporter] --> PROM
    KARP[Karpenter 1.15.x]
    SYS[System node group<br/>Karpenter, KEDA, Prometheus, routers]
  end
  S3[(S3: Qwen3.5 .tar.gz)]
  APPS & SMOKE --> GW
  GW -->|mTLS| E1 & E2
  BENCH -. staging only, direct .-> E1 & E2
  X1 --> A1 & A2
  X2 --> B1
  A1 & A2 & B1 -. /metrics .-> PROM
  HPA -->|replicas| A1 & B1
  HPA -. pending pods .-> KARP -->|EC2| NP1 & NP4
  S3 -->|init container| A1 & B1
  classDef p fill:#eef,stroke:#335
```

- **Request path:** client to the company gateway (auth, quotas, PII), then over mTLS to the router's Envoy. Envoy asks the EPP to pick a pod (ext-proc), then forwards to vLLM.
- **Probes** go through the gateway, so they test the real path. The **benchmark** may target routers directly in staging only, through a dedicated NetworkPolicy exception, to isolate engine performance. A second run through the gateway measures the gateway's overhead.
- **Layout:** the same layout exists in each of three accounts (dev, staging, prod). Model pods are spread across at least 2 AZs.
- **Scale path:** vLLM metrics to Prometheus to KEDA to the HPA. Pending pods make Karpenter launch a GPU node; empty nodes are removed.

---

## 6. Build steps (each ends with acceptance checks)

### Step 1: Infrastructure (CloudFormation)

**6.1 Stack A: Karpenter's IAM, SQS and node role.** Use Karpenter's official template for the pinned version, vendored (section 4). It creates:
- the node role `KarpenterNodeRole-${ClusterName}`
- the controller managed policies (verify their names inside the vendored file; at 1.15.x there were six `KarpenterController*Policy-${ClusterName}` policies)
- the interruption SQS queue named `${ClusterName}`, with its EventBridge rules

If the company requires permission boundaries, a role path or tags, **add parameters to the vendored copy** (`PermissionsBoundary`, `RolePath`, `Tags`). Keep the diff minimal and record it in an ADR.

Deploy it with `aws cloudformation deploy ... --capabilities CAPABILITY_NAMED_IAM`, plus `--role-arn` and `--tags` if Phase 0 says so.

**6.2 Stack B: `infra/cfn/cluster.yaml` (hand-written).** Parameters:
- `ClusterName`, `KubernetesVersion` (default `1.37`)
- `VpcId`, `PrivateSubnetIds`
- `SystemInstanceType` (default `m7i.xlarge`)
- `EndpointPublicAccess` (default `false`)
- `AdminRoleArn` (optional)
- `ModelBucket`, `ModelPrefix`, `ModelKmsKeyArn` (optional)
- `PermissionsBoundaryArn` (optional), `RolePath` (optional)
- `BenchResultsPrefix`

Resources:
1. **Cluster role** with `AmazonEKSClusterPolicy`.
2. **`AWS::EKS::Cluster`:**
   - private endpoint only, unless Phase 0 allows public
   - `AccessConfig.AuthenticationMode: API`, `BootstrapClusterCreatorAdminPermissions: true`, `BootstrapSelfManagedAddons: false`
   - control-plane logging on
   - secrets encryption with KMS if required
3. **Managed add-ons:** `vpc-cni` (with NetworkPolicy enforcement enabled in its configuration values; verify the key), `kube-proxy`, `coredns`, `eks-node-monitoring-agent`, `aws-ebs-csi-driver` (for Prometheus volumes), plus `eks-pod-identity-agent` if Pod Identity was chosen (2.2). Use `ResolveConflicts: OVERWRITE`. `coredns` depends on the system node group; the node group depends on `vpc-cni` and `kube-proxy`.
4. **System node role and `AWS::EKS::Nodegroup`:** `AmiType: BOTTLEROCKET_x86_64` (or the approved Bottlerocket AMI through a launch template), with a launch template carrying the Bottlerocket TOML settings (PKI, proxy, mirrors, company base settings). Min/desired 3, max 6, across all private subnets (at least 2 AZs). Label `role=system`.
5. **`AWS::EKS::AccessEntry`** of type `EC2_LINUX` for the Karpenter node role.
6. **Karpenter controller role:** Pod Identity trust (`pods.eks.amazonaws.com`, `sts:AssumeRole` and `sts:TagSession`), or an IRSA trust. Attach the Stack A policies **by ARN**. Add the matching association for `kube-system/karpenter`.
7. **Model reader role:**
   - `s3:GetObject` on `${ModelBucket}/${ModelPrefix}*`
   - `s3:ListBucket` with a prefix condition
   - `kms:Decrypt` if the bucket uses a CMK
   - association for `inference/model-reader`
8. **Bench writer role:** `s3:PutObject` on `${ModelBucket}/${BenchResultsPrefix}*` only, plus its association for `inference/bench`.
9. **Optional admin access entry** using `AmazonEKSClusterAdminPolicy`.
10. **`AWS::Budgets::Budget`** for the account (9.9), plus the required tags on every resource.
11. **Optional internal NLB plus `AWS::EC2::VPCEndpointService`,** if the gateway reaches the routers through PrivateLink (2.2). The allowed principals come from Phase 0.
12. **Outputs:** cluster name, endpoint, cluster security group ID, role ARNs.

Every role takes the boundary and path parameters if they are provided.

**Acceptance:**
- `cfn-lint` and (if available) `cfn-guard` pass.
- The stack reaches CREATE_COMPLETE.
- `kubectl get nodes` shows 3 Ready system nodes in at least 2 AZs.
- The core add-on pods are Running.

### Step 2: Platform add-ons
Install everything with `helm upgrade --install --version <pinned> --wait`, from the resolved sources.

1. **Karpenter** in `kube-system`:
   - set `settings.clusterName` and `settings.interruptionQueue`
   - controller requests/limits of 1 CPU and 1Gi
   - keep the chart's default affinity (it keeps the controller off Karpenter-managed nodes)
2. **`EC2NodeClass gpu`** (an envsubst or Python-rendered template):
   - the node role from Stack A
   - `amiFamily`/`amiSelectorTerms`: Bottlerocket, either a pinned `bottlerocket@<version>` alias or approved AMI IDs or tags (2.2). Verify on a launched node that it is the NVIDIA variant (`nvidia.com/gpu` allocatable appears with no device-plugin chart).
   - `userData`: Bottlerocket TOML with `settings.pki`, proxy, `settings.container-registry.mirrors` and the company base settings. Karpenter merges its own required settings; verify the merge result on a node.
   - `subnetSelectorTerms`: one `id:` entry per private subnet (no tagging needed)
   - `securityGroupSelectorTerms`: the cluster security group ID
   - `instanceStorePolicy: RAID0`, so the model `emptyDir` lands on NVMe, if supported for Bottlerocket (2.2); otherwise a large data volume
   - `blockDeviceMappings`: `/dev/xvda` 10Gi gp3 (OS) and `/dev/xvdb` gp3 200Gi, or 300Gi or more without RAID0 (data). Both encrypted (KMS if required).
   - IMDSv2 required, hop limit 1
   - company tags
3. **NodePools.** Both pools share:
   - taint `nvidia.com/gpu=true:NoSchedule`
   - `consolidationPolicy: WhenEmpty`, `consolidateAfter: 5m`; never repack running GPU pods
   - `budgets: [{nodes: "1"}]`, `expireAfter: 720h`

   Per pool:
   - **1-GPU class:** families `[g6, g5]`, GPU count `1`, size `NotIn [xlarge]` (the xlarge has only 16 GiB RAM).
   - **4-GPU class:** instance types `[g6.12xlarge, g5.12xlarge]`.
   - Each class is split into a **base** pool (weight 100, `[reserved, on-demand]`, limits sized to the environment's baseline) and a **burst** pool (weight 10, `[spot, on-demand]`): `gpu-1x-base`, `gpu-1x-burst`, `gpu-4x-base`, `gpu-4x-burst` (9.3). Limits per environment live in `environments/<env>/capacity.yaml`.
   - Model pods select their class with the label `gpu-class: 1x` or `gpu-class: 4x`, which both pools of a class carry. They never select a pool by name.
4. **NVIDIA device plugin: built into Bottlerocket. Do not install it.** Verify that GPU nodes show `nvidia.com/gpu` allocatable. Device-plugin options such as time-slicing are Bottlerocket settings (`settings.kubelet-device-plugins.nvidia.*`; verify the key). Leave them at their defaults: whole GPUs only. Never disable the built-in plugin (that is only for the DRA driver, which this project doesn't use).
5. **DCGM exporter** (NVIDIA chart): node affinity `karpenter.k8s.aws/instance-gpu-manufacturer In [nvidia]`, tolerate the GPU taint. **Verify that it runs on Bottlerocket NVIDIA nodes:** it needs the NVIDIA container runtime to inject the driver libraries, so check that the pod starts and returns metrics. If it can't run, see the fallback in section 15. Enable the **profiling** fields `DCGM_FI_PROF_SM_ACTIVE`, `DCGM_FI_PROF_DRAM_ACTIVE` and `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`, plus power, clocks, XID errors, framebuffer used/free, and PCIe bytes.
   - **Verify on A10G and L4** that the profiling fields return values.
   - If they don't, record it and fall back to device-level fields.
   - Do not run a second profiler at the same time; DCGM profiling conflicts with Nsight.
6. **Prometheus** (kube-prometheus-stack, trimmed):
   - `fullnameOverride: prom`
   - disable alertmanager, grafana, node-exporter and the default rules (unless the company wants them)
   - keep **kube-state-metrics**, which the HPA and pod alerts need
   - `podMonitorSelectorNilUsesHelmValues: false` and `serviceMonitorSelectorNilUsesHelmValues: false`
   - 2 days of retention
   - remote-write to the company metrics system if required
7. **KEDA** (the alternative from 2.2 if a central metrics system is mandated).
8. **InferencePool CRDs** (vendored).
9. **Namespace `inference`** with service accounts `model-reader` and `bench`.

**Acceptance:**
- All releases report deployed.
- A throwaway pod requesting 1 GPU (an approved CUDA base image) makes Karpenter launch a g6 Bottlerocket NVIDIA node, and `nvidia-smi` inside the pod shows one L4. Bottlerocket has no host shell, so all GPU checks run from pods.
- DCGM metrics for that GPU appear in Prometheus.
- After deleting the pod, the node is removed within about 5 minutes.
- Record the Bottlerocket variant and version and the driver version (from `nvidia-smi` in the pod) in `ENVIRONMENT.md`.

### Step 3: First inference call (bring-up)
Deploy **Qwen3.5-0.8B** with the model chart (section 7), with no router and no autoscaling. Port-forward or use an in-cluster pod, and call `/v1/models` and `/v1/chat/completions`.

**Acceptance:** a correct answer comes back, and the init-container logs show download and extract timings.

### Step 4: Target models
Deploy `qwen35-4b` and `qwen35-27b` using catalog entries (section 7.5).

**Acceptance:**
- Both are Ready.
- The TP=4 pod schedules alone on a g6.12xlarge and loads.
- If Qwen3.5-27B rejects TP=4 (vLLM checks head divisibility at startup), follow the fallback in section 15.

### Step 5: Router
Install one llm-d router release per model (section 8). Send requests through it.

**Acceptance:**
- The EPP logs show endpoint picks.
- With 2 replicas, repeating one long system prompt lands mostly on one replica (prefix affinity).

### Step 6: Autoscaling
Enable the KEDA ScaledObjects (section 7.4). Generate load (GuideLLM, constant concurrency above one replica's capacity, 10 minutes).

**Acceptance:**
- Replicas go 1 to 2, Karpenter adds a node, and TTFT recovers.
- After the load stops, scale-in happens after the stabilisation window, then the empty node is removed.
- Record the timings in the README.

### Step 7: Tests (section 10)
Unit, contract, smoke (also scheduled as a probe CronJob) and e2e.

**Acceptance:** all green in GitLab CI; the probe CronJob reports to Prometheus.

### Step 8: Benchmark (section 11)
**Acceptance:**
- One full run against both models.
- Results in S3 and an HTML report.
- A regression baseline committed.

### Step 9: Observability (section 12)
SLOs, alerts, dashboards and runbooks.

**Acceptance:**
- The L0 dashboard shows live SLO status for both models.
- Killing a model pod fires the expected alert, and the runbook link works.

### Step 10: CI and hygiene (section 13)
**Acceptance:** a merge request runs the full check suite in GitLab CI. Renovate, or its equivalent, opens a version-bump merge request against `versions.yaml`.

### Step 11: Environments and GitOps (9.2)
1. Bootstrap the staging and prod accounts with the same stacks through their GitLab pipelines.
2. Install Argo CD.
3. Move every in-cluster component to ApplicationSets with per-environment overlays.

**Acceptance:** the promotion and rollback checks in 9.2 pass.

### Step 12: Production hardening (9.3, 9.5 to 9.9)
HA settings, base/burst capacity, NetworkPolicies, mTLS, the content-scrubbing collector, logs and traces, long-term metrics, budgets and tags.

**Acceptance:** the checks in 9.3, 9.5, 9.6, 9.7 and 9.8 pass in staging.

### Step 13: Gateway integration (9.1)
1. Write `docs/gateway-contract.md`.
2. Prepare the gateway configuration merge request for the gateway team.
3. Once it's merged, point the probes and contract tests at the gateway.

**Acceptance:** the checks in 9.1 pass in staging, then in prod.

### Step 14: Release process (9.4)
Catalog versioning, checksum verification, the licence gate, canary automation and the evaluation gate.

**Acceptance:** the checks in 9.4 pass, including an automatic canary halt.

### Step 15: Failure drills and runbooks (9.10, 9.11)
Run every drill in staging and fix what fails. Every runbook exists, and every alert links to one.

**Acceptance:** all drill pass criteria are met and recorded in `docs/drills/results/<date>.md`.

### Step 16: Teardown
`task destroy`:
1. Uninstall the models and routers.
2. Wait for NodeClaims to reach zero.
3. Delete the NodePools and EC2NodeClass.
4. Delete Stack B, then Stack A.

It asks for confirmation unless `--yes` is passed.

---

## 7. The model-server chart (`charts/model-server`)

### 7.1 Catalog contract
One file per deployment in `catalog/`, validated by `catalog/schema.json` in CI. The chart renders each entry directly, or a script converts it into Helm values.

```yaml
name: qwen35-4b                  # served model name, and pod label model=<name>
version: "2026-12-19.1"          # immutable release id (9.4)
owner: ml-platform
licence: apache-2.0              # must be in catalog/licences.yaml (verify per model)
provenance: {source: "Qwen/Qwen3.5-4B", retrieved: "YYYY-MM-DD", approvedBy: "<name or ticket>"}
image: <registry>/vllm/vllm-openai:<pinned>   # digest in prod
gpuClass: 1x                     # selects gpu-1x-base first, then gpu-1x-burst
gpus: 1                          # = tensor-parallel size
resources: {cpu: "6", memory: 24Gi, memoryLimit: 28Gi}
weights:
  format: targz                  # targz | s3prefix
  uri: s3://<bucket>/<prefix>/Qwen3.5-4B.tar.gz
  sha256: "<64 hex chars>"       # verified before extraction (9.4)
tokenizerUri: s3://<bucket>/<prefix>/tokenizers/qwen35-4b/   # filled by Step 8 helper
vllm:
  maxModelLen: 32768
  gpuMemoryUtilization: 0.90
  extraArgs: [--reasoning-parser, qwen3, --enable-auto-tool-choice, --tool-call-parser, qwen3_coder]
shmSize: 2Gi
autoscaling: {maxReplicas: 4, queuePerPod: 10, kvCacheUsage: 0.80, ttftP95Seconds: 2.0}   # minReplicas comes from environments/<env>/
limits: {maxOutputTokens: 4096, maxNumSeqs: 64, shedQueuePerReplica: 32}   # maxNumSeqs is set from benchmark goodput (9.6)
slo: {ttftSeconds: 1.0, ttftObjective: 99.0, availabilityObjective: 99.5}
```

### 7.2 Weight loading
**Default `targz`.** An init container reuses the **same vLLM image** (already on the node, so no extra pull) and runs `fetch_model.py`, mounted from a ConfigMap. The script must:
1. Download the object with boto3 `download_file` (multipart and parallel) to an `emptyDir` at `/models/_archive`. Credentials come from workload identity.
2. Detect the compression from magic bytes (gzip, zstd or none), not from the file extension.
3. Extract safely: `tarfile` with `filter="data"`, which blocks path traversal and links that point outside the target.
4. **Verify the SHA-256** against `weights.sha256` before extracting, and fail on a mismatch (9.4). Then find the directory that contains `config.json`, move it to `/models/model`, delete the archive, and write a `.ready` marker.
5. Log the bytes and seconds for each phase as JSON.

**Verify:** that `boto3` is importable in the vLLM image. If not, build a small fetcher image from the approved Python base image with boto3 and the corporate CA.

**Optional `s3prefix`:** no init container. `vllm serve s3://bucket/prefix --load-format runai_streamer`. Verify that the streamer is present in the image, and that it works through the S3 VPC endpoint and any required proxy.

### 7.3 Pod spec
- `command: ["vllm","serve"]` (verify the image entrypoint).
- Arguments:
  - `/models/model --served-model-name <name> --host 0.0.0.0 --port 8000`
  - `--tensor-parallel-size <gpus> --max-model-len ... --gpu-memory-utilization ... --enable-prefix-caching`
  - then the extra args
  - for `gpus > 1`, also `--mm-encoder-tp-mode data` (verify the flag exists)
- `nvidia.com/gpu: <gpus>` in both requests and limits. CPU and memory from the catalog.
- `/dev/shm`: an `emptyDir` with `medium: Memory`. 2Gi for TP=1, 16Gi for TP=4.
- Probes, all on `/health`:
  - `startupProbe`: every 10s, up to 90 failures (15 minutes)
  - `readinessProbe`: every 5s
  - `livenessProbe`: every 15s, up to 4 failures
- `preStop: sleep 15` and `terminationGracePeriodSeconds: 120`, so the router stops picking the pod before it shuts down.
- `nodeSelector: {gpu-class: <class>}`, a toleration for the GPU taint, and `serviceAccountName: model-reader`.
- `topologySpreadConstraints` across zones and hosts (9.3). Update strategy `maxSurge: 1, maxUnavailable: 0`.
- `--max-num-seqs` from the catalog. Prompt and request logging off; core dumps off (9.5). OpenTelemetry tracing endpoint from the environment overlay (9.8).
- Security context: RuntimeDefault seccomp, no privilege escalation. If policy requires non-root or a read-only root filesystem, test whether vLLM works with writable `emptyDir` mounts for its cache directories (`HOME`, `XDG_CACHE_HOME`, `VLLM_CACHE_ROOT`, the Triton cache). If it can't comply, request a scoped exception (escalate).
- Templates: Deployment, Service (port 8000), PodMonitor (`/metrics` every 15s, `podTargetLabels: [model]`), PodDisruptionBudget (`minAvailable: 1` when `minReplicas >= 2`, otherwise `maxUnavailable: 1`), NetworkPolicy (9.7), ScaledObject, and the ConfigMap holding the fetch script.

### 7.4 Autoscaling (KEDA ScaledObject)
- `minReplicaCount` from `environments/<env>/` (prod 2, dev 1; staging per 9.2). Never 0: the router always needs a ready pod. Do not use Kubernetes 1.37's native HPA scale-to-zero.
- `pollingInterval: 15`.
- HPA behaviour:
  - scale-up: 0s stabilisation, at most 2 pods per 60s
  - scale-down: 600s stabilisation, at most 1 pod per 300s

Triggers. Every query filters on `namespace="inference", model_name="<name>"`. **Verify each metric name against a live `/metrics` response first.**

| Trigger | Query | Type | Threshold |
|---|---|---|---|
| Queue | `sum(vllm:num_requests_waiting{...}) or vector(0)` | AverageValue | `queuePerPod`, activation `1` |
| KV saturation | `avg(vllm:kv_cache_usage_perc{...}) or vector(0)` | Value | `kvCacheUsage` |
| TTFT guardrail | `(histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{...}[2m]))) > 0) or vector(0)` | Value | `ttftP95Seconds` |

### 7.5 Initial catalog entries
| Entry | GPU class | GPUs | CPU / memory | Min replicas (dev / staging / prod) | Max replicas (prod) | shm |
|---|---|---|---|---|---|---|
| `qwen35-0p8b` (bring-up, dev only) | 1x | 1 | 4 / 16Gi | 1 / none / none | 1 | 2Gi |
| `qwen35-4b` | 1x | 1 | 6 / 24Gi | 1 / 2 / 2 | 6 | 2Gi |
| `qwen35-27b` | 4x | 4 | 40 / 150Gi (limit 170Gi) | 1 / 1 (2 for releases and drills) / 2 | 4 | 16Gi |

All use `maxModelLen 32768` and `gpuMemoryUtilization 0.90`.

---

## 8. Router (llm-d Router, standalone)
- **Chart:** `llm-d-router-standalone` (upstream OCI `ghcr.io/llm-d/charts`, version `v1.0.0`; mirror it if needed). Install one release per model.
- **Values.** Verify every key with `helm show values`. The expected ones:
  - `router.modelServers.matchLabels.model=<name>`
  - `router.modelServers.targetPorts=[{number: 8000}]`
  - `router.inferencePool.failureMode: FailOpen`
  - `router.proxy.proxyType: envoy`, `router.proxy.mode: sidecar`
  - resources reduced to EPP 500m/1Gi and proxy 500m/512Mi, with a comment explaining why
- **EPP plugin config:** set `router.epp.pluginsConfigFile: kv-aware.yaml` and pass the content below through `router.epp.pluginsCustomConfig`.

```yaml
apiVersion: inference.networking.x-k8s.io/v1alpha1   # verify the apiVersion and kind against the chart's bundled config
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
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

If these plugin names or this API don't match the pinned version, start from the chart's bundled default config and keep the **behaviour**: prefix affinity, KV utilisation and queue depth, weighted roughly 3:2:2.

**Endpoint:** service `router-<model>-epp`, Envoy listener port 8081 (verify both with `kubectl get svc`). Write the real values into the README and `docs/gateway-contract.md`.

**Production settings:**
- 2 Envoy replicas spread across zones; EPP HA as in 9.3.
- Envoy listener TLS with client-certificate validation against the gateway's identity (9.7). If the standalone chart can't configure listener TLS (verify), put the TLS listener in a small Envoy front container managed by this repo, or use the existing-Gateway alternative from 2.2 (ADR).
- Access logs with no bodies (9.5); tracing on (9.8).

---

## 9. Production readiness requirements

These are requirements, not suggestions. Each subsection ends with checks that a build step (section 6) or the definition of done (section 19) refers to.

### 9.1 Front door: the company Envoy AI gateway
The company's existing **Envoy AI gateway** is the **only** entry point for every consumer. The routers in this repo are its upstreams and are never exposed directly.

**What the gateway owns (this repo doesn't build these):**
- authentication (OIDC/JWT or mTLS) and authorisation per tenant
- tenant quotas and rate limits (tokens and requests per minute)
- guardrails and PII redaction and rehydration
- usage metering and chargeback
- model aliasing and weighted traffic splits between model versions

**What this repo owns (the upstream contract):**

| Contract item | Requirement |
|---|---|
| Endpoint per model | `https://router-<model>.<ns>.<cluster-domain>:<port>` in-cluster; or a private load balancer plus an endpoint service if the gateway runs in another VPC or account (decided in Phase 0, 3.6) |
| Transport | mTLS between gateway and router (9.7). The router accepts only the gateway's client certificate identity. |
| Headers the router must receive and preserve | `x-request-id`, `traceparent`/`tracestate`, `x-tenant-id`, `x-tenant-tier` (`critical` or `sheddable`). Never log their values beyond ids. |
| API | OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, with streaming. The contract tests (10.1) define the supported fields. |
| Limits enforced at the gateway, from `catalog/` | `max_input_tokens` = `maxModelLen - max_output_tokens`; `max_output_tokens` per model; request body size; TTFT timeout (default 30 s); total timeout (default 300 s); no retries on non-idempotent streams once tokens have started |
| Error semantics | 429 with `Retry-After` for quota (gateway); 503 with `Retry-After` when the model is saturated (9.6); 504 on timeout; OpenAI-style error bodies |
| Health | `/v1/models` through the router is the gateway's health check, with outlier ejection on 5xx |

**Deliverables:**
- **`docs/gateway-contract.md`:** the table above with real values per environment.
- **`gateway/` folder:** the route, cluster and limit configuration **as the gateway expects it** (its format, discovered in Phase 0), submitted to the gateway team's repository as a **merge request**. Changing another team's repository is an escalation (2.3): prepare the change and hand it over.

**Checks:**
- Contract and smoke tests pass **through the gateway** in staging.
- A request sent directly to the router from any other pod is refused.

### 9.2 Environments, accounts and GitOps

| Environment | Account | Purpose | Model replicas (min) | Change gate |
|---|---|---|---|---|
| dev | dev account | Integration, fast iteration | 1 per model | Auto-sync on merge to `main` |
| staging | staging account | Prod-shaped; release testing and failure drills | `qwen35-4b`: 2; `qwen35-27b`: 1, raised to 2 by the release pipeline for rollout tests and drills, then lowered | Auto-promote after dev smoke and contract pass |
| prod | prod account | Live | 2 per model, across at least 2 AZs | Manual approval in a GitLab protected environment |

- **One region, one cluster per account.** CloudFormation stacks are deployed **per account by GitLab pipelines**, each assuming an account-specific deploy role through GitLab OIDC (13.4). Argo CD can't manage CloudFormation.
- **Argo CD manages everything inside the clusters:** platform add-ons, CRDs, model releases, routers, probes, SLO rules and dashboards.
  - Default: **one Argo CD per cluster** (pull model, no cross-account cluster credentials), installed once by a bootstrap pipeline. If the company runs a central Argo CD with a sanctioned cluster registration process, use that instead (ADR).
- **One Git repository is the source of truth.** `environments/<env>/` holds per-environment overlays: replicas, limits, endpoints, alert routing and capacity reservations. Argo CD ApplicationSets generate one Application per component per environment.
- **Promotion moves a pinned Git revision from env to env.** Nobody edits a cluster by hand. Rollback is a revert merge request.
- **Drift:**
  - A scheduled pipeline runs CloudFormation drift detection on every stack daily and fails on drift.
  - Argo CD self-heal is on in dev and staging. In prod it is on for everything except model releases, whose replica counts KEDA manages: configure Argo CD to ignore `spec.replicas` on the scaled Deployments.

**Checks:**
- A merge request changing `versions.yaml` deploys to dev, then promotes to staging automatically after passing checks, then waits for approval before prod.
- A revert merge request restores the previous state everywhere it was promoted.

### 9.3 High availability (one region, multi-AZ)
- **System node group:** 3 nodes spread across at least 2 AZs (min 3, max 6). Karpenter, KEDA (operator and metrics server), Prometheus and Argo CD each run **2 replicas** with anti-affinity across zones where the chart supports it. Verify each chart's HA settings; record any component that can't run HA, and its recovery behaviour.
- **Model pods (prod, and staging when at 2):**
  - `minReplicas: 2`
  - `topologySpreadConstraints` on `topology.kubernetes.io/zone` (maxSkew 1, `whenUnsatisfiable: DoNotSchedule`) and on hostname
  - PDB `minAvailable: 1`
  - GPU instance types must be offered in at least 2 of the cluster's AZs (3.4). Otherwise escalate, because AZ resilience isn't possible.
- **Routers:**
  - 2 replicas per router, spread across zones, with a PDB of `minAvailable: 1`.
  - Verify whether the EPP supports multiple active replicas or leader election in the pinned version. Run 2 if it does. If it doesn't, run 1 with `FailOpen` and fast restart, and record that the router degrades to load-balancing (not an outage) while the EPP restarts.
- **Capacity split (base on reserved or on-demand, burst on Spot).** Use two weighted NodePools per GPU class:
  - `gpu-1x-base` and `gpu-4x-base`: `capacity-type In [reserved, on-demand]`, **weight 100**, `limits` sized to the prod baseline (2 replicas' worth of GPUs).
  - `gpu-1x-burst` and `gpu-4x-burst`: `capacity-type In [spot, on-demand]`, **weight 10**, with the remaining limits.
  - Karpenter fills the higher-weight pool first, so the baseline replicas never sit on Spot.
  - In prod, use **On-Demand Capacity Reservations** for the base pools through `capacityReservationSelectorTerms` on the EC2NodeClass. Verify support in the pinned Karpenter version. If it isn't supported, or there are no reservations, use on-demand (ADR).
- **Spot interruption:** Karpenter's interruption queue cordons and drains nodes on the 2-minute notice. The model pod's `preStop` plus a 120 s grace period lets in-flight streams finish or fail cleanly. The gateway retries **only requests that haven't streamed any tokens**.

**Checks (in staging; see 9.10):**
- Losing one AZ's model pods keeps the service available, with SLO impact recorded.
- Draining any single node causes no 5xx beyond in-flight requests.

### 9.4 Model versions, integrity, licence and rollout
- **Catalog entries are immutable releases.** Add `version`, `weights.sha256`, `licence`, `provenance` (source, retrieval date, approver) and `engineImage` (by digest). Any change to weights, engine image or engine args means a **new version**.
- **Integrity:** the init container verifies the archive's SHA-256 before extracting it, and fails the pod on a mismatch. Use S3 additional checksums (`ChecksumMode=ENABLED`) if the objects were uploaded with SHA-256 checksums (verify); otherwise hash the downloaded file. A CI job checks that every catalog entry's `sha256` matches the object, using a HEAD request when an S3 checksum exists, or a one-off hashing Job when it doesn't.
- **Licence gate:** CI fails if `licence` isn't on the allow-list in `catalog/licences.yaml`. Fill that list from the company's approved licences (Phase 0). Verify each Qwen3.5 model's licence on its model card or its LICENSE file inside the archive.
- **Rollout strategies:**
  - **Engine or args change, same weights:** a rolling update with `maxSurge: 1`, `maxUnavailable: 0`. Karpenter supplies the surge GPU node.
  - **New weights version:** a **versioned side-by-side Deployment** (`<model>-<version>`), registered under the same InferencePool label. The gateway's weighted split moves traffic 5% → 25% → 50% → 100%, with an automatic halt if the canary's SLIs (availability, TTFT, correctness probe) breach their thresholds over 30 minutes. If the gateway can't split by weight, shift by replica ratio instead (ADR). Remove the old version only after 24 hours at 100%.
- **Quality gate:** before any new model or engine version is promoted to prod, run the evaluation suite (the evaluation gate in 10.1) in staging and compare it with the current prod version. Thresholds live in `tests/golden/thresholds.yaml`.

**Checks:**
- A corrupted archive fails the pod with a clear log line.
- A canary that breaches its thresholds halts automatically, and rollback is one merge request.

### 9.5 Prompt and output data handling: never store content
**Rule:** prompt text, images and model output must **never** be written to any log, trace, metric label, event, crash dump, disk cache or benchmark result in any environment. Only metadata is allowed: request and trace ids, tenant id, model and version, token counts, latencies, status codes and finish reasons.

**Implementation requirements:**
- **vLLM:** request logging that prints prompts must be off. Verify the flag for the pinned version (newer versions disable request logging by default and use an opt-in flag). Check that the log level can't include prompt dumps at INFO or WARNING. Disable core dumps in the container (`ulimit -c 0`), or make sure they aren't collected.
- **Router and Envoy:** the access log format includes no bodies and no free-text headers; never enable body logging or tapping.
- **Tracing:** vLLM and Envoy spans may carry GenAI attributes. The OpenTelemetry Collector must run an attributes or transform processor that **deletes** every `gen_ai.prompt*`, `gen_ai.completion*`, `gen_ai.input.messages`, `gen_ai.output.messages` and any `*.content` attribute before export. Verify the attribute names the pinned versions emit.
- **KV cache:** in-memory prefix caching is allowed. **Persistent KV offload to disk or shared storage is not allowed** without a security review, because it stores content-derived data.
- **Tests and benchmarks** use synthetic or approved test data only.
- **Errors:** exceptions must not include request bodies. Check vLLM's error responses and logs for echoed input.

**Checks (automated, `tests/data_handling/`):** send requests containing a unique canary string through the full path in dev and staging. Then search logs (the company log platform API), traces (the tracing backend API) and Prometheus series for the canary. **Any hit fails the build.** Run it on every engine or chart change and weekly.

### 9.6 Load shedding and overload behaviour
- **Engine:** set `--max-num-seqs` per model from benchmark results, as the concurrency where goodput peaks, recorded in the catalog. Set `--max-model-len` per the catalog.
- **Router:** if the pinned llm-d router supports flow control, priority or criticality (verify; the Gateway API Inference Extension defines objectives and criticality), map `x-tenant-tier: sheddable` to low priority and enable queue limits. Otherwise the gateway does the shedding.
- **Gateway policy:** when a model is at `maxReplicas` and the waiting queue per replica exceeds `shedQueuePerReplica` (catalog), the gateway returns 503 with `Retry-After` to `sheddable` tenants first. Feed the signal to the gateway from Prometheus via the gateway team's existing mechanism (Phase 0); if none exists, escalate.
- **Clients:** the consumer guide (9.12) documents retries (exponential backoff with jitter, honouring `Retry-After`, no retry after tokens have streamed) and recommended `max_tokens`.

**Checks:** an overload test in staging (2× the measured capacity for 10 minutes) produces 503s only for `sheddable` traffic, while `critical` traffic stays within SLO.

### 9.7 Security hardening
- **Network:**
  - Enable NetworkPolicy enforcement (VPC CNI `enableNetworkPolicy`, configured on the add-on in CloudFormation; verify the key).
  - Default deny in `inference` and `monitoring`.
  - Allow: gateway (by namespace, pod labels or the load balancer's source ranges) to router; router to vLLM pods; Prometheus to metrics ports; DNS; egress to the S3, STS and EKS Auth VPC endpoints for the model reader.
- **Encryption in transit:**
  - **Gateway to router:** mTLS, using certificates from **cert-manager** with the company PKI issuer, or AWS Private CA via its issuer, whichever Phase 0 finds sanctioned.
  - **Router to vLLM:** plaintext inside the namespace under NetworkPolicy is the default. **If company policy requires encryption on every hop**, enable vLLM TLS (`--ssl-certfile`/`--ssl-keyfile`, verify) and Envoy upstream TLS (ADR).
- **Images:**
  - Approved base images only, scanned in the pipeline.
  - **SBOM generated for every built image** (required).
  - Signed with cosign, and verified at admission, if the company has a signing service (otherwise ADR).
  - Production values use digests only.
- **Nodes (Bottlerocket):**
  - IMDSv2 with hop limit 1.
  - No SSH; the admin container is disabled unless policy allows it; the control container gives SSM access.
  - The root filesystem is read-only and verified by Bottlerocket.
  - EBS encrypted with the company KMS key.
  - Nodes rotate through `expireAfter` and AMI pin bumps (Karpenter drift).
- **Pods:**
  - Pod Security Admission `restricted` everywhere except the DCGM exporter namespace (`privileged`, documented exception).
  - Model pods run non-root if vLLM allows it (7.3).
- **Secrets:** none in the repo or in plain Kubernetes Secrets created by hand. If any are needed (for example an internal registry pull secret), sync them from the company secret store with External Secrets or the Secrets Store CSI driver, whichever is sanctioned.
- **Patching cadence:** Renovate merge requests weekly; a monthly patch window applies AMI, engine and add-on patch releases through the normal promotion path. Critical CVEs follow the company's SLA.
- **Audit:** EKS control-plane audit logs on; CloudTrail is managed by the company.

**Checks:**
- `kubectl` from a non-allowed pod to a router or vLLM port times out.
- The image scan has no criticals above the policy threshold.
- An SBOM is attached to every image.

### 9.8 Logging and tracing
- **Logs:** JSON to stdout from everything we own, with fixed fields: `ts`, `level`, `service`, `model`, `version`, `request_id`, `trace_id`, `tenant_id`, `event`, `duration_ms`, `tokens_in`, `tokens_out`, `status`. They are shipped by the company's required log agent (Phase 0) with the company's retention policy. **No content** (9.5).
- **Traces:**
  - Propagate `traceparent` from the gateway through Envoy to vLLM.
  - Enable vLLM OpenTelemetry export (`--otlp-traces-endpoint`, verify the flag) to an **OpenTelemetry Collector**: the company's, or one deployed by this repo if none exists. The collector runs the content-scrubbing processor (9.5).
  - Sample 100% of errors and 5 to 10% of successes (configurable per environment).
- **Long-term metrics:** Prometheus keeps 7 days on encrypted gp3 PersistentVolumes (requires the `aws-ebs-csi-driver` add-on in Stack B) and **remote-writes** to the company's long-term store, or Amazon Managed Prometheus if none exists. KEDA keeps querying the in-cluster Prometheus.

**Checks:** one request can be followed by its trace id from gateway to vLLM in the tracing backend, and its log lines found by `request_id`.

### 9.9 Cost governance
- **Required tags** on every AWS resource and on Karpenter-launched instances (EC2NodeClass `tags`): `env`, `cost-center`, `owner`, `service=inference`, plus `model` on GPU nodes where the NodePool is per model class.
- **AWS Budgets per account,** with alerts at 50%, 80% and 100% of a monthly budget (amounts in `environments/<env>/budget.yaml`), created by the account pipeline (CloudFormation `AWS::Budgets::Budget`).
- **Per-tenant chargeback** comes from the gateway's metering. This repo exports `usd_per_mtok` per model (12.1) so the gateway or finance can price tokens.
- **Dev and staging GPU hygiene:** a scheduled pipeline scales dev models to their minimum outside working hours (times in `environments/dev/schedule.yaml`) and reports any GPU node older than 12 hours in dev.

### 9.10 Failure drills (game days, staging, before first prod launch and quarterly)
Each drill has a scripted procedure in `docs/drills/` and pass criteria. Run it with AWS Fault Injection Service where allowed (Phase 0), otherwise manually.

| Drill | How | Pass criteria |
|---|---|---|
| Model pod killed | `kubectl delete pod` | No SLO breach; replacement Ready within the recorded cold-start time |
| GPU node drained | `kubectl drain` | Only in-flight requests affected; PDB respected |
| Spot interruption | FIS `aws:ec2:send-spot-instance-interruptions` on a burst node | Drain inside 2 min; base replicas unaffected |
| AZ impairment | FIS AZ scenario, or cordon and drain every node in one AZ | Service available from the other AZ(s); impact recorded |
| Prometheus down | Scale Prometheus to 0 for 15 min | Replicas hold steady (verify what KEDA and the HPA do when the scaler errors); alerts fire; recovery is clean |
| Router EPP down | Delete EPP pods | `FailOpen` keeps serving; alert fires |
| S3 throttling or unreachable | Block the S3 endpoint for the model reader via NetworkPolicy | New pods fail with a clear error; running pods unaffected |
| Capacity shortage | Set a base NodePool's limits to 0 | Burst pool takes over; Pending alert fires if both are exhausted |
| Bad model version | Deploy a canary with a deliberately failing probe | Automatic halt and rollback (9.4) |

### 9.11 Day-2 runbooks (in `docs/runbooks/`, linked from alerts)
Required runbooks:
- EKS minor upgrade (control plane, then add-ons, then Karpenter-managed nodes via drift; one minor version at a time)
- Bottlerocket version rotation (bump the pinned version; Karpenter drift replaces nodes)
- Karpenter upgrade
- vLLM upgrade
- Router upgrade
- Model version rollout and rollback
- Capacity shortage and quota increase
- GPU XID errors
- Spot storm
- AZ outage
- Prometheus outage
- Certificate expiry and rotation
- Cold-start regression
- Data-handling canary failure (treat it as a security incident)

Each runbook has five parts: **symptoms, dashboards to open, checks, actions, and escalation.**

### 9.12 Consumer documentation
`docs/consumers.md` covers:
- how to get access (via the gateway team)
- model names and versions
- limits (context, output tokens, rate limits)
- SLOs
- streaming and structured-output examples
- error codes and retry guidance (9.6)
- the deprecation policy: at least 30 days' notice before a model version is removed

### 9.13 Extension points (design for them, don't build them)
1. **More models:** add a catalog file. No chart changes.
2. **Faster cold starts:** convert the tar.gz archives to an untarred prefix and switch to `s3prefix` (ADR).
3. **FP8 4-GPU model** (Qwen3.5-35B-A3B-FP8) on g6 only: a new catalog entry, plus a `gpu-4x-g6` NodePool variant.
4. **Prefill/decode disaggregation:** only with RDMA, long prompts and enough GPUs. Not for g5/g6.
5. **Multi-region:** identical stacks per region behind a global router with sticky sessions. The KV cache stays in its region.
6. **LoRA:**
   - `--enable-lora --max-loras --max-cpu-loras --max-lora-rank` (set the rank to the largest real adapter rank)
   - runtime loading through the engine API
   - adapter-affinity routing

---

## 10. Testing

### 10.1 Layers
| Layer | What | Where |
|---|---|---|
| Unit | Pure functions: catalog validation, value rendering, benchmark command building, the fetch script's archive handling (with synthetic tarballs, including path-traversal attempts) | `tests/unit`, no network |
| Contract | OpenAI API behaviour that apps depend on: chat, streaming ends cleanly, `response_format` json_schema honoured, tool calls parse, error shapes, `max_tokens` respected | `tests/contract`, against any target URL |
| Smoke | Fast post-deploy checks (10.2); also scheduled every minute per cluster as a probe | `tests/smoke` |
| Golden | Fixed prompts per model with pass thresholds (exact-match or rubric), to catch quality regressions on engine or weight changes | `tests/golden` |
| E2E | Deploy the bring-up model into a disposable namespace, call it through the router, tear it down | `tests/e2e`, CI on demand or nightly |
| Through-gateway | The contract and smoke suites pointed at the gateway endpoint, with a test tenant | Staging on every promotion; prod probes |
| Data handling | The canary-string search across logs, traces and metrics (9.5) | Dev and staging on every engine or chart change; weekly |
| Evaluation gate | Fixed evaluation suites per model (the company's evaluation set if one exists, otherwise a pinned open benchmark subset runnable offline), compared with the current prod version | Staging, before any model or engine promotion (9.4) |
| Overload | 2× measured capacity for 10 minutes (9.6) | Staging, per release |
| Drills | Section 9.10 | Staging, before first launch and quarterly |

### 10.2 Smoke test (pytest)
Uses the `openai` SDK, or `httpx` if the SDK isn't available. The TTFT threshold is configurable.

```python
# tests/smoke/test_smoke.py : pytest tests/smoke -q
import json, os, time
from openai import OpenAI

client = OpenAI(base_url=f"{os.environ['TARGET']}/v1", api_key=os.environ.get("API_KEY", "none"), timeout=60)
MODEL = os.environ["MODEL"]
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def test_stream_first_token_fast_and_finishes() -> None:
    start, first, text = time.perf_counter(), None, ""
    stream = client.chat.completions.create(
        model=MODEL, stream=True, max_tokens=64, extra_body=NO_THINK,
        messages=[{"role": "user", "content": "Name three rivers in Europe."}],
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            first = first or time.perf_counter()
            text += delta
    assert first is not None, "no token arrived"
    assert first - start < float(os.environ.get("TTFT_MAX_S", "2")), "TTFT too slow"
    assert text.strip(), "empty answer (reasoning consumed the budget?)"


def test_response_format_is_honoured() -> None:
    schema = {"type": "object", "required": ["city", "country"],
              "properties": {"city": {"type": "string"}, "country": {"type": "string"}}}
    r = client.chat.completions.create(
        model=MODEL, max_tokens=128, extra_body=NO_THINK,
        messages=[{"role": "user", "content": "Give the city and country for Paris as JSON."}],
        response_format={"type": "json_schema", "json_schema": {"name": "place", "strict": True, "schema": schema}},
    )
    obj = json.loads(r.choices[0].message.content or "")
    assert obj["city"] and obj["country"]
```

Also add an image request (a small PNG as a base64 data URL) and a tool-call request.

**Probe mode:** a CronJob runs the smoke suite every minute and pushes `probe_success{model,check}` and `probe_ttft_seconds{model}` to Prometheus. Use the Pushgateway if available. Otherwise expose them from a tiny long-running probe Deployment that Prometheus scrapes. Choose and record which.

---

## 11. Benchmark (`bench/`)

### 11.1 Runner
A Python package `infer-bench` (built with uv, typed):
- `config.py`: dataclasses `Target`, `Scenario`, `Slo`, loaded from `scenarios.yaml` and validated.
- `build.py`: a pure function `build_command(target, scenario, mode, results_dir) -> list[str]`. This is the unit-test surface.
- CLI subcommands:
  - `plan`: print the commands (dry run)
  - `run`: run them sequentially and write results under `results/<target>/<scenario>/`
  - `summary`: print each scenario's CSV rows side by side, without assuming column names
- Upload results to `s3://<bucket>/<BenchResultsPrefix>/<timestamp>/` using the bench role.
- `regress`: compare against the committed baseline and fail if goodput or p95 TTFT degrades beyond the thresholds in `bench/thresholds.yaml`.

### 11.2 GuideLLM syntax (0.8.x; the CLI changed in 0.7, so verify with `guidellm run --help`)
- `--backend '{"kind":"openai_http","target":URL,"model":NAME,"request_format":"/v1/chat/completions","extras":{"body":{...}}}'`
- `--profile` is **required** in 0.8, with no default:
  - mode `sweep`: `kind=sweep` with `--constraint kind=max_duration,seconds=45`
  - mode `goodput`: `kind=goodput,target_attainment=0.95` with SLO metrics
- `--data` is synthetic (`kind=synthetic_text,prompt_tokens=...,output_tokens=...`) or a dataset.
- `--output` once per format (json, csv, html).
- **Tokenizer:**
  - If the Hugging Face hub is reachable: `{"kind":"huggingface_auto","model":"Qwen/Qwen3.5-4B"}`.
  - **If it is blocked** (likely): run a one-off helper Job that extracts only the tokenizer files (`tokenizer*`, `*.json` configs) from the tarball and uploads them to `tokenizerUri`. GuideLLM then points at the local directory.

**Fallback tool:** `vllm bench serve` (in the vLLM image). Map the same scenarios onto its dataset and length flags, and record the mapping.

### 11.3 Scenario catalog
| Scenario | Data | Extras | SLO (goodput mode) |
|---|---|---|---|
| `qa` | prompt 512 ±128, output 256 ±64 | thinking off | TTFT 500 ms, TPOT 60 ms |
| `coding` | prompt 1500 ±300, output 800 ±200 | thinking off, temperature 0.2 | TTFT 1000 ms, TPOT 60 ms |
| `reasoning` | prompt 256, output 4096 | thinking on | TPOT 60 ms, e2e 300 s |
| `structured` | prompt 400, output 300 | `response_format` json_schema, `ignore_eos: false`, thinking off | TTFT 800 ms, e2e 30 s |
| `long_context` | prompt 24000, output 256 | thinking off | TTFT 8000 ms, TPOT 80 ms |
| `images` | image + question dataset | thinking off, max_tokens 128 | TTFT 1500 ms, TPOT 60 ms |
| `shared_prefix` | prompt 256, output 128, prefix 2048 tokens × 8 prefixes | thinking off | TTFT 300 ms, TPOT 60 ms |

**Image data:** use an internal copy of a public visual-question dataset if one exists. Otherwise generate synthetic images (charts and shapes with known answers) with a small script in `bench/data/` and commit the generator, not the images.

**Run location:** a Kubernetes Job on the system nodes (`backoffLimit: 0`). Its image is built from the approved base image with GuideLLM installed and the corporate CA trusted.

### 11.4 Benchmark hygiene (the checks that stop results lying)
- **Use an open-loop or arrival-rate load**, not only fixed concurrency; closed loops hide queueing.
- **Include a warm-up period** and exclude it from the results.
- **Use realistic length distributions.** Identical prompts inflate prefix-cache hits; that is intended only in `shared_prefix`.
- **Run inside the same region and VPC** as the cluster.
- **Record exact versions** (engine, model, chart, driver) with every result.
- **Fail the run if the load generator saturates:** check its CPU and the tool's own dropped-request or rate-attainment metrics.

---

## 12. Observability

### 12.1 Signals
| Layer | Signals |
|---|---|
| Engine | `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, TTFT histogram, inter-token or time-per-output-token histogram, e2e latency histogram, prompt and generation token counters, preemptions, prefix-cache hits and queries. **Verify every name on the live `/metrics`; names have changed between vLLM versions.** |
| GPU (DCGM) | `DCGM_FI_PROF_DRAM_ACTIVE` (the decode bottleneck), `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` (the prefill bottleneck), `DCGM_FI_PROF_SM_ACTIVE`, power against its limit, SM clocks and throttle reasons, framebuffer used/free, XID errors, PCIe TX/RX bytes. **Do not use `DCGM_FI_DEV_GPU_UTIL` as a saturation signal**; it reports kernel residency, not real usage. |
| Router | Picks per endpoint, picker latency, failures and fail-open events (verify the EPP's metric names). |
| Control loops | Pods Pending over N minutes; KEDA scaler errors; HPA at max replicas; NodeClaims not ready; init-container duration; Karpenter controller metrics. |
| Probes | `probe_success`, `probe_ttft_seconds` per model. |
| Cost | A gauge `inference_pod_usd_per_hour` per pod (GPUs × hourly price from config), and the recording rule `usd_per_mtok = (sum usd_per_hour / 3600) / (generation tokens per second / 1e6)`. |

### 12.2 Saturation bands (for dashboards and alerts)
| Signal | Healthy | Scale out | Saturated |
|---|---|---|---|
| KV-cache usage | < 70% | 70 to 90% | > 90% with preemptions |
| Waiting requests per replica | about 0 | rising | growing without bound |
| Preemptions | 0 | occasional | steady |
| DRAM active (decode pods) | interpret together with the queue: high DRAM plus a low queue is healthy and efficient; high DRAM plus a growing queue means add replicas | | |
| Power at limit or clocks throttled | rare | | sustained (check cooling and instance health) |

### 12.3 SLIs and SLOs (as code)
SLIs are **good events / valid events**, per model (and later per region and tenant tier):

| SLI | Good event | First version measured at |
|---|---|---|
| Availability | Non-5xx, non-timeout response (exclude 4xx and quota 429) | Router or Envoy metrics (verify what the router exposes); fall back to probe success |
| TTFT | Streaming request with TTFT ≤ the catalog's `slo.ttftSeconds` (must be an existing histogram bucket edge, such as 1.0) | vLLM histogram |
| Streaming speed | Request with time per output token ≤ 60 ms | vLLM histogram |
| Correctness | Structured-output probe validates | Probe |

Write SLOs with **Sloth** (`slo/*.yaml`, generated rules committed under `slo/generated/` by CI):

```yaml
version: "prometheus/v1"
service: "inference"
labels: { owner: "ml-platform", model: "qwen35-4b" }
slos:
  - name: "ttft-under-1s"
    objective: 99.0
    sli:
      events:
        error_query: >
          sum(rate(vllm:time_to_first_token_seconds_count{model_name="qwen35-4b"}[{{.window}}]))
          - sum(rate(vllm:time_to_first_token_seconds_bucket{model_name="qwen35-4b",le="1.0"}[{{.window}}]))
        total_query: sum(rate(vllm:time_to_first_token_seconds_count{model_name="qwen35-4b"}[{{.window}}]))
    alerting:
      name: TTFTBudgetBurn
      page_alert:   { labels: { severity: page } }
      ticket_alert: { labels: { severity: ticket } }
```

**Generate SLO files from the catalog**, so a new model gets SLOs automatically. If Sloth is unavailable, hand-write equivalent multi-window, multi-burn-rate rules: short windows of 5m and 1h, long windows of 6h and 3d, against a 28-day budget.

### 12.4 Alerts
- **Page:** SLO fast burn; all replicas of a model down; probe failing for 5 minutes; Prometheus or Alertmanager down (dead-man's-switch alert).
- **Ticket:** SLO slow burn; Pending GPU pods over 15 minutes; HPA at max for 30 minutes; KEDA scaler errors; XID errors; preemptions sustained over 10 minutes; init container slower than 2× its baseline.
- **Absence:** an `absent()` or `up == 0` alert for every scrape target (vLLM, router, DCGM, KEDA, Karpenter), so a silent component is noticed.
- **Every alert has a `runbook_url`** annotation pointing at `docs/runbooks/<alert>.md`.

### 12.5 Dashboards (as code in `dashboards/`)
- **L0, "Is it working?":** one page per environment. Per model:
  - SLO status and remaining error budget
  - probe status
  - requests per second and tokens per second
  - p95 TTFT and TPOT
  - cost per million tokens
- **L1, components:** one row per component (router, engine, KEDA/HPA, Karpenter, GPUs). Each row has the same panels: rate, errors, latency, saturation.
- **L2, deep dive:** per pod and per GPU. Engine internals (queue, running requests, KV usage, preemptions, prefix hit rate); DCGM profiling panels; init-container timings.

Generate the dashboards from code: Grafana Foundation SDK (Python) if available, otherwise Jsonnet/grafonnet, otherwise committed JSON with a validation test. Provision them into whatever system Phase 0 found. Nobody edits dashboards in the UI.

---

## 13. Repository, tooling and CI

### 13.1 Layout
```
inference-platform/
├── README.md                  # quick start, task order, how to call, how to bench, teardown
├── Taskfile.yml               # or Makefile (2.2); CI calls these targets
├── versions.yaml              # every pin and its resolved source (public URL or mirror path, digest)
├── mirror-lock.yaml           # written by the mirror task
├── catalog/                   # schema.json + one file per model deployment
├── infra/cfn/                 # cluster.yaml, vendor/karpenter-<v>.yaml (+ checksum)
├── platform/                  # values and manifests for karpenter, nodeclass/pools (+ Bottlerocket TOML),
│   └── crds/                  #   dcgm, prometheus, keda; vendored InferencePool CRDs
├── charts/model-server/       # the one model chart (with values.schema.json)
├── router/                    # shared llm-d router values + EPP config
├── src/platform_tools/        # Python: render catalog, mirror, fetch_model, cost gauge, probe pusher
├── tests/{unit,contract,smoke,golden,e2e}/
├── bench/                     # infer-bench package, scenarios.yaml, thresholds.yaml, baseline/, Dockerfile, job.yaml
├── slo/                       # Sloth specs (generated from catalog) + generated/
├── alerts/                    # absence, control-loop, hardware alerts
├── dashboards/                # L0, L1, L2 as code
├── docs/ENVIRONMENT.md        # Phase 0 findings
├── docs/adr/                  # decision records
├── docs/runbooks/             # one per alert
├── environments/{dev,staging,prod}/  # overlays: replicas, capacity, limits, endpoints, budgets, schedules
├── argocd/                    # ApplicationSets and projects
├── gateway/                   # gateway route/limit config in the gateway team's format (submitted to them)
├── docs/gateway-contract.md   # the upstream contract (9.1)
├── docs/consumers.md          # consumer guide (9.12)
├── docs/drills/               # drill procedures and results (9.10)
├── tests/data_handling/       # content canary tests (9.5)
├── .gitlab-ci.yml             # thin pipeline that calls the task runner
├── .gitlab/CODEOWNERS         # catalog, infra, slo, environments/prod owners
├── renovate.json              # or the company's dependency-update tool
└── .pre-commit-config.yaml
```

### 13.2 Task targets (same names whether you use Taskfile or Make)
`setup`, `check` (all linters), `test` (unit and contract), `mirror`, `infra-deploy`, `platform-deploy`, `models-deploy`, `router-deploy`, `smoke`, `bench`, `bench-regress`, `slo-generate`, `dashboards-build`, `destroy`. Each target checks its required environment variables and prints what it is about to change.

### 13.3 Tools, with fallbacks if unavailable
| Job | Default | If unavailable |
|---|---|---|
| Python environment | `uv` (`pyproject.toml` + `uv.lock`) | `pip` + `pip-tools` with a lock file |
| Lint and format | `ruff` | `flake8` + `black` |
| Types | `mypy --strict` | `pyright` |
| Tests | `pytest` (+ `hypothesis` for the archive and catalog fuzzing) | none (required) |
| Git hooks | `pre-commit` | CI-only checks |
| Shell, YAML | `shellcheck`, `shfmt`, `yamllint` | CI-only |
| CloudFormation | `cfn-lint`, `cfn-guard` | `cfn-lint` only |
| Helm and Kubernetes | `helm lint`, `kubeconform` (with CRD schemas), `ct` | `helm template` + `kubectl --dry-run=server` against a dev cluster |
| Policy tests | Kyverno CLI or Conftest, run against the company's real policies if accessible | Server-side dry-run in a dev namespace |
| Images | multi-stage Dockerfile on an approved base, `hadolint`, `trivy` or the company scanner, `syft` SBOM, `cosign` if signing is required | Company scanner only |
| Secrets scanning | GitLab Secret Detection, or `gitleaks` | Company scanner |
| Dependency updates | Renovate (GitLab platform) | GitLab Dependency Scanning plus a monthly `task versions-check` that lists newer patches |
| CI auth to AWS | GitLab OIDC (`id_tokens` with a per-account `aud`) assuming a per-account deploy role; no stored keys | A company-sanctioned runner instance role in each account |

---

### 13.4 GitLab CI/CD pipeline
Keep the logic in the task runner, and keep `.gitlab-ci.yml` thin.

**Stages:** `check`, `test`, `build`, `deploy-dev`, `verify-dev`, `deploy-staging`, `verify-staging`, `deploy-prod`, `verify-prod`.
- **`check`:** linters, schema validation (catalog, values), `cfn-lint`/`cfn-guard`, Helm render plus kubeconform, policy tests, licence gate, the company's mandated GitLab security templates.
- **`test`:** unit and contract tests (against a mock or the dev endpoint).
- **`build`:**
  - images with SBOM and scan
  - signing (9.7)
  - push to the sanctioned registry by digest
  - render and commit `slo/generated/` and dashboards
- **`deploy-<env>`:** CloudFormation changes (change set, then execute) using that account's OIDC role. In-cluster changes happen through Argo CD: the job updates the environment's pinned revision, or Argo CD tracks a branch per environment (pick one in an ADR). The job waits for Argo CD sync and health.
- **`verify-<env>`:**
  - smoke and contract tests through the gateway
  - the data-handling canary (dev and staging)
  - the evaluation gate and overload test (staging)
- **Prod:**
  - `deploy-prod` runs in a **protected environment** with required approvals
  - it runs only from protected branches or tags
  - `CODEOWNERS` approval is required for `environments/prod/`, `catalog/` and `infra/`
- **Scheduled pipelines:**
  - daily CloudFormation drift detection
  - weekly data-handling canary
  - nightly benchmark and regression in staging
  - the dev off-hours scale-down (9.9)
  - the weekly Renovate run
- **Runners:** deploy and verify jobs run on runners inside each account's VPC (private EKS endpoint), selected by tag.

## 14. Engineering standards
- **Python:** `src/` layout, full type hints, dataclasses or pydantic for configuration, small pure functions, the `logging` module with JSON output, no global state. Unit tests make no network calls.
- **Shell:** `set -euo pipefail`, `shellcheck`-clean, idempotent, `require_env` at the top. Prefer Python for anything with logic.
- **Kubernetes:** every resource carries labels `app.kubernetes.io/*`, `model` (if applicable), `owner` and the company's required labels. Requests and limits are set everywhere.
- **Everything reproducible from the repo plus `versions.yaml` plus `ENVIRONMENT.md`.**
- **README:** prerequisites, the task order, how to call each model, how autoscaling behaves (with measured timings), how to run the benchmark, cost notes (the g6.12xlarge is the main cost), and teardown.

---

## 15. Build-time verification checks and decided fallbacks
| Check | Fallback |
|---|---|
| The vLLM image's CUDA version runs on the node driver (`nvidia-smi` on the AMI) | Use the vLLM release's image variant built for a CUDA version the driver supports. Do not change the AMI without an ADR. |
| Qwen3.5-27B accepts TP=4 | Use Qwen3.5-35B-A3B-FP8 on g6.12xlarge only (remove g5 from `gpu-4x`) if that checkpoint is available. Otherwise TP=2 on a 4-GPU node with two pods per node, and an ADR. |
| `boto3` is in the vLLM image | Build the fetcher image (7.2). |
| The archive format matches its extension | Detect from magic bytes (7.2). |
| The router chart's keys and EPP config API match section 8 | Adapt to `helm show values` and the bundled config; keep the behaviour. |
| GPU nodes advertise `nvidia.com/gpu` with no device-plugin chart (Bottlerocket built-in) | Check the node is the NVIDIA variant and that the TOML didn't disable the plugin. Do not add the device-plugin chart unless the Bottlerocket docs for the pinned version say to (ADR). |
| The DCGM exporter runs on Bottlerocket NVIDIA nodes | Try the exporter with the NVIDIA runtime class, if one is defined. If it still can't run, record the gap, use engine metrics for saturation, and **escalate**, because GPU hardware visibility is required (12.1). |
| RAID0 instance-store policy works with Bottlerocket | Use a large `/dev/xvdb` data volume (2.2). |
| Karpenter merges our Bottlerocket TOML as expected | Inspect the effective settings with `apiclient` from the control container. Fix the conflicting keys. |
| DCGM profiling fields return values on A10G and L4 | Fall back to device-level fields, and note it on the dashboards. |
| Admission policy rejects the DCGM exporter (privileged) | Request a scoped exception (escalate); it needs host access. |
| A private-only cluster blocks CI | Run deploys from an in-VPC runner or through SSM, whichever the company sanctions. |
| Pod Identity add-on unavailable | IRSA (2.2). |
| GuideLLM unavailable | `vllm bench serve` (11.2). |
| Hugging Face blocked | Tokenizer files from the tarball (11.2); synthetic image data (11.3). |
| The gateway can't do weighted splits | Shift canary traffic by replica ratio inside one InferencePool (9.4, ADR). |
| The gateway can't use mTLS to upstreams | Envoy JWT validation at the router plus NetworkPolicy source restriction (ADR, security sign-off required: escalate). |
| No in-VPC GitLab runner | SSM-based deploy job or a company deployment service (escalate if neither exists). |
| Capacity reservations not supported or unavailable | Base pools use on-demand only (9.3). |
| EPP can't run multiple replicas | 1 replica with `FailOpen` (9.3). |
| vLLM can't run non-root | Documented PSA exception for the model namespace (escalate for sign-off). |
| The tracing backend can't strip attributes | Deploy our own collector with the scrubbing processor in front of it (9.5, 9.8). |

---

## 16. Templates

### 16.1 `docs/ENVIRONMENT.md`
```markdown
# Environment findings
Date: YYYY-MM-DD   Account: …   Region: …   Partition: …

| Area | Item | Command / evidence | Result | Conclusion |
|---|---|---|---|---|
| Identity | Can create IAM roles | aws iam simulate-principal-policy … | denied without boundary | use PermissionsBoundaryArn=… |
| Egress | ghcr.io from VPC | curl -sS -m 5 https://ghcr.io/v2/ | timeout | mirror via Artifactory …/ghcr-remote |
| … | | | | |

## Resolved artifact sources
| Artifact | Version | Source used | Digest / checksum |
|---|---|---|---|
```

### 16.2 `docs/adr/NNNN-title.md`
```markdown
# NNNN. <decision>
Date: YYYY-MM-DD   Status: accepted
## Context
<what the spec expected; what the environment showed; evidence>
## Options
1. … (pros, cons)
2. …
## Decision
<choice and why, using the rules in section 0.1 and 2.2>
## Consequences
<what changes, what to revisit, how to undo>
```

---

## 17. Pinned versions as of 19 Dec 2026 (verify per section 3.10)
| Component | Version | Notes |
|---|---|---|
| Kubernetes (EKS) | 1.37 | On EKS since Oct 2026; standard support to 1 Dec 2027 |
| Karpenter | 1.15.5 | The only line that supports Kubernetes 1.37 |
| Karpenter CloudFormation | same tag as the controller | Vendor it |
| vLLM image | `vllm/vllm-openai:v0.35.0` | Default build uses CUDA 13.2.1; check the driver |
| llm-d router standalone chart | v1.0.0 | Part of the llm-d 1.0 release |
| InferencePool CRDs (Gateway API Inference Extension) | v1.6.2 | Vendor them |
| KEDA | 2.21.2 | |
| Bottlerocket (NVIDIA variant for Kubernetes 1.37) | latest approved release at build time; pin it | Built-in device plugin; driver 595 expected |
| DCGM exporter | latest patch at build time | Verify profiling fields |
| kube-prometheus-stack | latest 91.x patch | |
| GuideLLM | 0.8.1 | `--profile` is required |
| Sloth | 0.16.0 | |
| Argo CD | latest supported minor at build time | Use the company's version if central |
| cert-manager | latest supported minor at build time | Skip it if the company provides an issuer integration |
| OpenTelemetry Collector (contrib, for the attributes/transform processors) | latest at build time | Only if no company collector |

## 18. References (read the current version; public links may be blocked internally)
- Karpenter compatibility: https://karpenter.sh/docs/upgrading/compatibility
- Karpenter getting started (CloudFormation, IAM): https://karpenter.sh/docs/getting-started/getting-started-with-karpenter/
- EKS Kubernetes versions: https://docs.aws.amazon.com/eks/latest/userguide/kubernetes-versions-standard.html
- EKS inference autoscaling with KEDA: https://docs.aws.amazon.com/eks/latest/userguide/ml-inference-autoscaling-hpa-keda.html
- EC2 accelerated instance specs: https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html
- vLLM releases and metrics: https://github.com/vllm-project/vllm/releases, https://docs.vllm.ai/en/latest/design/metrics/
- vLLM Qwen3.5 recipes: https://recipes.vllm.ai/Qwen/Qwen3.5-27B
- llm-d router: https://github.com/llm-d/llm-d-router ; EPP configuration: https://llm-d.ai/docs/architecture/core/router/epp/configuration
- Gateway API Inference Extension: https://github.com/kubernetes-sigs/gateway-api-inference-extension
- KEDA: https://keda.sh/
- Bottlerocket settings reference: https://bottlerocket.dev/en/os/latest/api/settings/ ; Karpenter Bottlerocket nodes: https://karpenter.sh/docs/concepts/nodeclasses/
- DCGM profiling metrics: https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html
- GuideLLM 0.8 docs: https://vllm-project.github.io/guidellm/0.8.0/
- Sloth: https://github.com/slok/sloth
- Argo CD ApplicationSets: https://argo-cd.readthedocs.io/en/stable/operator-manual/applicationset/
- GitLab OIDC to AWS: https://docs.gitlab.com/ci/cloud_services/aws/
- GitLab protected environments: https://docs.gitlab.com/ci/environments/protected_environments/
- Karpenter NodePool weights and capacity reservations: https://karpenter.sh/docs/concepts/nodepools/
- AWS Fault Injection Service: https://docs.aws.amazon.com/fis/latest/userguide/what-is.html

## 19. Definition of done
- [ ] Phase 0 complete; `ENVIRONMENT.md`, `versions.yaml` (with resolved sources) and ADRs committed.
- [ ] `task infra-deploy platform-deploy models-deploy router-deploy` works from a clean checkout in the target account.
- [ ] Both target models answer through their routers; the smoke and contract suites pass.
- [ ] Autoscaling shown end to end (pods and nodes, up and down), with timings in the README.
- [ ] Benchmark results for both models stored, with a committed regression baseline.
- [ ] SLOs, alerts (each with a runbook) and L0/L1/L2 dashboards live.
- [ ] GitLab CI runs every check on each merge request; dependency-update merge requests are configured.
- [ ] `task destroy` removes everything this project created (per environment; the prod destroy requires protected-environment approval).
- [ ] dev, staging and prod exist in separate accounts; promotion and rollback through GitLab and Argo CD shown (9.2).
- [ ] All traffic arrives through the company Envoy AI gateway over mTLS; direct access is refused (9.1, 9.7).
- [ ] Prod runs at least 2 replicas per model across at least 2 AZs on base capacity; HA checks pass (9.3).
- [ ] Model releases are versioned, checksum-verified and licence-gated; an automatic canary halt is shown (9.4).
- [ ] The data-handling canary finds no content anywhere (9.5).
- [ ] Overload sheds only `sheddable` traffic (9.6); the security checks pass (9.7); a trace can be followed from gateway to engine (9.8).
- [ ] Budgets and tags are in place (9.9); every drill passes (9.10); all runbooks and consumer docs exist (9.11, 9.12).
