# Inference platform build spec (for a coding agent)

**Version 7 · 20 December 2026 · supersedes v6**
**Audience:** an AI coding agent working in a corporate AWS environment, with a human operator (the platform team) available.
**Purpose in one line:** design and build our own model-agnostic, runtime-agnostic **inference boundary**: everything that happens to a request after the company gateway has authenticated it. Build it as a **proof of concept (PoC) in the dev account only**, then run a qualification programme. The programme shows which serving goals are reachable on g5/g6 and what staging and prod would need for critical-infrastructure serving.

**Reference designs, not dependencies.** AIBrix (vllm-project/aibrix) and Kthena (volcano-sh/kthena) show what a complete inference stack covers. This spec does not use either project, because neither is approved inside company infrastructure. It borrows four ideas from them and implements them with approved parts:
1. **Two decoupled planes.** A control plane that declares and reconciles what should run, and a data plane that serves requests. They meet only through Kubernetes objects and metrics.
2. **A small declarative platform API** (6): artifacts, profiles, deployments, routes, adapters, scaling policies and tenant policies.
3. **A request pipeline with named stages** (8): identity, tenant policy, content, sizing, route resolution, scheduling, forwarding and outcome, each with its failure behaviour.
4. **An explicit workload model** (7): an instance is a group of roles (one engine, prefill and decode, or a leader and workers), placed and recovered as a unit.

The PoC answers three questions:
1. **Reachability.** Which serving goals hold on g5/g6, for which model, runtime, hardware and serving-profile combinations, and at what load?
2. **Gap.** For each goal that doesn't hold: what limits it, by how much, and which change closes it?
3. **Production shape.** What staging and prod need to serve the qualified profiles as critical infrastructure.

The answers go into a **decision report** (20).

### What changed from v6
- **Boundary.** The company gateway only authenticates and forwards. Everything after that is inside the boundary and owned by this platform: tenant policy and rate limits, guardrails and PII redaction, sizing, lane and release choice, scheduling and outcome accounting (8).
- **Platform API.** v6 had catalog files. v7 defines nine resource kinds with schemas, status and two implementation modes: as custom resources with a small operator (Mode B), or as validated files rendered by Helm and Argo CD (Mode A). Phase 0 decides the mode (6.13).
- **Capabilities.** LoRA adapters (10), prefill/decode disaggregation and multi-node instances (11), KV cache tiers (12) and model sharing with sleep, wake and warmup (13) are now designed in full and qualified in the PoC.
- **Allowed components.** Only approved upstream parts are used: the llm-d router's endpoint picker (EPP) and the Gateway API Inference Extension CRDs, KEDA, Karpenter, the company's Envoy AI Gateway build (as the inference ingress), and the runtimes. Anything else needs approval first (2.4).

---

## 0. How to work with this document

The environment is **behind company infrastructure**. Public registries, GitHub, PyPI, Hugging Face, public Helm repositories, IAM role creation, default AMIs and outbound network access may not work. Some facts here will be wrong for this environment. Your job is to **discover, verify, decide and record**.

### 0.1 Precedence
When two instructions conflict, apply them in this order:
1. **Fixed requirements** (2.1). If one cannot be met, escalate (2.4). Never satisfy one by weakening another.
2. **Qualification targets** (2.2) define what is measured. Missing a target is a **result** recorded in the report, not a reason to change the design silently.
3. **Decision rules** in each section ("Decide by").
4. **Defaults.**

Every alternative in this document is labelled as one of:
- **Equivalent**: meets the same fixed requirements; choose by the decision rule.
- **Dev-only**: allowed in the dev sandbox namespace during bring-up (21, Step 3), or inside campaign windows where a section says so. Never part of a qualified design.
- **Requirement change**: needs written approval from the platform owner before use. Record it in an ADR.

### 0.2 Operating rules
1. **Discover before you build.** Complete Phase 0 (3) before writing infrastructure code. Record findings in `docs/ENVIRONMENT.md`.
2. **Verify, never assume.** Check every version, image, chart key, flag, metric name, plugin name and API field against the real artifact (`helm show values`, `--help`, `kubectl explain`, the CRD schema, a live `/metrics`, the EPP's bundled config). Names in this spec are expectations.
3. **Record decisions.** Each non-default choice gets an ADR in `docs/adr/` (template 23.2) with what was tried, the evidence, the options and the choice.
4. **Small, verifiable increments.** Finish each step's acceptance checks before the next. Commit per step.
5. **No secrets** in the repository, chat or logs. Use the company secret store and workload identity.
6. **Never weaken a security control** to make something work: no disabled TLS verification, no public endpoints, no privileged pods without a documented exception. Find the sanctioned path or escalate.
7. **Approved parts only** (F22). Use the components listed in 2.1 F22 and native features of tools already in the stack. Custom code is limited to the allow-list in 0.3.
8. **GPU time is planned.** GPU capacity runs only inside a scheduled qualification campaign (19.1) or an approved bring-up window. Outside these, model pools are parked at zero replicas (7.9).

### 0.3 Custom-code allow-list
- **Configuration:** CloudFormation templates, the model-server Helm chart and values, ingress configuration, Argo CD manifests, GitLab CI YAML, Taskfile targets, Prometheus rules, platform API schemas (JSON Schema and, in Mode B, CRD definitions).
- **The admission plugin** (8): one external processor attached to the inference ingress. It does what the ingress has no native feature for: request sizing and the renderer call, lane choice, field allow-listing, cache-salt injection, release assignment, adapter resolution and the outcome event. Typed Python, owned by the platform team, with an ADR per function (23.3).
- **The adapter-sync sidecar** (10.4): a small Python native sidecar in LoRA pools that fetches released adapters from the sealed store, verifies them against their signed manifest, and places them where the runtime's resolver looks. It never calls the generation API.
- **The platform operator, Mode B only** (6.13): one Python controller built on `kopf`, which reconciles the platform API and runs the dynamic loops that need a controller (sleep and wake, adapter placement, instance recovery, status). Nothing in Mode A depends on it.
- **pytest suites:** unit, admission-boundary, contract, conformance, identity, lifecycle, security, data-handling and feature tests.
- **One-line `jq` and `yq` checks** inside Taskfile targets.
- **`bench/prep/`:** one dataset-bucketing script, only if GuideLLM can't bucket by token length.
- **`bench/analyse/`:** one typed module that computes confidence bounds and joint attainment from allow-listed benchmark fields (19.4).

Anything else needs an ADR before it is written.

---

## 1. Scope

### 1.1 In scope (dev account only)
1. **Infrastructure:** private EKS cluster, Karpenter, Bottlerocket nodes and platform add-ons, by CloudFormation, Helm and Argo CD.
2. **The inference boundary:** the inference ingress with the admission plugin, the renderer, the llm-d EPPs, the engine pods and their sidecars, and the KV cache tiers (5).
3. **The platform API** and its reconciliation in the mode Phase 0 selects (6).
4. **Core serving:** two PoC models end to end on vLLM, a 1-GPU model and a 4-GPU tensor-parallel model, each with a `standard` and a `long` lane.
5. **Runtime conformance:** vLLM, SGLang and TensorRT-LLM on one shared text model from a second model family (19.3, E9).
6. **Capabilities:** LoRA adapters (10), prefill/decode disaggregation and multi-node instances (11), KV cache tiers (12), model sharing with sleep, wake and warmup (13).
7. **Release, canary, lifecycle, security and data-handling mechanics** (14 to 17).
8. **Observability:** SLIs, SLOs, alerts, dashboards and runbooks (18).
9. **The qualification programme** (19) and the decision report (20).

### 1.2 Out of scope
- Building staging and prod. The report specifies them.
- Authentication. The company gateway does it. The boundary verifies the gateway's identity and the identity it forwards (8.2).
- Live consumer traffic. Dev traffic is synthetic or approved test data (16).
- Multi-region serving, embeddings and rerankers, Files and Batch APIs, and any server-side conversation state (F25). The design must not block the first two (22.3).

### 1.3 Hardware facts
| Instance | GPUs | GPU memory (usable approx.) | vCPU | RAM | Network (up to) | Notes |
|---|---|---|---|---|---|---|
| g6.2xlarge | 1 × L4 | 22 GiB | 8 | 32 GiB | 10 Gbps | Smallest 1-GPU size allowed (xlarge has 16 GiB RAM) |
| g6.4xlarge | 1 × L4 | 22 GiB | 16 | 64 GiB | 25 Gbps | 1-GPU long lane, shared GPU pools, P/D for the small model |
| g6.12xlarge | 4 × L4 | 4 × 22 GiB | 48 | 192 GiB | 40 Gbps | 4-GPU class, PCIe only (no NVLink) |
| g5.2xlarge | 1 × A10G | 22 GiB | 8 | 32 GiB | 10 Gbps | Comparison only |
| g5.12xlarge | 4 × A10G | 4 × 22 GiB | 48 | 192 GiB | 40 Gbps | Comparison only |

- Datasheet peaks used for predictions (19.2) are for planning only. L4: about 121 TFLOPS dense BF16 and 300 GB/s memory bandwidth. Measured values replace them.
- **L4 supports FP8; A10G doesn't.** FP8 experiments run on g6 only.
- Tensor parallelism on g6.12xlarge crosses PCIe. Expect all-reduce cost on every layer.
- **No RDMA or EFA on g5/g6.** KV transfer between pods (11) and between nodes runs over TCP. Network figures are AWS "up to" values; Phase 0 measures real throughput (3.13).

### 1.4 Bottlerocket (the only node OS)
All nodes run Bottlerocket: the NVIDIA variant for GPU nodes (expected `aws-k8s-1.37-nvidia`, verify) and the standard variant for system nodes.
- NVIDIA drivers and the device plugin are built in. Do **not** install the device-plugin chart. Verify that nodes advertise `nvidia.com/gpu`. Record the driver version and match each runtime image's CUDA build to it. If the pinned image's CUDA needs a newer driver than the approved Bottlerocket release ships, use the runtime's CUDA 12.x build tag at the same version, or a Bottlerocket release with a compatible driver, and record it in an ADR.
- **GPU time-slicing** for shared GPU pools (13) is a device-plugin setting under `settings.kubelet-device-plugins.nvidia` (verify the key for the pinned version). It is set only on the `shared-l4` managed node group's launch template (7.5). Every other GPU node advertises whole GPUs. If the pinned Bottlerocket has no time-slicing setting, shared pools run as in 13.5.
- No shell or SSH. Node configuration is TOML user data (`settings.*`). Debugging uses the control container (SSM), and the admin container only if policy allows it.
- Two volumes: `/dev/xvda` (OS) and `/dev/xvdb` (images, kubelet, `emptyDir`). With instance-store RAID0 (7.5), `/dev/xvdb` is 200 GiB gp3 for images; without RAID0 it is 300 GiB, because the per-pod verified weight copy (13.4) also lands there. Record each runtime image's size in Phase 0 (3.9) and resize if the largest image plus 50 GiB (plus the largest release when there's no RAID0) doesn't fit.
- Corporate CA, proxy and registry mirrors are OS settings (`settings.pki.*`, `settings.network.https-proxy` and `no-proxy`, `settings.container-registry.mirrors`). `no-proxy` must include the Pod Identity agent address `169.254.170.23`, the cluster service CIDR, `.svc`, `.cluster.local` and the VPC endpoint DNS names.
- Kernel and kubelet tuning goes through `settings.kernel.*` and `settings.kubernetes.*`, never through privileged pods.

### 1.5 Models
**The platform is model-generic.** A model enters through a `ModelArtifact` (6.2) and is served through profiles. Nothing in shared code branches on a model family or runtime name (F23).

**PoC models.** Weights are in a company S3 bucket as `.tar.gz` archives of Qwen3.5 checkpoints (0.8B to 35B).

| Alias | Model | Precision | Weights (text decoder, from `config.json`) | Used for |
|---|---|---|---|---|
| `general-small` | Qwen3.5-4B | BF16 | about 7.8 GiB text plus the vision encoder (about 8.4 GiB total; the engine log is authoritative) | Core serving, both lanes; P/D, sharing and KV tiers on the small class |
| `general-large` | Qwen3.5-27B | BF16 | about 50.1 GiB text (12.5 GiB per rank at TP=4) plus a vision encoder of about 0.8 GiB, replicated per rank when the encoder runs data-parallel | Core serving, both lanes; P/D on the 4-GPU class |
| `general-moe` | Qwen3.5-35B-A3B | BF16 | about 67 GiB | Multi-node only: one instance across two g6.12xlarge (11.4) |
| `bringup` | Qwen3.5-0.8B | BF16 | under 2 GiB | Dev bring-up; model sharing tests (13) |
| `conformance` | Second model family, text-only, dense GQA, approved licence, LoRA-capable in all three runtimes | BF16 | must fit one L4 with at least 4 GiB of KV at 8,192 context after reserving 4 rank-16 adapter slots (P14) | Runtime conformance (E9) and LoRA (10) |

**Selecting the conformance model.** It must be from a different family than the PoC models (different chat template, tokenizer and attention type), listed as supported by all three pinned runtimes with LoRA, and approved for licence. Phase 0 (3.5) applies these in order to the candidates already in the company bucket, then to `mistralai/Mistral-7B-Instruct-v0.3` and `ibm-granite/granite-3.3-8b-instruct` imported through the sanctioned route. If none can be imported, escalate (2.4).

**LoRA test adapters.** At least three published adapters for the conformance model, each with an approved licence and pinned revision, imported and released like models (15.1). If fewer than three are approved, escalate (2.4).

**Rejected for the PoC** (don't change without an ADR):
- Qwen3.5-9B BF16 on one L4: about 19 GiB of weights leaves almost no KV.
- Qwen3.5-35B-A3B BF16 on one 4 × L4 node: about 67 GiB of weights against about 79 GiB budget at 0.90 utilisation is too tight. That is why it is the multi-node model.
- TP=2 with two 27B pods per 4-GPU node: two BF16 copies need about 100 GiB of weights on a node with about 88 GiB of GPU memory.

**Model architecture facts the PoC depends on** (from the public `config.json` files; re-check against the bucket's copies in Phase 0):

| | Qwen3.5-4B | Qwen3.5-27B |
|---|---|---|
| Layers (full attention / Gated DeltaNet) | 32 (8 / 24) | 64 (16 / 48) |
| Query heads / KV heads / head dim | 16 / 4 / 256 | 24 / 4 / 256 |
| Linear-attention value heads × key dim × value dim | 32 × 128 × 128 | 48 × 128 × 128 |
| Native context | 262,144 | 262,144 |
| MTP layers | 1 | 1 |
| Thinking | on by default | on by default |

### 1.6 Hardware portability
- Instance types appear only in `platform/nodepools/`. Workloads select abstract labels: `inference.platform/gpu-class` (`1x`, `4x`, later `8x`), `inference.platform/accelerator` (`l4`, `a10g`, later `h100`) and `inference.platform/gpu-sharing` (`whole` or `time-sliced`).
- EKS-only parts (`infra/cfn/`, Karpenter, Bottlerocket settings, ECR) are isolated. The platform API, chart, operator, ingress configuration, EPP, KEDA, SLO rules, dashboards, benchmark and tests run unchanged on any conformant Kubernetes with NVIDIA GPUs.
- Weights are read through the S3 API, so an S3-compatible store works later. The loader qualification (E10) records whether a custom endpoint works.

---

## 2. Requirements

### 2.1 Fixed requirements (must hold)
| # | Requirement |
|---|---|
| F1 | AWS, Amazon EKS, Kubernetes 1.37 (2.3 says what to do if it is unavailable). |
| F2 | CloudFormation is the only infrastructure-as-code for AWS resources. Kubernetes objects use Helm charts and plain manifests. |
| F3 | Self-managed Karpenter, 1.15.x line. |
| F4 | **Runtime-agnostic serving.** vLLM is the first runtime. SGLang and TensorRT-LLM are qualified through the runtime conformance suite (6.4, E9). A runtime serves an alias only for tuples it has qualified. Consumers see one OpenAI-compatible API. |
| F5 | **One platform API** (6) is the only way to declare what runs. Adding a model needs only API objects when existing runtime, hardware and serving profiles cover it. New runtimes, tasks and topologies need conformance results before they are advertised. |
| F6 | Each independently scaled role of each pool scales on demand measured at the queue that controls admission (EPP flow control) plus in-flight work, and on engine pressure. Never on GPU memory or GPU utilisation. Pool membership is disjoint across incompatible profiles and revisions. |
| F7 | Routing is prefix-, KV- and adapter-aware **within the authorised cache scope** (12.5), and yields to bounded wait. No service mesh. |
| F8 | Serve only verified, sealed releases of models and adapters (15). The loader is qualified per runtime. A candidate is promoted only after it receives attributable traffic and meets predeclared gates (15.8); insufficient evidence blocks promotion. |
| F9 | Every version is pinned in `versions.yaml`, with digests for images. No `latest` anywhere. |
| F10 | Python for all code we own: typed, tested, `ruff` and `mypy --strict` clean. |
| F11 | Tests, the benchmark, SLOs, alerts and dashboards are code in the repository. |
| F12 | Everything is idempotent and has a documented teardown (21, Step 18). |
| F13 | GitLab hosts the repository and runs CI/CD. No GitHub tooling. |
| F14 | **The PoC runs in the dev AWS account only.** CloudFormation goes through GitLab pipelines; everything in-cluster goes through Argo CD (and, in Mode B, the operator it deploys). Staging and prod designs are outputs of the decision report. |
| F15 | **The company gateway authenticates every request and is the only way in.** The inference ingress accepts traffic only from the company gateway's identity and trusts the caller identity it forwards (8.2). Engines accept generation requests only from the ingress, and prefill pods only from decode pods of their own pool (12.9, 17.2). **Dev-only exception (0.1):** during campaign windows, the test identity in `bench` may call pool generation listeners directly, for ingress-overhead and conformance measurements, and may call the ingress directly when the company gateway can't be reached from `bench` (8.2, 17.1). |
| F16 | **Availability inside dev.** Every lane being qualified for production use runs at least 2 base instances across at least 2 AZs on on-demand capacity. Spot capacity is additive, interruptible, and used only by profiles qualified as interruption-tolerant (7.7). Surviving capacity after the loss of the largest zone is measured (E7). |
| F17 | **Never persist captured input, generated output, or any recoverable representation of them** (rendered prompts, token IDs, tool arguments, reasoning text, embeddings of them, KV blocks on disk) in logs, traces, metrics, events, dumps, disk caches, CI artifacts or benchmark results, in any environment. KV cache tiers are memory-only. Approved test fixtures and allow-listed metadata are defined separately (16). |
| F18 | Bottlerocket on all nodes (1.4). |
| F19 | Every runtime exposes a tested startup, readiness, liveness and drain contract. A stalled worker is removed from routing and recovered within measured bounds. Legitimate peak work never triggers a restart (14). |
| F20 | Production SLIs are **completion availability** and **joint SLO attainment** per workload class, plus **compliant completions per second** (18.1). Values that come only from benchmarks are labelled as such. |
| F21 | Behaviour-changing engine settings are set explicitly and recorded with every result: generation defaults, reasoning default, prefix caching, chunk budget, sequence limits, KV dtype, shutdown timeout, LoRA limits, sleep mode, KV connector. Never engine defaults. |
| F22 | **Approved parts only, off-the-shelf first.** Allowed upstream components: the llm-d router's endpoint picker (EPP) and the Gateway API Inference Extension CRDs (InferencePool, InferenceObjective); KEDA; Karpenter; the company's Envoy AI Gateway build; the runtimes (vLLM, SGLang, TensorRT-LLM) and libraries they ship (such as NIXL); and the platform add-ons in 21, Step 2. Not used without written approval: AIBrix, Kthena, Volcano, LeaderWorkerSet, LMCache, Mooncake, Ray. Custom code only from the 0.3 allow-list. |
| F23 | **Model- and runtime-generic shared code.** The chart, ingress templates, operator, admission plugin, rules and tests contain no conditional on a model family or runtime name. Behaviour comes from profile fields. Model names may appear in API objects, fixtures, reports, generated dashboards and environment overlays. |
| F24 | **Hardware-portable.** Instance types only in `platform/nodepools/`. Workloads select abstract labels (1.6). |
| F25 | **Stateless API.** No server-side conversation storage, stored responses, Files or Batch APIs, background jobs or server-side continuation. Clients own history. |
| F26 | **Decoupled planes.** The control plane writes Kubernetes objects; the data plane reads them and serves requests. Neither calls the other on the request path. The only control-plane calls into a pod are lifecycle operations (sleep, wake, adapter load and unload) through the pod's management listener (12.9), never generation. |

### 2.2 Qualification targets (measured, not assumed)
The PoC measures each target per qualified tuple (6.6). A target that isn't met is a finding in the report, with its limiting factor and the change that would close it. It never quietly lowers a threshold.

| # | Target | Measured how |
|---|---|---|
| Q1 | **Context.** 262,144 total tokens per request (rendered input plus reserved generation) on each PoC model's `long` profile. The largest qualified value is published per profile. | E3, E4 |
| Q2 | **Cached long prefix.** For a 35,000-token shared prefix plus up to 2,048 new tokens: p95 time to first token under 1 s on a GPU-resident hit, at the stated load. App-level TTFT including misses, evictions and cold failover is reported separately. | E2 |
| Q3 | **Per-class latency** (18.3 classes and targets). | E1, E5 |
| Q4 | **Uncached long prompts.** TTFT published per length bucket (32k, 128k, 256k) against the frozen targets (18.3). | E3 |
| Q5 | **Joint attainment.** For each class, the 95% lower confidence bound of joint attainment at the stated offered load meets the class objective (19.4). | E5 |
| Q6 | **Zone loss.** Surviving warm capacity after losing the largest zone serves the protected arrival envelope at its SLO. | E7 |
| Q7 | **Cold start.** Arrival-to-first-useful-token distribution for new capacity, repeated, including failed starts. | E8 |
| Q8 | **Runtime conformance.** Each runtime passes the shared contract (6.4) on the conformance model. | E9 |
| Q9 | **Overload.** Within the protected envelope, critical traffic meets its SLO at 2× offered load. Beyond it, rejection is bounded and fair. Both hold with the EPP down. | E6 |
| Q10 | **Data handling.** Zero content found in every sink, including benchmark and CI artifacts. | E11 |
| Q11 | **Isolation.** No cross-tenant cache reuse, adapter confusion or media-ID confusion. | E11 |
| Q12 | **Stall recovery.** A stalled rank leaves routing within the readiness bound and is recovered within the measured bound, with no false restarts under the worst legitimate load. | E10 |
| Q13 | **LoRA.** An adapter released after its base pool started serves its first request without a restart. With at least 8 adapters in use on one pool, adapter-aware routing keeps p95 TTFT within 20% of the base model's at the same load. Unload never interrupts a stream. | E13 |
| Q14 | **Prefill/decode and multi-node.** A disaggregated pool serves correctly with KV transferred between pods, and its goodput is compared with an aggregated pool at the same GPU count and offered mix. A two-node instance of `general-moe` serves, and is recovered as a unit after the loss of any member. | E14 |
| Q15 | **KV tiers.** Host-RAM hits restore within the predicted bound (19.2, P5). Routing driven by engine KV events raises the request-level warm share against approximate prefix routing on the same traffic. | E15 |
| Q16 | **Model sharing and warmup.** A sleeping model serves its first token within 2 s of the request arriving (p95, with the GPU free). Two models are never awake on one shared GPU at the same time. A warmed node starts a new replica at least 50% faster than a cold node. | E16 |

### 2.3 Adaptable decisions
| Area | Default | Alternatives (type) | Decide by |
|---|---|---|---|
| Kubernetes version | 1.37 | Newest version the company allows (equivalent) | If 1.37 is blocked, use the newest allowed version and confirm Karpenter compatibility. |
| **Platform API mode** | Mode B: CRDs plus the platform operator (6.13) | Mode A: validated files rendered by Helm and Argo CD (equivalent for core serving; reduced for sharing, adapter placement and instance recovery, 6.13) | Phase 0 (3.10): Mode B if the platform owner approves custom CRDs and a cluster-scoped controller in writing; otherwise Mode A. |
| **Gang placement** | Native gang scheduling (Workload and PodGroup APIs) | Operator-level all-or-nothing placement (Mode B), or StatefulSet with a start barrier (Mode A) (equivalent for correctness; slower recovery) | Phase 0 (3.11): native only if `scheduling.k8s.io/v1beta1` PodGroups are served and the gang feature is enabled on the EKS control plane. It is Beta but disabled by default in 1.37, so expect it to be unavailable. |
| **Rate-limit store** | Amazon ElastiCache (Valkey), created by CloudFormation, for the ingress's global rate limits | Per-replica local limits set to the tenant limit divided by ingress replicas (equivalent only for the PoC; documented accuracy loss) | ElastiCache if Phase 0 shows it is allowed in dev. |
| **Shared KV tier** | None: cross-engine reuse through KV-event routing and P/D transfer only (12.3) | An approved memory-only shared tier (requirement change; LMCache's memory server is the candidate) | Requires written approval of the component (2.4). The design in 12.4 applies when approved. |
| Bottlerocket image | Karpenter alias `bottlerocket@<pinned version>` | Approved AMI IDs or tags (equivalent) | Use company-approved AMIs if published, otherwise the pinned alias. Never `latest`. |
| Model artifact location | Sealed S3 prefix, streamed by the runtime's loader | Per-pod verified copy on instance-store NVMe (13.4) (equivalent; slower cold start) | The loader qualification (E10) and warmup (E16) decide per runtime. |
| Workload identity | EKS Pod Identity | IRSA (equivalent) | Pod Identity if the agent add-on is allowed; otherwise IRSA. |
| Ingress placement | In-cluster inference ingress behind an internal NLB (5.7) | PrivateLink endpoint service if the company gateway is in another account (equivalent) | Phase 0 (3.6) records where the company gateway runs. |
| EPP HA mode | Active-passive, 2 replicas | Active-active (equivalent only after E6 shows routing quality holds) | E6 compares them only if active-passive fails an E6 condition. |
| Multi-node launcher | The runtime's native multi-node mode (vLLM multiprocessing across nodes, verify flags) | none (Ray is not approved) | A runtime without a native multi-node mode is ineligible for the `multiNode` topology. |
| Metrics store | In-cluster Prometheus (kube-prometheus-stack, trimmed) | Amazon Managed Prometheus or the company store, if KEDA can query it with low latency (equivalent) | Prefer in-cluster. Remote-write to the company store if required. |
| Dashboards | Company Grafana | Amazon Managed Grafana (equivalent) | Use what the company runs. |
| SLO tooling | Sloth | Hand-written multi-window rules (equivalent) | Sloth if obtainable. |
| Task runner | Taskfile | `make` with the same target names (equivalent) | `task` if installable from an approved source. |
| Argo CD | One per cluster | Company central Argo CD with sanctioned registration (equivalent) | Central if it exists and registration is sanctioned. |
| Certificate issuer | cert-manager with the company PKI issuer | AWS Private CA issuer (equivalent) | Whatever the company gateway already trusts. |
| Secrets sync | External Secrets Operator | Secrets Store CSI driver (equivalent) | ESO unless company policy forbids it. |
| Failure injection | AWS Fault Injection Service | Manual cordon, drain and NetworkPolicy blocks (equivalent) | FIS if allowed in dev. |
| Benchmark tool | GuideLLM 0.8.1 with the safe output configuration (16.3) | `vllm bench serve`, SGLang's and TensorRT-LLM's bench clients (equivalent only with the same safe-output checks) | GuideLLM if obtainable. |
| Smoke and contract client | pytest with `httpx` | pytest with the `openai` SDK (equivalent) | `httpx` gives raw SSE frames, which the contract tests inspect (6.4). |

### 2.4 Escalate to the human only when
- A **fixed requirement** can't be met.
- A **component outside the F22 list** would be needed (for example a shared KV tier backend, LeaderWorkerSet or Ray).
- **Custom CRDs or a cluster-scoped controller** need approval (3.10).
- You'd need to **create, broaden or bypass** IAM permissions, SCPs, permission boundaries, network rules or security tooling beyond your current role.
- An action **costs significant money or is hard to reverse**: GPU capacity outside an approved campaign window (19.1), NodePool limits above the quota plan (7.6), deleting stacks or resources you didn't create.
- A required artifact (image, chart, package, AMI, model, adapter, dataset) is **unobtainable** through every sanctioned route.
- Any data-handling question (weights or prompts leaving the account or region), or any data-handling test hit. Treat a hit as a security incident.
- A change needs another team's system (the company gateway, central PKI, log pipeline, central Argo CD). Prepare a merge request or ticket, then escalate.

When you escalate, give: what is blocked (exact error), what you tried, 2 or 3 options with trade-offs, and your recommendation. Continue with independent work while you wait.

---

## 3. Phase 0: environment discovery
Write findings to `docs/ENVIRONMENT.md` (template 23.1). Every item records the command run, the result and the conclusion.

### 3.1 Identity and account
- `aws sts get-caller-identity`: account, role, partition, region. Confirm this is the **dev** account (ownership tag or account alias). All later steps refuse to run in any other account.
- IAM: can the role create roles and policies? Test with `iam:SimulatePrincipalPolicy` or a dry-run change set. Record any permission boundary, role path, required tags, and whether `CAPABILITY_NAMED_IAM` is allowed.
- Is the **IAM API reachable from inside the VPC**? If not, Karpenter can't create instance profiles at run time: create the instance profile in CloudFormation and set `instanceProfile` in the EC2NodeClass (Step 2).
- Required CloudFormation service role, stack policies, termination protection.
- KMS: customer-managed keys required for EKS secrets, EBS and S3. Record key ARNs.

### 3.2 Network and egress
Record proxy settings and the CA bundle path. Probe each endpoint from the CI runner **and** from inside the VPC (a pod or SSM session), with short timeouts and TLS verification on. Record reachable, blocked or proxied:
```
public.ecr.aws  ghcr.io  registry-1.docker.io  quay.io  nvcr.io  registry.k8s.io  docker.io
github.com  raw.githubusercontent.com  objects.githubusercontent.com
pypi.org  files.pythonhosted.org  huggingface.co
api.ecr.<region>.amazonaws.com  s3.<region>.amazonaws.com  sts.<region>.amazonaws.com
```
- VPC endpoints present: S3 gateway, ECR api and dkr, STS, EKS, EKS Auth, EC2, SQS, SSM, CloudWatch Logs, Elastic Load Balancing, KMS.
- Private subnets: which have NAT, which are isolated, their AZs and free IPs. Free IPs per subnet must cover the peak node and pod count implied by 7.6 plus 50%.

### 3.3 Artifact sources
Internal container registry or mirror, PyPI index, Helm/OCI repository, Hugging Face mirror, approved base images. Record naming conventions and authentication from nodes and CI.

### 3.4 EKS and EC2 capability
- `aws eks describe-cluster-versions`: 1.37 offered here, and its standard-support end date.
- `aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=g6.2xlarge,g6.4xlarge,g6.12xlarge,g5.2xlarge,g5.12xlarge`. Intersect with your subnets' AZs. At least 2 AZs must offer both g6.2xlarge or g6.4xlarge and g6.12xlarge, or F16 can't hold: escalate.
- **Quota.** Read "Running On-Demand G and VT instances" (L-DB2E81BA) and "All G and VT Spot Instance Requests" (L-3819A6DF). The plan assumes **760 on-demand and 64 Spot vCPUs**. Also record G-family vCPUs already used by other workloads in the account: the sum of NodePool limits (7.5) must stay at or below quota minus that usage. If either differs from the plan, recompute 7.5 and 7.6 before Step 2.
- Record any existing On-Demand Capacity Reservations for g6 types. Dev uses plain on-demand by default. Reservations, if present, are used through `capacityReservationSelectorTerms` and the `reserved` capacity type.
- Note that an offering does not guarantee launch capacity. E8 records insufficient-capacity errors.
- Bottlerocket: approved variants and versions, admin-container policy, mandated `settings.*` keys, a company base TOML to merge, and the device-plugin time-slicing setting for the pinned version (13.2).

### 3.5 Model artifacts
- List the bucket prefix: archive names, sizes, encryption key.
- Inspect archive structure without full extraction: top-level directory, `config.json` and tokenizer location, real compression format (from magic bytes, not the extension).
- Choose the conformance model and its LoRA test adapters using the rules in 1.5. Record the candidate list, licence decisions and the import route.
- Record licences of all models against the company's approved list (`catalog/licences.yaml`).

### 3.6 Gateway, observability and operations
- **Company gateway.** Where it runs (this cluster, another cluster, another account), how it reaches upstreams (internal NLB or PrivateLink), the client certificate it presents, and how it forwards the authenticated identity (a signed token or headers; record the exact names and the signing key source). The inference ingress trusts nothing else (8.2).
- **Inference ingress build.** The company's Envoy AI Gateway build (also published as Agent Router) as an inference-owned instance: version and chart. Confirm the pinned version supports InferencePool backends, `failureMode`, external processing (for the admission plugin), global rate limits with a token cost, and originating TLS with a client certificate to InferencePool endpoints (decides ADR 0012, 17.3).
- **Guardrails and PII components.** The company's approved guardrail and PII redaction components the ingress can call (models, services, policies), and whether their placeholders are deterministic within a tenant scope. E2 tests determinism, and 12.8 says what happens if it fails.
- Metrics, logs, traces, dashboards and paging systems. Required log agent DaemonSet (must tolerate the GPU taint).
- Argo CD (central or per cluster), cert-manager and the PKI issuer, the secret store and sync mechanism, AWS Fault Injection Service in dev, and whether Amazon ElastiCache (Valkey) is allowed in dev (rate-limit store, 2.3).

### 3.7 Policy in the cluster
Admission policy (Kyverno, Gatekeeper, Pod Security Admission level) and rules affecting us: non-root, read-only root filesystem, registry allow-lists, required labels, resource limits, privileged DaemonSets (the DCGM exporter needs host access).

### 3.8 GitLab
Runners inside the dev VPC (private EKS endpoint), GitLab OIDC trust to AWS and the deploy role, protected branches and environments, CODEOWNERS, mandated security templates, Renovate availability, allowed image registry.

### 3.9 Runtime availability
For each runtime (vLLM, SGLang, TensorRT-LLM `trtllm-serve`), record: the image and digest obtainable through the mirror; its CUDA build against the node driver; the supported-model list for the pinned version; whether the Qwen3.5 architecture and the conformance model are listed; and, per feature, whether the pinned version supports it: LoRA (static and runtime loading) for each model, sleep mode, KV events, a CPU offloading KV connector, a P/D KV connector (NIXL, and which transports it can use without RDMA), and a native multi-node mode. Pin versions in `versions.yaml`.

### 3.10 Platform API mode (decides 6.13)
Ask the platform owner, with the CRD definitions and the operator's RBAC attached, whether custom CRDs in the `inference.platform` group and one cluster-scoped controller are allowed in dev. Record the written answer. Approved: Mode B. Not approved, or no answer before Step 5: Mode A. Mode B can be adopted later without changing any API object, because both modes read the same schemas.

### 3.11 Gang scheduling
Run `kubectl api-resources --api-group=scheduling.k8s.io` and check for `podgroups` and `workloads` at `v1beta1`. Then create a two-pod PodGroup in the sandbox with an unsatisfiable second pod and confirm that neither pod binds. Both must pass for native gang placement (7.3). Record the result.

### 3.12 Ingress and EPP plugin inventory
From the pinned llm-d router chart, record the bundled EndpointPickerConfig and the names of every available profile handler, filter, scorer and picker, including: the single and disaggregated profile handlers; prefill and decode filters; approximate and precise (KV-event) prefix scorers; KV-utilisation, queue and LoRA-affinity scorers; and the flow-control feature gate. Section 9.2 maps behaviour to these names. Also record, from the chart's documentation and configuration: whether flow control holds requests while a pool has no ready endpoint (9.3, shared pools); whether each EPP replica can subscribe to KV events per pod (12.3); and which metric, if any, exposes queued prompt tokens per role (9.5). Each has its fallback in the section named.

### 3.13 Network
Measure TCP throughput and round-trip latency between two g6.4xlarge nodes and between two g6.12xlarge nodes in the same AZ, and across AZs, with an approved network benchmark image, **for one flow and for 8 parallel flows** (AWS caps a single flow at about 5 Gbps outside a cluster placement group). These numbers replace the network assumptions in 19.2 and set the NIXL/UCX and NCCL socket-parallelism settings (11.2, 11.4).

Also confirm, from AWS documentation for the pinned instance types and the company's network policy, whether traffic between g5 and g6 instances in the VPC is encrypted in transit by the Nitro hardware. KV blocks (P/D, 11.2), pipeline activations (11.4) and KV events (12.3) cross the network unencrypted at the application layer, so 17.3 permits them only if that answer is yes and the security owner records acceptance. If it is no, P/D and multi-node run only inside a single node in the PoC, and the report states the encryption requirement for production.

### 3.14 Exit criteria
- `docs/ENVIRONMENT.md` answers every item above.
- `versions.yaml` holds verified versions and the resolved source and digest of every artifact.
- ADRs exist for every adaptable decision that departs from its default.
- The quota plan (7.6) is confirmed against the real quota values.
- The platform API mode (3.10) and the gang placement method (3.11) are recorded.

### 3.15 Version verification
- Start from the pins in 24. Check the latest patch in the same minor through the sanctioned source. Newer patches are fine.
- A newer minor needs an ADR with release-note review and compatibility checks: Karpenter against Kubernetes; each runtime's CUDA build against the node driver; the EPP against the InferencePool CRD version; the ingress against the InferencePool CRD version; the EPP's plugin names against 9.2.
- If a pinned version doesn't exist, use the closest real one and record it.

---

## 4. Supply chain and mirroring
Don't write a mirroring program. In order:
1. The company artifact manager's remote repositories (OCI images, Helm charts, PyPI, Hugging Face).
2. ECR pull-through cache rules (`AWS::ECR::PullThroughCacheRule`) per upstream registry, created by CloudFormation. Nodes use them through `settings.container-registry.mirrors`.
3. Otherwise, `crane copy` or `skopeo copy` (images) and `helm pull` plus `helm push` (charts), as Taskfile one-liners driven by `versions.yaml`.

- **`task mirror-check`** renders every chart with our values, lists every image, and fails if any image can't be resolved from the internal source **by digest**.
- **Vendored files**: Karpenter's CloudFormation template (`infra/cfn/vendor/karpenter-<version>.yaml`) and the InferencePool CRDs (`platform/crds/gaie-<version>.yaml`), each with source URL and SHA-256 in `versions.yaml`.
- The corporate CA is trusted by every image we build and by Python tools (`SSL_CERT_FILE`, or `UV_NATIVE_TLS=true` for uv).
- Runtime images are mirrored by digest. Each runtime image gets an SBOM and a scan before first use (17.4).

---

## 5. Architecture

### 5.1 Boundary and planes
```mermaid
flowchart LR
  CG[Company gateway<br/>authentication only]
  subgraph IB["Inference boundary (dev EKS cluster)"]
    subgraph DP["Data plane: serves requests"]
      ING[Inference ingress<br/>listeners, routes, rate limits]
      ADM[Admission plugin<br/>tenant policy, content, sizing,<br/>route resolution, outcome]
      REN[Renderer<br/>exact token counts]
      EPP[EPP per pool<br/>llm-d: filters, scorers, flow control]
      subgraph POOLS["Engine pools"]
        E1[engine pods<br/>sidecar + engine]
        PD[prefill and decode pods]
        MN[multi-node instance<br/>leader + workers]
      end
      KV[(KV tiers<br/>HBM, host RAM,<br/>P/D transfer)]
    end
    subgraph CP["Control plane: declares and reconciles"]
      API[Platform API<br/>9 resource kinds]
      REC[Reconciler<br/>Mode A: Argo CD + chart<br/>Mode B: operator]
      LC[Lifecycle loops, Mode B<br/>sleep and wake, adapters, recovery]
      SC[KEDA + HPA]
      KP[Karpenter]
      RL[Release pipeline]
      OBS[Prometheus, alerts]
    end
  end
  S3[(Sealed releases)]
  CG -->|mTLS, forwarded identity| ING
  ING <-->|ext_proc| ADM
  ADM -.->|large requests| REN
  ING <-->|ext_proc| EPP
  ING -->|mTLS to picked pod| POOLS
  POOLS --- KV
  API --> REC --> POOLS
  REC --> EPP
  REC --> ING
  LC -->|management listener| POOLS
  OBS --> SC --> POOLS
  POOLS -.-> KP
  RL --> S3 --> POOLS
  POOLS -.->|metrics, KV events| OBS
  POOLS -.->|KV events| EPP
```

- **The boundary starts after authentication.** The company gateway authenticates every caller and forwards the request with the caller's identity over mTLS. Everything else happens inside the boundary.
- **Two planes, decoupled (F26).** The control plane turns platform API objects into Kubernetes objects: Deployments, StatefulSets, InferencePools, InferenceObjectives, EPP configuration, ingress routes, admission configuration and ScaledObjects. The data plane reads those objects and serves requests. The data plane never calls the control plane, and the control plane never handles a request. If the whole control plane stops, serving continues at its current size and configuration.
- **Two exceptions, both outside the request path:** the lifecycle loops (Mode B) call each pod's management listener to sleep, wake, and load or unload adapters (12.9); and KEDA reads demand from Prometheus to set replica counts.

### 5.2 Components
| Component | Plane | Implemented by | Responsibility | State it holds |
|---|---|---|---|---|
| Inference ingress | Data | Company Envoy AI Gateway build, inference-owned instance (Gateway API implementation) | TLS listeners, route matching to InferencePools, global rate limits, circuit breakers, timeouts, calls to the admission plugin and EPPs | Rate-limit counters (ElastiCache or local, 2.3) |
| Admission plugin | Data | Our external processor (0.3) | Pipeline stages 2 to 6 and 9 (8.1) | Per-request memory, plus one in-process concurrency counter per tenant (8.3) |
| Renderer | Data | The pinned runtime's tokenizer or render endpoint on CPU, per artifact | Exact token counts for requests near a lane limit (8.5) | None |
| EPP | Data | llm-d router endpoint picker, gateway mode, one per InferencePool | Flow control, filters, scorers, picker; P/D pairing; LoRA affinity; prefix index (9) | Queues; approximate or KV-event prefix index (memory) |
| Engine pod | Data | Runtime image + Envoy sidecar (+ llm-d routing sidecar on decode pods) | Generation; KV tiers; adapter slots; sleep | KV cache and adapters in memory only |
| Platform API | Control | CRDs (Mode B) or schema-validated files (Mode A) (6) | The declared state | In Git, and in the cluster in Mode B |
| Reconciler | Control | Argo CD and the model-server chart (Mode A), plus the platform operator (Mode B) | Native objects from API objects; status (Mode B) | None outside Kubernetes |
| Lifecycle loops | Control | Platform operator (Mode B only) | Sleep and wake, GPU leases, readiness gates, adapter placement, instance recovery (13, 10, 7.11) | Leases (Kubernetes `Lease` objects) |
| Autoscaling | Control | KEDA and the HPA | Burst replicas per role from demand (9.5) | None |
| Capacity | Control | Karpenter | GPU nodes within NodePool limits (7.5) | None |
| Release pipeline | Control | GitLab jobs (15.1) | Verified, signed, sealed model and adapter releases | Release store bucket |
| Observability | Control | Prometheus, Alertmanager, DCGM exporter, dashboards | SLIs, SLOs, alerts, scaling inputs (18) | Metrics (14 days) |

**Coverage against the reference designs.** Each capability AIBrix or Kthena provides, and how this boundary provides it with approved parts:

| Capability | AIBrix | Kthena | This platform |
|---|---|---|---|
| Declarative serving API | Model and adapter CRDs, StormService | ModelServing, ModelServer, ModelRoute, AutoscalingPolicy CRDs | Nine platform API kinds, as CRDs (Mode B) or validated files (Mode A) (6) |
| Request gateway | Envoy Gateway with a routing plugin over ext_proc | kthena-router | Company Envoy AI Gateway build as inference ingress, admission plugin, llm-d EPP (5.3, 8, 9) |
| Routing strategies | Random, least-request, prefix-cache, fairness, SLO, session affinity, P/D | LoRA affinity, KV and GPU cache, latency-aware | EPP scorers per pool type: prefix (approximate or precise), KV, queue, LoRA affinity, P/D handler; fairness and priority through flow control (9.2, 9.3) |
| Rate limits and fairness | Redis-backed limits | Router rate limits and fairness | Ingress global rate limits (ElastiCache or local), tenant quotas, EPP fairness bands (8.3) |
| LoRA lifecycle | Adapter controller | Adapter-aware routing | `AdapterSet`, adapter-sync, runtime resolver, affinity routing, Mode B preload (10) |
| P/D and multi-node | StormService roles | ServingGroups with roles, gang via Volcano | Workload model with roles; llm-d P/D; StatefulSet instances with native gang, operator barrier or start barrier (7, 11) |
| Autoscaling | HPA, KPA, APA | AutoscalingPolicy and bindings | KEDA on EPP demand per role, base and burst split (9.5) |
| Distributed KV cache | L1 DRAM and L2 tiers, KV event sync | KV-aware routing | Host offload, KV-event routing, P/D transfer; shared tier designed and gated (12) |
| Model sharing and cold start | Model warmup, GPU optimizer | | Sleep and wake on time-sliced GPUs (Mode B), warm nodes, pre-pulled images, sealed compile caches (13) |
| Runtime sidecar | AI engine runtime | | Envoy sidecar per engine pod with fixed listeners (12.9) |
| Files and Batch APIs | Metadata service | | **Not adopted:** stateless API only (F25) |

### 5.3 Request path
1. The company gateway authenticates the caller and forwards the request to the ingress's listener through the internal NLB, presenting its client certificate and the caller's identity.
2. The ingress verifies the gateway's certificate and calls the admission plugin.
3. The admission plugin runs the pipeline stages (8.1): identity, tenant policy, content, sizing, route resolution. It returns the chosen route (alias, lane, release, adapter), the priority, the cache salt and any rejection.
4. The ingress matches the route to one InferencePool, applies global rate limits and circuit breakers, and calls that pool's EPP.
5. The EPP queues the request in its priority band, filters and scores endpoints, and returns the chosen pod. For a disaggregated pool it also names the prefill pod.
6. The ingress forwards the request over mTLS to the chosen pod's Envoy sidecar, which passes it to the engine (on decode pods, through llm-d's routing sidecar, which first runs prefill on the named pod and pulls its KV).
7. The response streams back through the ingress. The admission plugin rehydrates PII placeholders, meters tokens and records the outcome event.

### 5.4 Control loops
| Loop | Input | Decision | Actuator | Mode |
|---|---|---|---|---|
| Release | A new upstream archive or adapter | Verify, extract, sign, publish, read back, seal | Release pipeline writes a `ModelArtifact` (15.1) | A and B |
| Deployment | `ModelDeployment` | Child objects for each role and the pool | Argo CD + chart (A) or operator (B) | A and B |
| Route | `ModelRoute`, `TenantPolicy` | Ingress routes, admission configuration, canary weights | Argo CD + chart (A) or operator (B) | A and B |
| Scaling | EPP demand per pool and role | Burst replicas | KEDA and HPA (9.5) | A and B |
| Capacity | Pending pods | Nodes | Karpenter (7.5) | A and B |
| Sleep and wake | Demand for a sleeping model; idle time of an awake one | Which model holds each shared GPU | Operator calls the management listener; GPU leases (13.3) | B |
| Adapter placement | Adapter demand and pod adapter slots | Which pods preload which adapters | Operator calls the management listener (10.4) | B (A: on demand only) |
| Instance recovery | A failed member of a multi-pod instance | Recreate the whole instance | Operator (B), or the start barrier (A) (7.11) | A and B |
| Health | Probes | Restart or remove from routing | Kubelet (14) | A and B |

### 5.5 Serving identity
Every routable unit has a **`poolId`**. All selectors, routes, metric filters, autoscaler queries, disruption budgets and analysis queries use it. Nothing selects by model name, served-model name, Deployment name or lane name alone.

| Field | Example | Meaning |
|---|---|---|
| `alias` | `general-small` | Stable public name consumers call. Model-neutral. |
| `lane` | `standard` or `long` | The serving profile family (6.6). |
| `release` | `r-2026-12-20-1` | Immutable model release (15.1). |
| `runtimeRef` | `vllm-0350` | Runtime profile (6.3). |
| `hardwareRef` | `l4-tp1` | Hardware profile (6.5). |
| `revision` | `a41f9c` | First 6 hex characters of the SHA-256 of the `ModelDeployment` spec and the rendered pod templates of all its roles, **with every `inference.platform/*` label and all replica counts removed**, plus the digest of every profile the deployment references. Base and burst pods of one role hash identically. Any other change gives a new revision. |
| `poolId` | `general-small-standard-a41f9c` | `<alias>-<lane>-<revision>`, at most 45 characters, so derived names (`-base`, `-burst`, `-epp`, `-sheddable`, `-prefill`, `-decode`) stay within Kubernetes' 63-character limit. |
| `role` | `engine`, `prefill`, `decode`, `leader`, `worker` | The pod's role in its instance (7.1). |
| `instance` | `0`, `1` | Index of a multi-pod instance (multi-node only). |
| `capacityRole` | `base` or `burst` | Placement and scaling role (7.4). |

**Kubernetes labels on every engine pod** (prefix `inference.platform/`): `managed=true`, `pool`, `alias`, `lane`, `release`, `runtime`, `hardware`, `revision`, `role`, `capacity-role`, and `instance` where it applies. Disaggregated pools also carry llm-d's role label (`llm-d.ai/role: prefill` or `decode`; verify the key for the pinned EPP), because the EPP's prefill and decode filters select by it.

| Object | Selects or filters by | Notes |
|---|---|---|
| Base and burst workloads of each role | `pool`, `role`, `capacity-role` | Immutable selectors. Base replicas from the API object; burst replicas from the HPA. |
| InferencePool | `pool` and the routable roles (`engine`, `prefill`, `decode`, `leader`) | Multi-node workers are never endpoints. |
| EPP | one per InferencePool | Configured with that pool's scheduling profile (9.2) and runtime metric mapping (6.3). |
| Ingress route | `alias` + `lane` + release assignment (15.9) → InferencePool | Lane chosen by admission (8.6). |
| PodMonitor | `managed=true` | Relabels every identity label into target labels. |
| KEDA ScaledObject | `inference_pool="<poolId>"` (EPP series); `role`; base readiness from `kube_pod_labels` (9.5) | Targets one role's burst workload. |
| PodDisruptionBudget | `pool`, `role`, `capacity-role=base` | One per role. |
| Canary analysis | `pool` | Candidate-only and stable-only series. |

**Rules:** pools are pairwise disjoint, and the chart and operator refuse to render two pools with the same `poolId`. **One stable pool (plus at most one canary candidate) per alias and lane.** Experimental pools get their own alias, entitled only to synthetic test tenants: `general-small-pd`, `general-large-pd`, `general-small-shared`, `conformance-vllm`, `conformance-sglang`, `conformance-trtllm`, `conformance-lora`, `conformance-drill`, `general-large-fp8`, `general-large-mtp`, `general-small-fp8kv`. **Revisions are new objects:** a new revision is always a new `ModelDeployment` named `<alias>-<lane>-<release>-<n>`, and CI rejects any change other than replica counts to a `ModelDeployment` that a `ModelRoute` references as stable or candidate, so an edit can never replace a live pool without a canary. A change to anything in a pool's spec except replica counts creates a new revision, so a new pool. The engine's served-model name is internal: the admission plugin rewrites `model` from the alias (or the adapter alias, 10.3) to the pool's served name (8.6). Request IDs, tenant IDs and session keys never appear as metric labels.

### 5.6 Namespaces and nodes
| Namespace | Runs | Nodes |
|---|---|---|
| `inference-ingress` | Ingress data plane (3 replicas across zones), admission plugin (3 replicas), renderers | `role=ingress` managed node group, 3 nodes over 3 AZs |
| `inference` | Engine pods, EPPs | Engines on GPU NodePools; EPPs on `role=system` |
| `inference-system` | Platform operator (Mode B), KEDA, Argo CD applications for the platform API | `role=system` |
| `platform` | Prometheus, Alertmanager, Argo CD, cert-manager, External Secrets, AWS Load Balancer Controller | `role=system` managed node group, 3 nodes over 3 AZs (min 3, max 6) |
| `gpu-monitoring` | DCGM exporter (the only `privileged` namespace, documented exception) | DaemonSet on GPU nodes |
| `bench` | Load generator Jobs, synthetic probes | `role=loadgen` Karpenter NodePool (CPU instances, not GPU quota) |

### 5.7 Ingress placement (ADR 0001, decided)
**Decision:** the inference ingress runs in the same cluster as the engines and uses InferencePool backends. The company gateway reaches it through an internal NLB with a TCP listener (or a PrivateLink endpoint service if the company gateway runs in another account, 3.6). The ingress terminates TLS and verifies the company gateway's client certificate.

**Why:** it is the shortest path (ingress → engine pod, with the EPP consulted over ext_proc), fail-open is sound because the ingress proxy and the EPP fail independently, and the boundary owns its own entry point, so every stage after authentication is under this platform's control.

**NLB:** TCP listener (an NLB TLS listener has a fixed 350 s idle timeout, which a silent long prefill can exceed), idle timeout above every timer in 14.4, and target deregistration delay above the longest stream.

---

## 6. Platform API

### 6.1 Resource kinds
Group `inference.platform/v1alpha1`. All kinds are namespaced (`inference`). Every object lives in Git under `platform-api/`. Argo CD applies them as custom resources (Mode B) or applies the native objects the chart renders from them (Mode A).

| Kind | Written by | Read by | Declares |
|---|---|---|---|
| `ModelArtifact` | Release pipeline only (15.1) | Reconciler, admission plugin | One immutable model or adapter release and its capabilities |
| `RuntimeProfile` | Platform team | Reconciler, admission plugin | How to run one runtime version without knowing which it is |
| `HardwareProfile` | Platform team | Reconciler | One pod shape on one accelerator |
| `ServingProfile` | Platform team | Reconciler, admission plugin, EPP config | The consumer contract for one lane: limits, defaults, classes, timers |
| `ModelDeployment` | Platform team | Reconciler, lifecycle loops | One pool: artifact, profiles, topology of roles, replicas, sharing, adapters, cache |
| `ModelRoute` | Platform team | Reconciler, admission plugin | One alias: its lanes, releases and canary weights, adapter aliases |
| `AdapterSet` | Platform team | Reconciler, lifecycle loops, EPP | The adapters a pool may serve and how they are loaded |
| `AutoscalingPolicy` | Platform team | Reconciler (KEDA objects) | How each role of a deployment scales |
| `TenantPolicy` | Platform team | Admission plugin, ingress rate limits | What a tenant may call, its quotas, priority, cache scope and content policy |

**Eligibility = artifact capability ∩ runtime capability ∩ hardware capability ∩ platform policy ∩ tested combination.** The reconciler refuses a `ModelDeployment` that asks for a capability any layer lacks (for example LoRA on a runtime profile with `lora.supported: false`), and the admission plugin advertises only qualified capabilities per alias (6.8).

### 6.2 `ModelArtifact` (generated, immutable)
| Field | Content |
|---|---|
| `kind` | `model` or `adapter` |
| `release`, `uri` | Release ID and sealed prefix |
| `manifestDigest`, `signature` | Digest and signature of the release manifest (15.3) |
| `task` | `generate` (only task in the PoC) |
| `baseArtifact` | Adapters only: the model release it was trained for (exact) |
| `tokenizer`, `chatTemplate`, `processor`, `generationConfig` | Digests of each file |
| `nativeContext` | From `config.json` |
| `attention` | Layout for memory and cache planning, for example `{type: hybrid-linear, fullAttentionEvery: 4, kvHeads: 4, headDim: 256, linearStateBytesPerSeq: <computed>}` |
| `modalities` | `{input: [text, image], output: [text]}` as declared |
| `reasoning`, `tools` | Support, default, control field, parser hint |
| `history` | Multi-turn replay rule: whether prior reasoning is sent back, how tool calls and results are ordered; E9 tests it with the client holding all state (F25) |
| `adapter` | Adapters only: `{rank, targetModules, sizeBytes}` from `adapter_config.json` |
| `precisions` | Supported weight precisions |
| `licence`, `provenance` | Licence ID on the allow-list; source, retrieval date, approver |
| `trustRemoteCode` | Must be `false` unless a security approval is referenced |

### 6.3 `RuntimeProfile`
Everything the chart and operator need to run an engine without knowing which engine it is.

```yaml
apiVersion: inference.platform/v1alpha1
kind: RuntimeProfile
metadata: {name: vllm-0350}
spec:
  engine: vllm                       # informational; templates never branch on it (F23)
  image: <registry>/vllm/vllm-openai@sha256:<digest>
  command: ["vllm", "serve"]
  args:                               # {placeholders} come from other API objects
    model: ["{artifact.uri}", "--load-format", "runai_streamer"]
    servedName: ["--served-model-name", "{pool.servedName}"]
    listen: ["--host", "127.0.0.1", "--port", "8001"]       # only the pod's sidecar reaches the engine (12.9)
    tp: ["--tensor-parallel-size", "{hardware.tp}"]
    pp: ["--pipeline-parallel-size", "{topology.pp}"]
    maxModelLen: ["--max-model-len", "{serving.totalLimit}"]
    maxNumSeqs: ["--max-num-seqs", "{serving.maxNumSeqs}"]
    chunkBudget: ["--max-num-batched-tokens", "{serving.chunkBudget}"]
    prefixCache: ["--enable-prefix-caching"]
    gpuMemUtil: ["--gpu-memory-utilization", "{serving.gpuMemoryUtilization}"]
    mmLimits: ["--limit-mm-per-prompt", "{serving.mediaLimitsJson}"]        # only when the artifact has non-text input
    shutdown: ["--shutdown-timeout", "{serving.drainSeconds}"]
    generationDefaults: ["--generation-config", "vllm", "--override-generation-config", "{serving.generationDefaultsJson}"]
    reasoningDefault: ["--default-chat-template-kwargs", "{serving.reasoningDefaultJson}"]   # verify flag name
    parsers: ["--reasoning-parser", "{artifact.reasoning.parser}", "--enable-auto-tool-choice", "--tool-call-parser", "{artifact.tools.parser}"]
    lora: ["--enable-lora", "--max-loras", "{adapters.maxLoras}", "--max-cpu-loras", "{adapters.maxCpuLoras}", "--max-lora-rank", "{adapters.maxRank}"]
    sleep: ["--enable-sleep-mode"]
    kvTransfer: ["--kv-transfer-config", "{cache.kvTransferConfigJson}"]   # offloading connector or P/D connector (12)
    kvEvents: ["--kv-events-config", "{cache.kvEventsConfigJson}"]          # verify flag name
    multiNode: ["--nnodes", "{topology.nodesPerInstance}", "--node-rank", "{pod.rank}", "--master-addr", "{instance.leaderAddress}"]   # verify; native multi-node only
  env:
    lora: {VLLM_ALLOW_RUNTIME_LORA_UPDATING: "true", VLLM_PLUGINS: "lora_filesystem_resolver", VLLM_LORA_RESOLVER_CACHE_DIR: "/var/lib/adapters"}
    sleep: {VLLM_SERVER_DEV_MODE: "1"}     # exposes development endpoints; the sidecar keeps them off the generation listener (12.9)
  allowedExtraArgs: []                # only flags listed here may come from a serving profile; security and core limits are never in this list
  ports: {engine: 8001}               # sidecar listeners: 8443 generation (mTLS), 8002 health and metrics, 8444 management (mTLS)
  probes:
    startup:   {path: /health, timeoutSeconds: 5, periodSeconds: 10}
    readiness: {path: "/health_generate?timeout_s={serving.readinessProbeBudgetS}"}
    liveness:  {path: /health, timeoutSeconds: 5, periodSeconds: 10, failureThreshold: 6}   # the container's only livenessProbe by default
    livenessStall: {path: "/health_generate?timeout_s={serving.stallProbeBudgetS}", timeoutSeconds: 62, periodSeconds: 65, failureThreshold: 2, terminationGracePeriodSeconds: 30}   # replaces liveness only after E10 qualifies it (14.3)
  drain: {native: true, mechanism: shutdown-timeout}
  cancellation: {onClientDisconnect: abort}
  capabilities:                       # each verified by E9 or the feature experiments; false makes the feature ineligible
    lora: {supported: true, runtimeLoading: true, resolver: filesystem}
    sleep: {supported: true, levels: [1, 2]}   # readiness of sleeping pods comes from a readiness gate (13.3)
    kvEvents: {supported: true}
    kvConnectors: {offloadCpu: true, pdTransfer: nixl}
    multiNode: {native: true, parallelism: [pp]}
    cacheIsolation: {perRequestSalt: true, field: cache_salt}
  routes:                             # enforced by the pod's Envoy sidecar (12.9); every other path returns 404
    generation: ["/v1/chat/completions", "/v1/completions"]
    ops: ["/health", "/health_generate", "/metrics"]
    management: ["/sleep", "/wake_up", "/is_sleeping", "/v1/load_lora_adapter", "/v1/unload_lora_adapter"]
  metrics:                            # source series → platform series (6.12); unit and type are part of the contract
    waiting:  {series: "vllm:num_requests_waiting", type: gauge, unit: requests}
    running:  {series: "vllm:num_requests_running", type: gauge, unit: requests}
    kvUsage:  {series: "vllm:kv_cache_usage_perc", type: gauge, unit: ratio_0_1}
    preemptions: {series: "vllm:num_preemptions", type: counter, unit: events}
    promptTokens: {series: "vllm:prompt_tokens", type: counter, unit: tokens}
    generationTokens: {series: "vllm:generation_tokens", type: counter, unit: tokens}
    stepTokens: {series: "vllm:iteration_tokens_total", type: histogram_count, unit: steps}   # verify
    prefixHits: {series: "vllm:prefix_cache_hits", type: counter, unit: tokens}
    prefixQueries: {series: "vllm:prefix_cache_queries", type: counter, unit: tokens}
    loraActive: {series: "vllm:lora_requests_info", type: gauge, unit: adapters}   # verify
  eppModelServerRuntime: vllm         # value the EPP needs for this runtime's metric names (verify per EPP version)
```

Every value marked "verify" is checked against the pinned image in Phase 0 (3.9). The SGLang and TensorRT-LLM profiles follow the same schema. A capability the runtime lacks is `false`, which makes every feature that depends on it ineligible for that runtime. The chart never substitutes a workaround.

Initial metric mappings to verify (the live `/metrics` is authoritative):

| Platform signal | vLLM | SGLang | TensorRT-LLM (`trtllm-serve`) |
|---|---|---|---|
| waiting | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` | `trtllm_num_requests_waiting` |
| running | `vllm:num_requests_running` | `sglang:num_running_reqs` | `trtllm_num_requests_running` |
| KV usage (ratio) | `vllm:kv_cache_usage_perc` | `sglang:token_usage` | `trtllm_kv_cache_utilization` |
| TTFT histogram | `vllm:time_to_first_token_seconds` | `sglang:time_to_first_token_seconds` | `trtllm_time_to_first_token_seconds` |
| Metrics enablement | on by default | `--enable-metrics` | needs server-side configuration; verify for the pinned version |

### 6.4 Runtime conformance contract
A runtime is eligible for a tuple only after these pass on that tuple (E9 for core items; E13 to E16 for capability items). Tests live in `tests/conformance/` and run through the ingress and, inside campaign windows, directly from the test identity.

| Area | Test |
|---|---|
| API surface | Allowed fields accepted; disallowed fields rejected with the platform error (8.11); `/v1/models` lists only the served names. |
| Token accounting | `usage.prompt_tokens` equals the renderer's count for the same request (8.5), across Unicode, tool schemas, images and multi-turn history. |
| Streaming | Raw SSE framing valid; exactly one terminal event; `finish_reason` correct for stop, length and tool calls; final usage chunk present when requested. |
| Structured output | Full JSON Schema validation for the supported schema subset; invalid schemas rejected. |
| Tools | Single, parallel and nested tool calls parse; arguments validate; tool-call IDs stable within a response. |
| Reasoning | Server default matches the serving profile; on and off both honoured; budget exhaustion defined; reasoning plus tools plus streaming in one request. |
| Limits | Total, input, output and media limits enforced by the engine at the exact boundaries (8.11). |
| Cancellation | Client disconnect while queued and mid-decode releases the sequence within 2 s. |
| Drain | On SIGTERM with the profile's drain setting, in-flight streams complete and new requests are refused. |
| Health | Startup, readiness and liveness paths behave as declared; a stalled rank is detected (E10). |
| Metrics | Every mapped series exists with the declared type and unit; unmapped signals are marked unavailable. |
| Isolation | The cache salt prevents cross-scope prefix hits (12.6). |
| Route surface | Only the profile's `routes` are reachable from outside the pod (17.2). |
| LoRA | Static and runtime-loaded adapters produce outputs that match the adapter's reference outputs (greedy, 20 prompts); unknown adapter names are rejected; unload during a stream doesn't interrupt it (E13). |
| Sleep and wake | Level 1 sleep frees at least 90% of the engine's GPU memory; `/health` passes while asleep; wake restores service with identical greedy outputs (E16). |
| KV events | Events arrive for block store and evict on every tier the profile uses (E15). |
| P/D connector | A disaggregated request produces the same greedy output as an aggregated one; a prefill failure surfaces as a defined error or an aggregated fallback (E14). |
| Multi-node | A multi-node instance produces the same greedy output as a single-node reference on 20 prompts; a member failure ends the whole instance (E14). |
| Data handling | E11 finds no content in the runtime's logs, dumps or files. |

### 6.5 `HardwareProfile`
```yaml
apiVersion: inference.platform/v1alpha1
kind: HardwareProfile
metadata: {name: l4-tp4}
spec:
  gpuClass: 4x
  accelerator: l4
  gpuSharing: whole                  # whole | time-sliced
  gpusPerPod: 4
  parallelism: {tp: 4}               # per pod; pp across pods is a topology field (6.7)
  usableDeviceMemoryGiB: 22
  hostMemoryGiB: 192
  interconnect: pcie
  networkGbps: 40                    # AWS "up to" figure; 3.13 records the measured value
  fp8: true
  shmSize: 16Gi
  podResources: {cpu: "40", memory: 120Gi, memoryLimit: 130Gi}   # serving profiles with KV offload or sleep backups raise memory (6.6)
```

| `hardwareRef` | Instance | GPUs, TP | Accelerator | Sharing | `podResources` (cpu, memory, limit) | `shmSize` |
|---|---|---|---|---|---|---|
| `l4-tp1` | g6.2xlarge | 1, 1 | `l4` | whole | 5, 24Gi, 28Gi | 2Gi |
| `l4-tp1-highmem` | g6.4xlarge | 1, 1 | `l4` | whole | 12, 44Gi, 52Gi | 2Gi |
| `l4-tp1-shared` | g6.4xlarge | 1 slot of 2 time-sliced slots | `l4` | time-sliced | 6, 26Gi, 26Gi per slot (request = limit, includes the sleep backup, 7.8) | 2Gi |
| `l4-tp4` | g6.12xlarge | 4, 4 | `l4` | whole | 40, 120Gi, 130Gi | 16Gi |
| `a10g-tp1` | g5.2xlarge | 1, 1 | `a10g` (`fp8: false`) | whole | 5, 24Gi, 28Gi | 2Gi |
| `a10g-tp4` | g5.12xlarge | 4, 4 | `a10g` (`fp8: false`) | whole | 40, 120Gi, 130Gi | 16Gi |

The engine pod's Envoy sidecar requests 0.5 CPU and 256Mi (limits 1 CPU, 512Mi) in every profile; llm-d's routing sidecar on decode pods requests the same. Step 2's acceptance checks that engine plus sidecars plus every DaemonSet's requests fit each instance type's allocatable CPU and memory.

### 6.6 `ServingProfile` and the qualification record
The contract consumers get for one lane. Its numbers start as the planning values below and are replaced by measured, qualified values (19). The reconciler refuses to render a profile marked `qualified: false` outside the dev sandbox namespace and campaign windows.

```yaml
apiVersion: inference.platform/v1alpha1
kind: ServingProfile
metadata: {name: general-small-long-l4}
spec:
  lane: long
  totalLimit: 262144          # tested total: rendered input + reserved generation; Q1 target
  inputLimit: 260096          # totalLimit − outputDefault
  outputLimit: 8192
  outputDefault: 2048         # max_tokens when omitted; reasoning tokens count inside max_tokens (8.5)
  reasoningBudget: 4096
  reasoningDefault: off       # set explicitly (F21)
  generationDefaults: {temperature: 0.7, top_p: 0.8}
  maxNumSeqs: 4               # scheduler slots; concurrency at maximum length is lower (19.2)
  chunkBudget: 2048           # fitted to the readiness budget (14.2), tuned in E3
  gpuMemoryUtilization: 0.90
  kvOffloadGiB: 28            # host-RAM KV tier (12.2, 7.8)
  podMemoryLimit: 52Gi        # with request = limit, so pinned memory is never above the request
  media: {imagesPerRequest: 4, maxPixelsPerImage: 1003520, videos: 0, audio: 0}
  apiFields: <reference to the allow-list in 8.8>
  classes: [long_context, long_context_cached]
  drainSeconds: 1800
  readinessProbeBudgetS: 20   # B, fixed before tuning (14.2)
  stallProbeBudgetS: 60
  interruptible: false        # long lanes never run on Spot
  qualified: false
```

All serving profiles in the PoC (planning values; E1 to E4 and E13 to E16 replace them):

| `servingRef` | Lane | `totalLimit` | `outputLimit` / `outputDefault` | `maxNumSeqs` | `chunkBudget` | `kvOffloadGiB` | Pod memory limit | Classes | `interruptible` |
|---|---|---|---|---|---|---|---|---|---|
| `general-small-standard-l4` | standard | 32,768 | 4,096 / 1,024 | 64 | 8,192 | 0 | 28Gi | interactive, coding, reasoning, multimodal | false |
| `general-small-long-l4` | long | 262,144 | 8,192 / 2,048 | 4 | 2,048 | 28 | 52Gi | long_context, long_context_cached | false |
| `general-large-standard-l4` | standard | 32,768 | 4,096 / 1,024 | 32 | 8,192 | 0 | 130Gi | interactive, coding, reasoning, multimodal | false |
| `general-large-long-l4` | long | 262,144 | 8,192 / 2,048 | 4 | 2,048 | 56 | 160Gi | long_context, long_context_cached | false |
| `general-large-pd-l4` | standard (disaggregated) | 32,768 | 4,096 / 1,024 | prefill 8, decode 32 | prefill 8,192 | 0 | 130Gi | interactive, coding | false |
| `general-small-pd-l4` | standard (disaggregated) | 32,768 | 4,096 / 1,024 | prefill 8, decode 64 | prefill 8,192 | 0 | 52Gi | interactive, coding | false |
| `general-moe-mn-l4` | standard (multi-node) | 32,768 | 4,096 / 1,024 | 16 | 4,096 | 0 | 130Gi per member | interactive | false |
| `conformance-standard-l4` | standard | 8,192 | 2,048 / 512 | 32 | 4,096 | 0 | 28Gi | interactive, coding | false |
| `conformance-lora-l4` | standard (LoRA) | 8,192 | 2,048 / 512 | 32 | 4,096 | 0 | 52Gi | interactive | false |
| `shared-small-l4` | standard (time-sliced); `gpuMemoryUtilization` 0.85 (13.2, planning residual 1 GiB) | 8,192 | 1,024 / 256 | 8 | 2,048 | 0 | 26Gi per slot | interactive (sheddable only until Q16 passes) | false |
| `conformance-drill-l4` | standard | 8,192 | 2,048 / 512 | 32 | 4,096 | 0 | 28Gi | none (drill only) | true |

The conformance model is text-only, so its profiles render no media flags. `shared-small-l4` serves both deployments of the slot group: `bringup` (0.8B) and `general-small-shared` (the `general-small` release on a shared slot, 13.1).

**Precedence when rendering** (later wins, and only for fields the earlier layer allows): artifact defaults → runtime profile → hardware profile → serving profile → deployment. Security settings (routes, auth, logging) and core limits (total, input, output, media) can't be overridden after the serving profile. There are no free-form extra arguments in API objects.

**Qualification record** (`qualification/<poolTuple>.yaml`, written by `task qualify`, signed by the CI job): the exact tuple (artifact, runtime, hardware, serving and deployment-topology digests), the first eligible build, test results, the benchmark distribution, the thresholds applied, the decision, and an expiry (90 days, or the next minor upgrade of any component in the tuple).

### 6.7 `ModelDeployment`
One pool: what runs, in which topology, at what size. Four examples cover the PoC's topologies.

```yaml
apiVersion: inference.platform/v1alpha1
kind: ModelDeployment
metadata: {name: general-small-standard}
spec:
  alias: general-small
  lane: standard
  artifact: qwen3.5-4b/r-2026-12-20-1
  servingProfile: general-small-standard-l4
  topology:
    type: single                     # single | disaggregated | multiNode
    roles:
      - name: engine
        runtimeProfile: vllm-0350
        hardwareProfile: l4-tp1
        replicas: {base: 2, burstMax: 2}
  placement: {zoneList: [az-a, az-b], capacityType: on-demand}   # zone IDs from Phase 0 (3.4)
  cache: {prefixCaching: true, kvEvents: true, offloadGiB: 0, scope: tenant}
  adapters: null
  sharing: {mode: dedicated}
  autoscalingPolicy: general-small-standard
status:                              # Mode B only; Mode A exposes the same facts on dashboards
  poolId: general-small-standard-a41f9c
  revision: a41f9c
  roles: [{name: engine, readyBase: 2, readyBurst: 0, desiredBurst: 0}]
  conditions: [{type: Ready, status: "True"}, {type: Qualified, status: "False", reason: CampaignPending}]
```

```yaml
# Disaggregated prefill and decode (11.2)
spec:
  alias: general-large-pd             # experimental pools get their own alias (5.5)
  lane: standard
  artifact: qwen3.5-27b/r-2026-12-20-1
  servingProfile: general-large-pd-l4
  topology:
    type: disaggregated
    roles:
      - {name: prefill, runtimeProfile: vllm-0350, hardwareProfile: l4-tp4, replicas: {base: 1, burstMax: 1}}
      - {name: decode,  runtimeProfile: vllm-0350, hardwareProfile: l4-tp4, replicas: {base: 1, burstMax: 1}}
    disaggregation:
      connector: nixl                # from RuntimeProfile.capabilities.kvConnectors.pdTransfer
      decider: {minUncachedTokens: 2048}   # below this, decode runs the prefill itself (11.2)
      ratio: {prefillPerDecode: {min: 0.5, max: 2}}
  placement: {zoneList: [az-a], capacityType: on-demand}   # prefill and decode in one AZ: KV crosses the network
```

```yaml
# Multi-node instance (11.4)
spec:
  alias: general-moe
  lane: standard
  artifact: qwen3.5-35b-a3b/r-2026-12-20-1
  servingProfile: general-moe-mn-l4
  topology:
    type: multiNode
    nodesPerInstance: 2
    pp: 2                            # pipeline stages across nodes; TP=4 inside each node
    roles:
      - {name: leader, runtimeProfile: vllm-0350, hardwareProfile: l4-tp4}
      - {name: worker, runtimeProfile: vllm-0350, hardwareProfile: l4-tp4}
    instances: {base: 1, burstMax: 0}
    gang: {timeoutSeconds: 900, recovery: recreate-instance}
  placement: {zoneList: [az-a], capacityType: on-demand}   # every member in the leader's AZ
```

```yaml
# Shared GPU pool with sleep and wake (13.3); Mode B only. C0's bring-up is a separate `bringup` deployment on `l4-tp1` in the sandbox.
spec:
  alias: bringup
  lane: standard
  artifact: qwen3.5-0.8b/r-2026-12-20-1
  servingProfile: shared-small-l4
  topology:
    type: single
    roles: [{name: engine, runtimeProfile: vllm-0350, hardwareProfile: l4-tp1-shared, replicas: {base: 1, burstMax: 0}}]
  sharing:
    mode: time-sliced
    slotGroup: shared-l4-a           # deployments in one slot group share GPUs; at most one is awake per GPU
    idleSleepAfterSeconds: 300
    maxWaitForGpuSeconds: 2         # how long a wake waits for the other model to go idle (13.3)
    sleepLevel: 1
```

### 6.8 `ModelRoute`
One alias, as consumers see it.

```yaml
apiVersion: inference.platform/v1alpha1
kind: ModelRoute
metadata: {name: general-small}
spec:
  alias: general-small
  lanes:                             # admission picks the cheapest lane that fits (8.6)
    - {lane: standard, deployments: {stable: general-small-standard}}
    - {lane: long,     deployments: {stable: general-small-long}}
  releases:                          # canary state per lane (15.8); weights change only by merge request
    standard: {candidate: null, candidateWeightPercent: 0, sticky: session}
  adapters: null                     # or an AdapterSet name: its adapter aliases become callable names (10.3)
  capabilities: {reasoning: true, tools: true, images: true, structuredOutput: true}   # advertised only where qualified
  fallback: none                     # no silent fallback to another alias
status:
  advertised: {lanes: [standard, long], maxTotalTokens: 262144}
```

The ingress publishes a capability document per alias (`GET /v1/aliases/<alias>/capabilities`) generated from qualified profiles. `/v1/models` lists only the aliases and adapter aliases the caller's `TenantPolicy` entitles.

### 6.9 `AdapterSet`
```yaml
apiVersion: inference.platform/v1alpha1
kind: AdapterSet
metadata: {name: conformance-adapters}
spec:
  baseArtifact: conformance-model/r-2026-12-20-1
  deployments: [conformance-lora]
  adapters:
    - {alias: sql-assistant,     artifact: adapter-sql/r-2026-12-20-1}
    - {alias: support-summary,   artifact: adapter-summary/r-2026-12-20-1}
    - {alias: code-review,       artifact: adapter-code/r-2026-12-20-1}
  limits: {maxLoras: 4, maxCpuLoras: 16, maxRank: 16}    # per pod; maxRank = largest rank in the set (10.5)
  loading:
    mode: onDemand                   # onDemand (A and B) | preload (B)
    preload: {replicasPerAdapter: 1} # B: how many pods keep each popular adapter resident
```

### 6.10 `AutoscalingPolicy`
```yaml
apiVersion: inference.platform/v1alpha1
kind: AutoscalingPolicy
metadata: {name: general-large-pd}
spec:
  deployment: general-large-pd
  roles:
    decode:
      signal: requests               # requests | tokens (prefill-heavy roles use tokens, 9.5)
      cStar: 16                      # per-pod sustainable concurrency at SLO, from E1 or E5
      fast: {queueAgeSeconds: 2, cStarFactor: 0.7}   # while the oldest queued request is older than this, scale as if C* were 30% lower
      behaviour: {upStabilisationSeconds: 0, upPodsPer60s: 2, downStabilisationSeconds: 900, downPodsPer300s: 1}
    prefill:
      signal: tokens
      tokensPerPod: 65536            # sustainable queued prefill tokens per pod, from E14
      ratioToDecode: {min: 0.5, max: 2}
  schedule: []                       # cron floors for planned campaign runs
  scaleToZero: {enabled: false}      # true only for profiles that accept cold or wake latency (13)
```

### 6.11 `TenantPolicy`
```yaml
apiVersion: inference.platform/v1alpha1
kind: TenantPolicy
metadata: {name: tenant-synthetic-a}
spec:
  tenant: synthetic-a                # as forwarded by the company gateway (8.2)
  entitlements:
    aliases: [general-small, general-large]
    adapters: [sql-assistant]
    classes: [interactive, coding, long_context_cached]
    defaultClass: interactive
  priority: {default: standard, allowed: [standard, sheddable]}
  quotas:                            # enforced by the ingress (8.3)
    requestsPerMinute: 600
    inputTokensPerMinute: 2000000
    outputTokensPerMinute: 200000
    concurrentRequests: 64
  fairness: {weight: 1}
  cacheScope: tenant                 # tenant | application | dataDomain (12.5)
  content: {guardrailProfile: default, piiRedaction: true}
```

### 6.12 Metric normalisation
The chart renders Prometheus recording rules from each runtime profile's `metrics` block:
```
platform:engine_waiting:sum{pool,role}         platform:engine_running:sum{pool,role}
platform:engine_kv_usage_ratio:max{pool,role}  platform:engine_preemptions:rate5m{pool,role}
platform:engine_prompt_tokens:rate1m{pool,role} platform:engine_generation_tokens:rate1m{pool,role}
platform:prefix_hit_token_ratio:rate5m{pool}   platform:lora_active:max{pool}
```
Dashboards, alerts and analysis use `platform:*` series only. Every mapping states unit, numerator, denominator and missing-value semantics: a missing source series makes the platform series **absent**, never zero (9.5).

### 6.13 Implementation modes and the platform operator
Both modes read the same schemas. `platform-api/schemas/` holds one JSON Schema per kind; Mode B generates the CRD's OpenAPI schema from the same file, plus CEL validation rules for cross-field checks. Moving from Mode A to Mode B changes no API object.

| Capability | Mode A (no custom CRDs) | Mode B (CRDs + operator) |
|---|---|---|
| Validation | CI: JSON Schema plus a cross-reference check (every reference resolves; eligibility holds) | The same in CI, plus API-server admission (OpenAPI and CEL) |
| Rendering | Argo CD ApplicationSet over `platform-api/`; the model-server chart renders native objects | The operator renders the same chart version and applies the result, so outputs are identical |
| Status | Argo CD health plus dashboards | `status` and conditions on every object |
| Core serving, lanes, canaries, autoscaling | Full | Full |
| LoRA | Static adapters plus on-demand loading per pod | Adds demand-driven preload and unload (10.4) |
| Prefill/decode | Full | Full |
| Multi-node recovery | StatefulSet start barrier (7.11) | Recreate the whole instance on any member failure (7.11) |
| Model sharing (sleep and wake) | Not available: shared pools fall back to scale-to-zero (13.5) | Full (13.3) |
| Warmup | Scheduled warmup Jobs (13.4) | Demand-driven warmup |

**The operator (Mode B):**
- Python on `kopf`, one Deployment with **1 replica in standalone mode** (`kopf run --standalone`), in `inference-system`. kopf coordinates multiple replicas through its own peering CRDs, which would widen the approval in 3.10, so the PoC runs one replica; the Deployment restarts it and `OperatorDown` alerts. It is the only custom controller (0.3).
- **Reconcilers:** one per kind. Each renders child objects from the pinned chart and applies them with server-side apply under its own field manager; Argo CD ignores fields the operator owns and nothing else.
- **Dynamic loops:** sleep and wake (13.3), adapter placement (10.4), instance recovery (7.11), warmup (13.4). They act only through Kubernetes objects and the management listener (F26).
- **RBAC:** read and write on `inference.platform` kinds and their child kinds in `inference` only; `get`, `list`, `watch` on pods and `patch` on `pods/status` (the readiness gate, 13.3); read and write on `coordination.k8s.io` Leases in `inference` (GPU leases); `create` on events; `create` on `pods/eviction`; no Secrets beyond its own mTLS client certificate; no cluster-wide write except its CRDs' status.
- **Failure:** if the operator is down, serving continues unchanged. Sleeping models stay asleep (requests to them are shed with 503 `capacity_exhausted` after their queue wait), adapters stay as loaded, and recovery pauses. `OperatorDown` alerts after 2 minutes (18.5).

---

## 7. Workload model and placement

### 7.1 Instances, roles and pods
- A **pool** (one `ModelDeployment`, one `poolId`) serves one alias lane at one revision.
- An **instance** is the smallest unit that can serve a request end to end. A pool has base and burst instances.
- An instance is made of **roles**. Each role runs one or more **pods**. Tensor parallelism stays inside a pod; pipeline stages and prefill/decode split across pods.
- A request is served by exactly one instance, except in a disaggregated pool, where the EPP pairs one prefill pod with one decode pod per request (11.2).

### 7.2 Topologies
| Topology | Roles | Instance | Routable endpoints | Scales by | Used in the PoC |
|---|---|---|---|---|---|
| `single` | `engine` | One pod | Every engine pod | Pods | All core lanes; LoRA; shared pools |
| `disaggregated` | `prefill`, `decode` | Logical: any prefill pod with any decode pod, paired per request | Decode pods (the EPP names the prefill pod) | Each role independently, within ratio bounds | `general-large` and `general-small` P/D pools (11.2) |
| `multiNode` | `leader`, `worker` | `nodesPerInstance` pods, one per node, placed and recovered together | Leader pods only | Whole instances | `general-moe` (11.4) |

### 7.3 Materialisation and gang placement
| Topology | Native objects per pool |
|---|---|
| `single` | One Deployment per capacity role (`<poolId>-base`, `<poolId>-burst`); one InferencePool selecting `pool` |
| `disaggregated` | One Deployment per role and capacity role (`<poolId>-prefill-base`, `-prefill-burst`, `-decode-base`, `-decode-burst`); one InferencePool selecting `pool` with both roles, because llm-d's EPP pairs prefill and decode inside one pool; decode pods add llm-d's routing sidecar |
| `multiNode` | One StatefulSet per instance (`<poolId>-i<k>`, replicas = `nodesPerInstance`, `podManagementPolicy: Parallel`) and its headless Service. Pod index 0 is the leader. Rank comes from the `apps.kubernetes.io/pod-index` label through the downward API; the leader address is `<poolId>-i<k>-0.<service>`. The InferencePool selects `pool` plus `apps.kubernetes.io/pod-index: "0"`, so workers are never endpoints. |

**Placement of a multi-pod instance is all or nothing, in one AZ, on one instance type.** In order of preference (decided in Phase 0, 3.11):
1. **Native gang scheduling.** The reconciler creates a PodGroup per instance with `minCount = nodesPerInstance` and points each member at it (field names verified against the served `scheduling.k8s.io/v1beta1` API). The scheduler binds no member until all fit.
2. **Operator barrier (Mode B).** The operator creates the instance and watches it. If every member isn't Ready within `gang.timeoutSeconds` (900 s, replaced by 1.5 × the measured p99 instance start from E14), it deletes the whole instance, records an `InstanceIncomplete` event and retries with exponential backoff (1, 2, 4, then 8 minutes).
3. **Start barrier (Mode A).** The runtime's distributed start waits for all ranks with a bounded timeout (verify the setting for the pinned runtime). The leader isn't Ready until the world is complete; an incomplete world makes the process exit and restart. Partial placements hold nodes until the timeout, which `InstanceIncomplete` alerts on (18.5).

In every case, instance `k` is pinned to one zone by required node affinity (`topology.kubernetes.io/zone` = entry `k mod len(zoneList)` of the deployment's `placement.zoneList`), because cross-AZ links would carry every pipeline step. The same rule renders required zone affinity for every role of a disaggregated pool, and spread constraints over the listed zones for `single` pools.

### 7.4 Base and burst
- **Base pods** use required node affinity: `karpenter.sh/capacity-type In [on-demand, reserved]`, the role's `gpu-class`, `accelerator` and `gpu-sharing`, and for `highmem` profiles `karpenter.k8s.aws/instance-memory Gt 60000`. Base placement is a hard requirement, not a NodePool weight preference.
- **Base spread:** for `single` and `disaggregated` roles, `topologySpreadConstraints` on `topology.kubernetes.io/zone` (maxSkew 1, `whenUnsatisfiable: DoNotSchedule`, `minDomains: 2`) and on hostname, except where the deployment pins one zone (P/D and multi-node, 11). PDB per role: `minAvailable: base − 1` (no PDB when base is 1).
- **Burst pods** use the same pod template as base pods of the same role, with `capacity-role=burst`, on on-demand capacity in dev.
- Base and burst are separate workloads with separate immutable selectors. Only burst workloads have autoscalers. Two autoscalers never act on the same demand.
- Argo CD ignores `spec.replicas` only on burst workloads: one `ignoreDifferences` entry per burst workload name, generated from the API objects, with the `RespectIgnoreDifferences=true` sync option.

### 7.5 NodePools (`platform/nodepools/`)
| NodePool | Requirements | Capacity type | `limits.cpu` | Used by |
|---|---|---|---|---|
| `gpu-1x-l4-od` | g6.2xlarge, g6.4xlarge | `on-demand`, `reserved` | 160 | 1x L4 core, LoRA, P/D (small) and conformance pools |
| `gpu-1x-a10g-od` | g5.2xlarge | `on-demand`, `reserved` | 16 | A10G comparison (E12) |
| `gpu-4x-l4-od` | g6.12xlarge | `on-demand`, `reserved` | 432 | 4x L4 core, burst, candidate, P/D (large) and multi-node pools |
| `gpu-4x-a10g-od` | g5.12xlarge | `on-demand`, `reserved` | 48 | A10G comparison (E12) |
| `gpu-1x-l4-spot` | g6.2xlarge | `spot` | 16 | The Spot interruption drill pool only |
| `shared-l4` (**managed node group**, not a NodePool) | g6.4xlarge, fixed size 2 (0 when parked); device-plugin time-slicing, 2 slots per GPU; label `inference.platform/slot-group: shared-l4-a`; taint as GPU NodePools | `on-demand` | 32 (2 nodes) | Shared pools (13) |
| `loadgen` | Compute-optimised CPU instances | `on-demand` | 64 | Load generator and probes (not G-family quota) |

- **Why shared capacity is a node group:** Karpenter sizes nodes from pod requests and sees one `nvidia.com/gpu` per g6.4xlarge, so it can't plan time-sliced slots, and nothing would co-locate two models on one GPU. A fixed managed node group (CloudFormation, desired size set by the campaign merge request) gives exactly two shared GPUs.
- **G-family quota guard:** on-demand NodePool limits (656) plus the `shared-l4` node group (32) sum to 688 vCPUs of the 760 quota; the Spot pool's 16 is within the 64 Spot quota. Karpenter counts in-flight and replacement nodes against `limits`, so as long as Phase 0 confirms no other workload uses G-family quota (or the limits are reduced by that usage, 3.4), quota never refuses a launch. Raising any limit is an escalation (2.4).
- All GPU NodePools: taint `nvidia.com/gpu=true:NoSchedule`; `consolidationPolicy: WhenEmpty`, `consolidateAfter: 10m`; disruption `budgets: [{nodes: "1"}]`; `expireAfter: 168h`; `terminationGracePeriod: 2100s` (above the longest pod grace period, 14.4).
- Each NodePool covers one GPU family and one sharing mode, so its static labels are correct: `inference.platform/gpu-class`, `inference.platform/accelerator` and `inference.platform/gpu-sharing`. Pods never select a NodePool by name.
- EC2NodeClass: Bottlerocket NVIDIA alias or approved AMI; the TOML from 1.4 (with time-slicing only on the shared class); `instanceStorePolicy: RAID0` (verified for Bottlerocket in Phase 0, otherwise a 300 GiB `/dev/xvdb`); IMDSv2 with hop limit 1; encrypted volumes; company tags; `instanceProfile` from CloudFormation if the IAM API isn't reachable in the VPC (3.1).

### 7.6 Quota plan (dev, vCPUs of G-family on-demand quota)
| Pool | Hardware profile | Instance | Count (base / burst max) | vCPU at max |
|---|---|---|---|---|
| `general-small` standard | `l4-tp1` | g6.2xlarge | 2 / 2 | 32 |
| `general-small` long | `l4-tp1-highmem` | g6.4xlarge | 2 / 2 | 64 |
| `general-large` standard | `l4-tp4` | g6.12xlarge | 2 / 2 | 192 |
| `general-large` long | `l4-tp4` | g6.12xlarge | 2 / 0 | 96 |
| `general-large` candidate revision (canary) | `l4-tp4` | g6.12xlarge | 2 / 0 | 96 |
| Runtime conformance (vLLM, SGLang, TensorRT-LLM, extended) | `l4-tp1` | g6.2xlarge | 4 / 0 | 32 |
| A10G comparison | `a10g-tp4`, `a10g-tp1` | g5.12xlarge, g5.2xlarge | 1 each | 56 |
| `conformance-lora` | `l4-tp1-highmem` | g6.4xlarge | 2 / 0 | 32 |
| Shared slot group `shared-l4-a` (managed node group) | `l4-tp1-shared` | g6.4xlarge | 2 nodes | 32 |
| Lever pools (C4): `general-large-fp8`, `general-large-mtp` | `l4-tp4` | g6.12xlarge | 1 each | 96 |
| Lever pool (C4): `general-small-fp8kv` (long profile, FP8 KV) | `l4-tp1-highmem` | g6.4xlarge | 1 | 16 |
| `general-small` P/D (1 prefill, 1 decode) | `l4-tp1-highmem` | g6.4xlarge | 2 / 0 | 32 |
| `general-large` P/D (1 prefill, 1 decode) | `l4-tp4` | g6.12xlarge | 2 / 0 | 96 |
| `general-moe` multi-node (1 instance of 2 nodes) | `l4-tp4` | g6.12xlarge | 2 / 0 | 96 |

- **Steady state** (all core base pools, nothing else): 240 vCPU.
- Campaigns (19.1) are sequenced so that **no window exceeds 384 vCPU**. The NodePool limits (688 in total) are the hard cap; the campaign plan is what keeps windows well under them.
- `general-large` long has no burst in the PoC.

### 7.7 Spot
Spot capacity serves only pools whose serving profile sets `interruptible: true`. In the PoC, only the Spot drill pool sets it: the `conformance-drill` alias with `conformance-drill-l4`, one replica on g6.2xlarge, used by E7's interruption drill. No SLO-bearing lane runs on Spot. The report states the production Spot policy.

### 7.8 Host memory: KV offload and sleep backups
Host-RAM KV offload is total across tensor-parallel ranks, and memory-only (F17). Planning values come from the published configs (1.5); E2 and E15 replace them with measured RSS and hit behaviour.

| | `general-small` long (g6.4xlarge, 64 GiB) | `general-large` long (g6.12xlarge, 192 GiB) |
|---|---|---|
| Full-attention KV per token | 32 KiB | 64 KiB (16 KiB per rank) |
| One 35,000-token prefix | 1.07 GiB | 2.14 GiB |
| 20 such prefixes (raw KV) | 21.4 GiB | 42.7 GiB |
| Linear-attention state checkpoints, 20 prefixes, FP32 (one per prefix) | 0.9 GiB | 2.8 GiB |
| Planning offload (raw + 20% fragmentation margin, rounded up) | **28 GiB** | **56 GiB** |
| Pod memory limit (offload + measured engine RSS + shm + margin), request = limit | 52 GiB, replaced after E2 | 160 GiB, replaced after E2 |

- Twenty prefixes per replica is a test assumption. Production sizing uses the distinct-prefix count and reuse distance observed in the ingress's metadata (E2).
- A host-RAM hit and a GPU-resident hit have different latency. Q2 is judged on GPU-resident hits; host restores are reported separately (Q15).
- **Sleep backups.** A level-1 sleeping engine keeps its weights in host RAM: about 8.4 GiB for `general-small`, about 1.6 GiB for `bringup`. Each shared slot's memory request equals its limit and includes its backup, so a model going to sleep never pushes the node above allocatable host memory.

### 7.9 Parking and campaign windows
- Outside an approved campaign window (19.1), `environments/dev/parked.yaml` sets every base workload to 0, sets the `shared-l4` node group's desired size to 0 (a CloudFormation parameter), and annotates every ScaledObject with `autoscaling.keda.sh/paused-replicas: "0"`, which holds burst workloads at 0 whatever the triggers, cron floor or fallback say. In Mode B the operator also suspends its dynamic loops. Karpenter then removes the GPU nodes.
- A scheduled pipeline reports any GPU node running outside a window, and any campaign whose GPU hours exceed its plan by 20%.

### 7.10 Zone-loss gate (per lane)
- With 2 base instances in 2 zones, losing a zone leaves 1. The **protected envelope** of a lane is the arrival rate that the surviving base instances serve at their class objectives (measured in E7), plus burst capacity that becomes ready within the protected class's first-token deadline. That last term is normally zero: reactive scaling can't recover a deadline that has already passed.
- P/D and multi-node pools are pinned to one zone in the PoC (11), so they have no zone-loss protection here. The report states what production needs: one complete instance per zone, at minimum.

### 7.11 Recovery and updates
| Topology | A pod fails | A node is drained | An update |
|---|---|---|---|
| `single` | Kubelet restarts it; the EPP stops picking it while NotReady | Pod drains (14.4) and is rescheduled | New revision, new pool, canary (15.7) |
| `disaggregated` | Prefill pod: the EPP stops naming it; decode pods run prefill themselves while no prefill pod is ready (11.2). Decode pod: as `single` | Each role drains independently | New revision, new pool, canary |
| `multiNode` | The whole instance is recreated: native gang or the operator deletes every member (Mode B); in Mode A every rank must exit on its collective timeout (11.4) so the kubelet restarts it; a StatefulSet never restarts a healthy member, so Mode A multi-node is eligible only if that timeout is qualified in E14 | The instance drains as a unit: the leader stops taking new requests, streams finish, then all members stop | New revision, new pool, canary |

---

## 8. Request pipeline (inside the boundary)

### 8.1 Stages
| # | Stage | Runs in | Does | Rejects with |
|---|---|---|---|---|
| 1 | Receive | Ingress listener | TLS; verify the company gateway's client certificate; global body cap (64 MiB), header and connection limits | 403 (wrong peer), 413 |
| 2 | Identity | Admission plugin | Verify the identity the company gateway forwarded; load the caller's `TenantPolicy` (8.2) | 401, 403 `not_entitled` |
| 3 | Tenant policy | Admission plugin and ingress rate limits | Entitlement for alias, adapter and class; quotas; concurrency; priority and fairness ID (8.3) | 403 `not_entitled`, 429 `quota_exceeded` |
| 4 | Content | Admission plugin, calling the company guardrail and PII components | Input guardrails; PII redaction with deterministic placeholders (8.4) | 400 `content_blocked` |
| 5 | Sizing | Admission plugin (renderer for large requests) | Rendered input tokens and reserved generation (8.5) | 400 `context_length_exceeded` |
| 6 | Route resolution | Admission plugin | Alias or adapter alias → `ModelRoute` → lane → release → InferencePool; field allow-list; cache salt; served-name rewrite (8.6 to 8.8) | 400 `unsupported_parameter`, `unsupported_modality`; 404 `unknown_model` |
| 7 | Scheduling | EPP of the chosen pool | Flow control by priority and fairness; filter, score and pick; prefill pairing (9) | 503 `capacity_exhausted` |
| 8 | Forward | Ingress → pod sidecar | mTLS to the picked pod; timeouts; circuit breaker; one retry owner (8.9) | 502 `upstream_error`, 504 `first_token_timeout` |
| 9 | Response | Ingress and admission plugin | Streaming; output guardrails; PII rehydration; token metering; outcome event (8.10) | Terminal SSE event (`stream_interrupted`, `content_blocked`) |

Stages 2 to 6 run in one ext_proc call on the request headers and body. Stage 9 runs on the response stream.

### 8.2 Identity from the company gateway
- The ingress accepts connections only from the company gateway's certificate identity (SAN-checked).
- The company gateway forwards the caller's identity in the form Phase 0 records (3.6). The admission plugin verifies it: a signed token's signature, issuer, audience and expiry against the company's published keys; or, for header-based identity, only when the connection's peer is the company gateway. Identity headers arriving any other way are stripped.
- Tenant, application and entitlements come from the matching `TenantPolicy`. A caller with no policy is rejected with 403 `not_entitled`.
- **Dev-only test identity (F15):** in campaign windows only, the ingress also accepts the load generator's test client certificate, and the admission plugin maps it to synthetic tenants. It is used only when the company gateway can't be reached from `bench` (3.6), and every result records which path it used (17.1).

### 8.3 Tenant policy, quotas and fairness
- **Entitlement:** the alias (or adapter alias), the requested class and the requested priority must be in the tenant's `TenantPolicy`. Missing or invalid values use the policy's defaults, never the highest priority.
- **Quotas:**
  - **requests per minute:** ingress global rate limit (counters in ElastiCache, or per replica, 2.3), charged at admission;
  - **input and output tokens per minute:** charged **at completion** from the response's `usage` (or the admission plugin's own count when it is missing), using the ingress's native token rate limiting. A request is admitted only while the tenant's token budget isn't already exhausted. One window can overrun by at most `concurrentRequests × (lane totalLimit)`, which the concurrency limit bounds. Charging at admission isn't used, because the rate-limit service can't refund and the sizing bound (8.5) overstates most requests several times;
  - **concurrent requests:** an in-process counter per tenant in each admission plugin replica, set to `ceil(concurrentRequests ÷ admission replicas)` and decremented when the stream ends or is cancelled. Uneven spreading across replicas can reject slightly early; that loss is accepted for the PoC and recorded in ADR 0003.
- **Fairness and priority:** the admission plugin sets the EPP's objective header from the tenant's priority and the fairness ID from the tenant (header names verified against the pinned EPP), so flow control shares each band fairly between tenants (9.3).

### 8.4 Content: guardrails and PII
- The admission plugin calls the company's approved guardrail component with the tenant's `guardrailProfile`. A blocked input returns 400 `content_blocked`.
- PII redaction replaces values with placeholders keyed by an HMAC over the value with a per-tenant-scope key, so the same value yields the same placeholder within a cache scope. That keeps cached prefixes stable (12.8). The rehydration map is held in the plugin's memory for the life of the request only, and never logged.
- **Fail closed:** if the guardrail or PII component is unavailable, requests for tenants whose policy requires it are rejected with 503 `capacity_exhausted` and counted separately (18.1).

### 8.5 Sizing: conservative bound first, exact count when it matters
- **Upper bound (no tokenizer, every request):** `bound = utf8_bytes(all text fields, including system prompt, history, tool schemas and tool results) + templateOverheadPerMessage × messages + templateOverheadFixed + Σ imageTokenBound(width, height) + max_tokens`. For byte-level BPE tokenizers, text tokens can't exceed UTF-8 bytes. `templateOverhead*` and `imageTokenBound` come from the artifact's template and processor, and E9's parity test proves the bound holds for each artifact (including SentencePiece tokenizers, where it must be validated, not assumed).
- **Reasoning tokens count inside `max_tokens`** (vLLM's semantics; E9 verifies each runtime), so `reasoningBudget ≤ max_tokens ≤ outputLimit`.
- **Exact count (only when `bound` exceeds the standard lane's total limit):** the admission plugin calls the **renderer** for that artifact, which applies the pinned tokenizer, chat template and processor (same file digests as the engine) and returns token counts only. Candidate renderer: the pinned vLLM's tokenizer or render endpoint running on CPU (verify which the pinned version offers). It never logs or returns the rendered text.
- **Why two stages:** most requests are far below 32k, so they never pay for tokenization. Requests near the boundary get an exact count, costing tens of milliseconds against seconds of prefill. E5 measures the renderer's p99 latency.
- **Renderer unavailable:** route by `bound` (over-routing to the long lane is allowed and counted in `platform_admission_overroute_total`). If `bound` exceeds the long lane's limit and no exact count is possible, return 503 with `Retry-After`.

### 8.6 Route resolution and lane selection
1. **Model name.** The request's `model` is an alias or an adapter alias (10.3). Anything else returns 404 `unknown_model`.
2. **Lane.** The cheapest lane in the alias's `ModelRoute` where input tokens + `max_tokens` ≤ the lane's `totalLimit`, and input, output and media each stay within their own limits. A 262,144-token prompt leaves no answer budget, so it is rejected with `context_length_exceeded`.
3. **Release.** Stable or candidate, by consistent hash of the session key against the lane's candidate weight (15.9).
4. **Pool.** The release's `ModelDeployment` gives the `poolId`. The plugin sets `x-platform-pool: <poolId>` and asks the ingress to clear its route cache (ext_proc `clear_route_cache`), so route matching happens after admission. Each HTTPRoute rule matches that header and targets the pool's InferencePool. Filter order: the admission plugin first, then the AI Gateway's own processing, then the pool's EPP (verify the order is configurable in the pinned ingress, 3.6).
5. **Rewrites.** `model` becomes the pool's served name (or the adapter's served name). Client-supplied control fields are stripped: routing headers, `x-platform-*` including `x-platform-pool` (except `x-platform-release` from the test identity, 15.8), flow-control headers, fairness IDs, `cache_salt`, media UUIDs or IDs, any field outside the allow-list (8.8). The plugin sets the cache salt (12.5), the objective and fairness headers (8.3) and the deadline.
- `n` must be 1 unless the profile allows more; quotas count `n × max_tokens`.
- Conflicting or unsupported parameters are rejected, never ignored.
- The engine enforces the final limit as well. An admission that the engine rejects is a bug: the test suite treats it as a failure.

### 8.7 Service classes and priorities
The admission plugin sets these independently, from the `TenantPolicy` and the request: **priority** (`critical`, `standard`, `sheddable`), **workload class** (18.3), **modality**, **reasoning mode** and **cache expectation**.

**Prefill-ahead** requests (an app sends a stable long prefix once with `max_tokens: 1`) run at `sheddable` priority, are rate-limited to one per prefix per tenant per 5 minutes (key = HMAC(scopeKey, prefix token digest), TTL 300 s, in ElastiCache with backups and snapshots disabled, or in admission plugin memory without it; ADR 0003), and are recorded as class `prefill_ahead`, which no customer SLO counts (18.3).

### 8.8 Allowed request surface
- Paths: `POST /v1/chat/completions`, `POST /v1/completions` (only aliases with a qualified raw-completion profile), `GET /v1/models`, `GET /v1/aliases/<alias>/capabilities`. Everything else returns 404 at the ingress.
- Fields: an allow-list per path in `ingress/admission/fields.yaml`, with bounds: `logprobs` off unless the profile allows up to 5; `top_logprobs` ≤ 5; `n` = 1; JSON Schema ≤ 64 KiB and within the supported subset; tools ≤ 64; stop sequences ≤ 4. Rejected: `prompt_embeds` and raw embeddings, template overrides (`chat_template`, `chat_template_kwargs` other than the profile's reasoning control), `store`, `background`, `previous_response_id`, any server-side continuation (F25).
- After the lane is chosen, the lane's own body cap applies: 16 MiB for standard lanes, 64 MiB for long lanes (the global cap). Both ext_proc filters (admission plugin and EPP) run with buffered request bodies and a buffer limit equal to the lane cap (Envoy's default of 1 MiB would reject long prompts; verify the setting names for the pinned ingress), and streamed response bodies.
- Images: inline data URLs only in the PoC (no remote fetch). Encoded bytes per image ≤ lane cap ÷ `imagesPerRequest` ÷ 1.34 (base64 overhead): 2.9 MiB on standard lanes and 11.9 MiB on long lanes with 4 images, pixels ≤ the profile's `maxPixelsPerImage`, formats PNG, JPEG and WebP, no animation; at most 8 image decodes in flight per admission plugin replica. Video and audio are rejected unless a profile qualifies them.

### 8.9 Forwarding chain
- **Ingress → pod sidecar:** mTLS on the sidecar's generation listener (8443). The EPP picks pod IPs, so pod certificates carry pool-level names, not pod names: one cert-manager `Certificate` per pool and role, issued to a Secret mounted by that role's pods, with SAN `<role>.<poolId>.inference.platform.internal`. The ingress checks the SAN suffix `.inference.platform.internal` (per-pool matching only if the pinned ingress can match a SAN per backend; verify), and NetworkPolicy limits which pods can be reached. Sidecars check the ingress's SAN.
- **Sidecar → engine:** loopback (`127.0.0.1:8001`). On decode pods of a disaggregated pool, the sidecar passes to llm-d's routing sidecar, which runs the prefill on the named prefill pod, then hands the KV transfer parameters to its local engine (11.2).
- **Retries:** the ingress is the only retry owner. It retries once, only before response commitment, only on a connection failure or a 503 from a draining pod, within a retry budget of 10% of active requests. Load-generator and SDK retries are disabled in tests.
- **Timeouts** come from one table (14.4).

### 8.10 Response handling and outcome
- Responses stream back through the ingress. The admission plugin runs output guardrails on the stream in the windows the company guardrail component supports; a blocked output ends the stream with a terminal `content_blocked` event.
- PII placeholders are rehydrated in the stream, then the rehydration map is discarded.
- Tokens are metered from the final usage chunk, or counted by the plugin when it is missing. Interrupted streams are never counted as successful.
- The **outcome event** (18.2) is recorded for every request.

### 8.11 Error contract
| Condition | Status | `error.code` |
|---|---|---|
| Peer isn't the company gateway | none | TLS handshake failure, no HTTP response |
| Identity missing, invalid or expired | 401 | `unauthenticated` |
| Too large for every qualified lane | 400 | `context_length_exceeded` |
| Field not allowed or out of bounds | 400 | `unsupported_parameter` |
| Modality not qualified for the alias | 400 | `unsupported_modality` |
| Input blocked by guardrails | 400 | `content_blocked` |
| Unknown alias or adapter alias | 404 | `unknown_model` |
| Not entitled to alias, adapter or class | 403 | `not_entitled` |
| Tenant quota exceeded | 429 + `Retry-After` | `quota_exceeded` |
| Pool saturated (flow control rejected or queue deadline passed), guardrail component down, or the ingress hard cap reached with the EPP unavailable | 503 + `Retry-After` | `capacity_exhausted` |
| Upstream failure before response commitment | 502 | `upstream_error` |
| Deadline exceeded before first token | 504 | `first_token_timeout` |
| Stream interrupted after response commitment | terminal SSE `error` event with `code: stream_interrupted` (or `content_blocked`); never a replacement status | |

**Boundary tests** (`tests/admission/`, run against every profile): totals of limit − 1, limit and limit + 1 for each lane (32,767 / 32,768 / 32,769 and 262,143 / 262,144 / 262,145), each with Unicode-heavy text, large tool schemas, multi-image input, omitted `max_tokens`, raw completions, and a reasoning-plus-tools turn. Expected outcome per case is exact: admitted to a named lane, or a named error code.

---

## 9. Scheduling, flow control and scaling

### 9.1 Endpoint picker (EPP)
- **Component:** the llm-d router's EPP in **gateway mode** (EPP only; no standalone proxy). One EPP Deployment per InferencePool, 2 replicas, active-passive with leader election (the default). Non-leader replicas keep their datastores populated so failover doesn't start cold (verify for the pinned version).
- **Config:** start from the pinned chart's bundled EndpointPickerConfig. Take `apiVersion` and `kind` from that bundled file, not from this document. The reconciler renders one config per pool from the pool's topology and features (9.2); plugin type names below are the llm-d names to verify against the pinned version (3.12).
- **Runtime metrics:** each EPP is configured for its pool's runtime through the runtime profile's `eppModelServerRuntime` (the Gateway API Inference Extension supports vLLM, SGLang and TensorRT-LLM metric sets; verify the flag or annotation for the pinned version).
- **Failure mode:** `failureMode: FailOpen` on every InferencePool, valid because the ingress proxy and the EPP fail independently (5.1). On a disaggregated pool the fallback may pick either role: a decode pod runs the prefill itself (11.2), and a prefill pod refuses the ingress at TLS (12.9), so the ingress retries once on another endpoint. E6 measures the share of failed fail-open requests on P/D pools; if it is above 1%, P/D pools switch to `FailClose` with the 9.4 caps. Phase 0 verifies the pinned ingress implements `failureMode` (3.6). If it doesn't, use `FailClose` and rely on the hard caps in 9.4 to return 503 quickly; record the finding.
- **Outlier detection:** eject endpoints only on connection-level failures (resets, refused connections). Never on HTTP 503, because draining engines legitimately return it and saturation is handled by flow control.

### 9.2 Scheduling profiles per pool type
| Pool type | Filters | Scorers (starting weights) | Picker | Notes |
|---|---|---|---|---|
| `single`, standard lane | Ready, not draining | Prefix cache (approximate) 2, KV utilisation 2, queue 2 | Max score | |
| `single`, long lane | Ready, not draining | Prefix cache 4, KV utilisation 2, queue 2 | Max score | Prefix weight higher because a miss costs seconds (19.2, P6) |
| With KV events (12.3) | as above | **Precise** prefix cache (KV-event index) replaces approximate, same weight | Max score | Only where the runtime profile has `kvEvents.supported: true` and E15 shows the index is correct for the model's cache layout |
| LoRA (10) | as above, plus **LoRA affinity**: prefer pods with the adapter active, then pods with a free adapter slot, then the rest | Prefix cache 2, KV utilisation 2, queue 2 | Max score | Affinity is a filter preference, so a hot adapter never starves when its pods are full |
| `disaggregated` (11.2) | Decode profile: decode role filter. Prefill profile: prefill role filter | Each profile: prefix cache 2, KV utilisation 2, queue 2 | Max score per profile | The P/D profile handler runs the prefill profile only when uncached tokens exceed `decider.minUncachedTokens` |
| `multiNode` (11.4) | Leader pods only (the pool selector already excludes workers) | Prefix cache 2, KV utilisation 2, queue 2 | Max score | |
| Shared (13) | Ready (sleeping pods are not ready) | Queue 2 | Max score | No prefix scoring: one awake pod per GPU |

The weights are starting points. E2 sets the final prefix weights; E13 tunes LoRA affinity; E14 tunes the decider threshold.

### 9.3 Flow control and priorities
Enable the EPP's flow-control feature gate. Each pool has three InferenceObjectives:

| Admission priority (8.7) | InferenceObjective | Priority | Max queue wait, standard lane | Max queue wait, long lane | Max queue wait, shared pools |
|---|---|---|---|---|---|
| `critical` | `<poolId>-critical` | 100 | 10 s | 60 s | not allowed |
| `standard` | `<poolId>-standard` | 0 | 5 s | 30 s | 5 s |
| `sheddable` | `<poolId>-sheddable` | -10 | 2 s | 10 s | 5 s |

- The admission plugin sets the objective header and the fairness ID (tenant) on every request (8.3). Missing or unknown values map to the tenant's default, never `critical`.
- Queue capacity per band is bounded by request count and by bytes (the EPP supports both; verify keys). Starting bounds: count = 4 × base instances × `maxNumSeqs`; bytes = 512 MiB per band on the long lane, 64 MiB on standard lanes.
- A request whose deadline (8.6) passes while queued is rejected with 503 `capacity_exhausted`.
- The EPP's shed status (429 or 503, verify) is mapped by the ingress to 503 `capacity_exhausted`, which is distinct from 429 `quota_exceeded`.
- **Shared pools** depend on the EPP holding a request while the pool has no ready endpoint, so the wake loop can act (13.3). Phase 0 verifies this behaviour (3.12). If the pinned EPP rejects instead, the ingress route for shared pools retries `capacity_exhausted` before response commitment with 500 ms backoff for up to 5 s; this is the only retry of an EPP shed response anywhere (8.9's retry covers only draining pods).
- Queued work is lost if the EPP leader dies abruptly. With FailOpen, those requests continue through the ingress's fallback path under the caps in 9.4. E6 measures the outcome.

### 9.4 Bounds that survive EPP failure
- **Per-tenant concurrency** in the admission plugin, from the `TenantPolicy` (8.3). It doesn't depend on the EPP.
- **Per-pool circuit breaker** on the ingress's backend for each InferencePool. Envoy counts these per ingress replica, so each value is divided by the ingress replica count `R` (3), rounded up: `maxParallelRequests = ceil((base + burstMax) × maxNumSeqs ÷ R)` of the routable role, `maxPendingRequests = ceil(base × maxNumSeqs ÷ R)`. The chart renders them from `R`; E6 tests the combined bound with the EPP down. Overflow returns 503 `capacity_exhausted`. These limits apply whether or not the EPP is answering. They bound the pool at its largest possible size; while the EPP answers, flow control enforces the finer limits. Both values are rendered from the API objects, so they change only through Git.
- Fail-open traffic goes only to ready endpoints of the chosen pool.

### 9.5 Scaling per role
Base workloads have fixed replica counts from Git and are never scaled by an autoscaler. Each scaled role of each pool has one KEDA ScaledObject on its burst workload.

| Topology | What scales | Signal | Notes |
|---|---|---|---|
| `single` | Burst Deployment | Requests (below) | |
| `disaggregated` | Decode burst and prefill burst, each with its own ScaledObject | Decode: requests. Prefill: queued prompt tokens if the pinned runtime or EPP exposes such a series (verify, 3.12), otherwise requests with `cStar` from E14 | The reconciler clamps the prefill maximum to the policy's `ratioToDecode` bounds at render time |
| `multiNode` | Whole instances (StatefulSets) | None in the PoC (`burstMax: 0`) | The report states the production design: the operator creates instances from the same demand signal |
| Shared | Nothing | None | Sleep and wake replace scaling (13.3) |

**Demand signal.** `D = EPP flow-control queue size + EPP running requests` for the pool and role, from the EPP's metrics (current names to verify: `llm_d_epp_flow_control_queue_size` or `inference_extension_flow_control_queue_size`, and `inference_objective_running_requests`). The EPP is the queue that owns admission, so it sees demand the engines can't. For disaggregated pools, prefill demand is the subset of requests the decider sent to prefill (verify that the EPP labels it; otherwise use the prefill pods' engine `waiting + running`).

**One formula, base subtracted once:**
```
burst_demand = clamp_min( sum(D{inference_pool="<poolId>", role="<role>"})
                          - C_star * sum( kube_pod_status_ready{namespace="inference", condition="true"}
                                          * on(namespace, pod) group_left
                                          kube_pod_labels{label_inference_platform_pool="<poolId>",
                                                          label_inference_platform_role="<role>",
                                                          label_inference_platform_capacity_role="base"} ),
                          0 )
```
kube-state-metrics runs with `--metric-labels-allowlist=pods=[inference.platform/pool,inference.platform/role,inference.platform/capacity-role]` so the pod labels are exported. No query selects by workload name. The product form returns 0, not an empty result, while base pods exist but aren't ready, so burst can scale up exactly when base capacity is lost.
KEDA Prometheus trigger, metric type `AverageValue`, target `C_star`. The HPA computes `desired = ceil(burst_demand / C_star)`.

- `C_star` is the per-pod concurrency at which the pool still meets its class objectives, measured in E5 (standard lanes), E3 (long lanes) and E14 (P/D roles). Planning start: the decode estimate where one exists (about 24 for `general-small` standard, P9), otherwise `0.5 × maxNumSeqs`.
- **Worked example.** `C_star = 10`, base ready = 2, queued = 15, running = 20: `D = 35`, `burst_demand = 35 − 20 = 15`, desired burst = 2. With the queue at 0 and running at 18, `burst_demand = 0`: two busy base replicas don't trigger growth until demand exceeds their sustainable concurrency.
- **Fast path.** The policy's `fast` block adds a second trigger: while the oldest queued request in the pool is older than `queueAgeSeconds`, the target becomes `cStarFactor × C_star` (verify that the pinned EPP exports queue age; otherwise the trigger is omitted and recorded).
- **Long lane:** request counts mis-size prefill-heavy work (one 128k prompt is not one chat turn). If the pinned EPP exposes a token-backlog signal, E3 compares it against the request-count formula, and the better predictor of TTFT breaches becomes the long-lane default.
- **Telemetry loss:** no `or vector(0)` anywhere. An empty result means "unknown", not "idle". KEDA's prometheus scaler runs with `ignoreNullValues: false`, so empty results become scaler errors. The ScaledObject sets `fallback` with `failureThreshold: 3` and a fallback behaviour that never reduces below the current replicas (KEDA `currentReplicasIfHigher` with `replicas: 1`; verify the option exists in the pinned KEDA, otherwise use `replicas` equal to the current burst maximum for that role).
- **HPA behaviour** from the policy: scale-up stabilisation 0 s, at most 2 pods per 60 s; scale-down stabilisation 900 s, at most 1 pod per 300 s. Scale-in removes burst pods only, and terminating pods drain fully (14.4), so scale-in never truncates a stream. The HPA can't prefer idle or low-affinity burst pods; E5 measures the resulting cache loss, and the 900 s stabilisation limits oscillation.
- **Known ramps:** a KEDA `cron` trigger raises the burst floor for scheduled qualification runs, starting the measured cold-start p95 (E8) before the run.
- **Diagnostics, not triggers:** KV usage, preemptions, per-pod skew, oldest queue age (outside the fast path), decode rate and TTFT relative to a length-specific baseline are dashboard and alert signals. A single slow long prefill must never drive a pool to its maximum.

---

## 10. LoRA adapters

### 10.1 What an adapter is on this platform
- An adapter is a **released artifact** (`ModelArtifact` with `kind: adapter`), imported, verified, signed and sealed by the same pipeline as models (15.1). Its manifest names the exact base release it was trained for; the reconciler refuses an `AdapterSet` whose base release differs from the deployment's.
- An `AdapterSet` (6.9) says which adapters a pool may serve, under which callable alias, and the pod's slot limits. A `ModelRoute` exposes the adapter aliases; a `TenantPolicy` entitles them.
- Adapters never change the base pool's revision. Adding or removing an adapter changes the `AdapterSet`, not the pod template (10.4), so the pool keeps serving.

### 10.2 Runtime support
| Capability | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| LoRA on the conformance model | `--enable-lora` | `--enable-lora` with `--lora-paths` (verify) | LoRA config for `trtllm-serve` (verify) |
| Load at runtime, no restart | `VLLM_ALLOW_RUNTIME_LORA_UPDATING=true`; `/v1/load_lora_adapter`, `/v1/unload_lora_adapter`; resolver plugins load an unknown name on first request | Dynamic load and unload endpoints (verify for the pinned version) | Verify; if absent, `runtimeLoading: false` |
| Slot limits | `--max-loras` (GPU), `--max-cpu-loras` (host), `--max-lora-rank` | Equivalent flags (verify) | Equivalent cache settings (verify) |
| Adapter metric for routing | `vllm:lora_requests_info` with running and waiting adapter labels (verify) | Verify | Verify |

Each column becomes `capabilities.lora` in that runtime's profile (6.3). A runtime with `runtimeLoading: false` can serve only adapters present at pod start: adding one is a new revision (a canary), and Q13 is reported as failed for that runtime.

### 10.3 Naming and routing
- **Callable name:** the adapter alias (for example `sql-assistant`). The admission plugin resolves it through the `ModelRoute` to the base alias, lane and pool, checks the tenant's entitlement, and rewrites `model` to the adapter's **served name** `<adapterAlias>-<adapterRelease>`. Including the release means a new adapter release can never be confused with the old one in a pod's adapter cache.
- **Cache isolation:** the cache salt includes the adapter release (12.5). Prefix KV from the base model or another adapter is never reused, even inside one tenant. E11 verifies it on each runtime; a runtime that already separates KV by adapter still gets the salt.
- **Affinity:** the EPP's LoRA-affinity filter (9.2) keeps an adapter's requests on pods where it is already active, which avoids slot thrash and keeps its prefixes warm.
- **Unknown or not-yet-synced adapter:** the admission plugin returns 404 `unknown_model` for adapter aliases that aren't in a `Ready` `AdapterSet` entry (10.4). It never forwards a name the pods may not have.

### 10.4 Loading and placement
**Where adapter files come from.** LoRA pools have an **adapter-sync** native sidecar (0.3). It reads the pool's adapter list from a ConfigMap the reconciler renders from the `AdapterSet`, and for each listed adapter:
1. Downloads the sealed release into a temporary directory in the pod's `emptyDir` on instance-store NVMe.
2. Verifies the manifest signature and every file's SHA-256 (the same verifier as model releases, 15.3).
3. Renames the directory atomically to `/var/lib/adapters/<servedName>/`, where the runtime's filesystem resolver looks.
4. Reports the adapters present on its ops route (`/adapters`, on port 8002, served by the Envoy sidecar to the operator and Prometheus only).

It never deletes an adapter that is still listed. When an adapter is removed from the list, adapter-sync waits until the engine's adapter metric (`vllm:lora_requests_info`, read from the pod's own `/metrics`) shows the adapter in neither the running nor the waiting set for 3 consecutive samples 10 s apart, then asks the engine to unload it over loopback and deletes the directory. The admission plugin stops routing to it first (10.3), so new requests don't arrive meanwhile. E13 tests the race; if an unload can still interrupt a stream on a runtime, removed adapters stay loaded until the pool's next revision on that runtime.

**When an adapter is loaded onto the GPU:**
- **On demand (Modes A and B):** the first request for a served name that isn't loaded makes the resolver load it from the local directory into a GPU slot (evicting the least recently used idle adapter to the host cache). Expected cost: tens of milliseconds for rank-16 adapters (P15).
- **Preload (Mode B):** the operator keeps each adapter resident on at least `preload.replicasPerAdapter` pods, chosen by recent demand (EPP and engine adapter metrics), by calling `/v1/load_lora_adapter` on the management listener. It never exceeds `maxLoras` per pod.

**When an adapter becomes routable:**
- **Mode B:** the operator sets the `AdapterSet` entry `Ready` when adapter-sync on every ready pod of the pool reports it present. The admission plugin reads the status.
- **Mode A:** each entry has `activateAfter`, set at merge time to 10 minutes later (Argo CD polls Git every 180 s unless a GitLab webhook is allowed, kubelet ConfigMap propagation adds up to about 2 minutes, then the download). E13 replaces it with 1.5 × the measured p99 from merge to present on every pod. The admission plugin treats the entry as routable after that time. A pod that started after the entry became routable has the adapter before it is ready, because adapter-sync completes the current list before its startup check passes.

### 10.5 Capacity
| Item | Planning value | How it is set |
|---|---|---|
| GPU memory reserved for adapter slots | `maxLoras × size(maxRank)`: about 0.31 GiB for 4 rank-16 slots on a 7B-class model, about 1.25 GiB at rank 64 (P14) | `maxRank` is the largest rank in the `AdapterSet`, never a round number, because the reservation scales with it |
| Host cache | `maxCpuLoras` adapters in host RAM (16 × 84 MB ≈ 1.3 GiB at rank 16) | Included in the pod memory limit |
| Adapters per batch | At most `maxLoras` distinct adapters in one engine step | With affinity, each pod sees few distinct adapters; without it, every pod sees all of them (P16) |
| Per-pod adapter throughput cost | Measured in E13 against the base model at the same load | Q13's 20% bound |

### 10.6 Failure handling
| Failure | Behaviour |
|---|---|
| Adapter fails verification | adapter-sync leaves it out and exports `platform_adapter_sync_failures_total{adapter}`; the entry never becomes `Ready` (Mode B) or the alert `AdapterSyncFailed` fires (Mode A) |
| Adapter load fails in the engine | The request fails with 502 `upstream_error`; the pod's adapter is marked failed in the operator's view; `AdapterLoadFailed` alerts |
| Base release changes | A new base release is a new pool revision. Its `AdapterSet` must reference adapters trained for the new base; the reconciler refuses otherwise |
| Unload requested during a stream | adapter-sync waits until the adapter is idle (10.4); the stream completes (Q13) |

---

## 11. Prefill/decode disaggregation and multi-node

### 11.1 When each topology is worth it
| Topology | Helps when | Costs | PoC verdict comes from |
|---|---|---|---|
| Aggregated (`single`) | Default; prefix hits are high; prompts are short | Prefill steps stall co-batched decodes (bounded by the chunk budget) | E1, E5 |
| Disaggregated | Long uncached prompts mixed with latency-sensitive decodes; decode TPOT matters more than TTFT | KV transfer on every request above the decider threshold (P17); prefill and decode capacity must be balanced; one more failure mode | E14 against an aggregated pool with the same GPU count |
| Multi-node | The model doesn't fit one node | Pipeline bubbles; any member failure ends the instance; all-or-nothing placement | E14 |

### 11.2 Disaggregated pools
**Components** (all within F22): the llm-d EPP with its P/D profile handler, prefill and decode filters; llm-d's routing sidecar on decode pods; the runtime's KV connector (vLLM `NixlConnector`; NIXL ships with the runtime image).

**Request flow:**
1. The EPP's decode profile picks a decode pod. The P/D handler checks the request's uncached tokens against `decider.minUncachedTokens`; above it, the prefill profile picks a prefill pod and the EPP adds the prefill pod's address in the header llm-d's sidecar reads (verify name, for example `x-prefiller-host-port`).
2. The ingress forwards to the decode pod's Envoy sidecar, which passes to llm-d's routing sidecar.
3. The routing sidecar sends the request to the prefill pod with generation capped at one token and KV transfer parameters requested, through the prefill pod's generation listener (mTLS, 8443).
4. The prefill pod computes the KV and holds it. The routing sidecar passes the request with the returned transfer parameters to its local decode engine.
5. The decode engine pulls the KV from the prefill pod over NIXL (UCX TCP transport, no RDMA, 1.3), then decodes and streams.

Below the threshold, or with no header, the decode pod prefills locally. That is also the failure path when no prefill pod is ready.

**Engine settings** (rendered from the runtime profile's `kvTransfer` with `cache.kvTransferConfigJson`):
- vLLM: `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'`, `VLLM_NIXL_SIDE_CHANNEL_HOST` set to the pod IP and `VLLM_NIXL_SIDE_CHANNEL_PORT=5600`, `UCX_TLS=tcp` and `UCX_NET_DEVICES=eth0` (verify each for the pinned version). Combining host-RAM offload with P/D needs the runtime's multi-connector; it is used only if E14 shows both work together, otherwise P/D pools run without host offload.
- SGLang and TensorRT-LLM: P/D is eligible only if their profile sets `kvConnectors.pdTransfer` and E9's P/D conformance test passes. The PoC measures P/D on vLLM only; the report records the others' status.

**Network:** UCX's TCP transport uses ephemeral ports and may connect in either direction, so the runtime profile pins a UCX port range (verify the setting for the pinned UCX; planning 30000 to 30099) and NetworkPolicy opens the side-channel port 5600 and that range with `endPort`, in both directions, between prefill and decode pods of the same pool only (17.1). E14's fault test blocks them.

**mTLS for the prefill call:** llm-d's routing sidecar must present the decode pod's certificate to the prefill pod. If it can't (verify), the decode pod's Envoy sidecar gets a loopback egress listener (`127.0.0.1:9443`) that originates the mTLS, and the routing sidecar sends prefill requests through it. Transfer is plaintext at the application layer, so 3.13's encryption check gates it (17.3).

**Placement:** prefill and decode pods of one pool share one AZ (6.7), because every transfer crosses the network. The `general-small` P/D pool runs on g6.4xlarge (up to 25 Gbps), the `general-large` pool on g6.12xlarge (40 Gbps).

**Balance:** prefill and decode scale independently (9.5), within `ratioToDecode`. E14 measures the ratio that maximises goodput for the offered mix; it becomes the policy's default.

**Correctness:** the P/D conformance test (6.4) compares greedy outputs with an aggregated pool on 20 prompts per length bucket.

**Hybrid models:** both PoC models mix Gated DeltaNet and full-attention layers, so P/D must also transfer the linear-attention state. If the pinned NIXL connector (or pipeline parallelism, 11.4) doesn't support hybrid models, P/D runs on the dense conformance model instead (as `conformance-pd`, on the `general-small` P/D pool's two g6.4xlarge), the PoC models' P/D is recorded as not met with that limiting factor, and multi-node is recorded the same way.

### 11.3 P/D sizing predictions
Transfer time = (full-attention KV + linear-attention state) ÷ (link speed × 0.7 efficiency). KV per token is from 1.5; the state is 48 MiB per sequence for `general-small` and 144 MiB for `general-large`. The figures assume the transfer uses several TCP flows; AWS caps one flow at about 5 Gbps, so a single-flow transfer takes up to 5× (small) or 8× (large) longer. 3.13 measures both, and the UCX socket settings are set explicitly (F21).

| Prompt (uncached) | `general-small` on g6.4xlarge (25 Gbps) | `general-large` on g6.12xlarge (40 Gbps) | Compared with recompute |
|---|---|---|---|
| 2,048 tokens | about 54 ms | about 82 ms | Below the default decider threshold |
| 8,192 tokens | about 0.15 s | about 0.20 s | Small next to an 8k prefill of over 1 s |
| 35,000 tokens | about 0.55 s (1.37 s at a sustained 10 Gbps; about 2.7 s on one 5 Gbps flow) | about 0.70 s (about 5.6 s on one flow) | Recompute is 6.2 s and 8.8 s (P6) |

- P/D adds the transfer to TTFT. It wins only if decode TPOT under mixed load improves enough to raise joint attainment (19.4). E14 decides per model.
- A cached-prefix request (Q2) gains nothing from P/D, so the decider counts only uncached tokens.

### 11.4 Multi-node instances
**Model and shape:** `general-moe` (Qwen3.5-35B-A3B, BF16, about 67 GiB) across two g6.12xlarge: pipeline parallelism 2 across nodes, tensor parallelism 4 inside each node. Each GPU holds about 8.4 GiB of weights.

**Why pipeline across nodes, not tensor:** tensor parallelism across nodes needs two all-reduces per layer. For an 8,192-token prefill chunk on this model that is about 4.4 GiB per step over the 40 Gbps link, about 1.3 s; pipeline parallelism sends one activation per stage boundary, about 32 MiB, about 10 ms (P18).

**Launcher:** the runtime's native multi-node mode (2.3). For vLLM: the leader runs `vllm serve` with node rank 0 and the API server; workers run headless with their node rank, all pointing at the leader's stable address (6.3 `multiNode` args; verify flags for the pinned version). Ray isn't used. Collective communication is NCCL over TCP sockets (`NCCL_SOCKET_IFNAME=eth0`, `NCCL_IB_DISABLE=1`), with an explicit collective timeout of 120 s (through the runtime's distributed-timeout setting; verify the name for the pinned version) so a dead peer ends every rank instead of hanging it. Socket parallelism is set explicitly (F21): `NCCL_SOCKET_NTHREADS` and `NCCL_NSOCKS_PERTHREAD` from 3.13's multi-flow measurement. If the runtime has no collective-timeout setting, the leader's stall liveness (14.3) recovers it in Mode B, where the operator recreates the instance, and Mode A multi-node is ineligible.

**Objects:** one StatefulSet and one headless Service per instance (7.3). NetworkPolicy allows all TCP between pods with the same `pool` and `instance` labels, because NCCL uses ephemeral ports; nothing else reaches workers.

**Health:**
- Leader: the standard probes (14), with readiness through `/health_generate`, which exercises every rank.
- Workers: no HTTP server. Liveness is the process itself; a worker that dies takes the instance down through the collective timeout.
- The leader is the only endpoint, so the EPP never sees a partial instance.

**Recovery:** any member failure ends the instance (7.11). Mode B's operator deletes and recreates all members; Mode A relies on the start barrier. E14 kills each member in turn and measures time to a serving instance.

**Updates:** a new revision is a new pool with new instances (15.7). Instances are never updated member by member.

**Predictions** (P18): weights fit with about 11 GiB per GPU left before activations and graphs; KV per token is 20 KiB in total (10 full-attention layers, 2 KV heads, head dim 256), so memory is not the constraint. Decode TPOT at batch 1 is bounded by reading about 3B active parameters, about 7 ms plus pipeline and network latency: **likely** under 40 ms. Throughput at high concurrency depends on keeping both stages busy (micro-batching across requests): E14 measures it.

---

## 12. KV cache tiers and isolation

### 12.1 Tiers
| Tier | Where | Holds | Reuse scope | In the PoC | Controlled by |
|---|---|---|---|---|---|
| GPU prefix cache | Engine HBM | KV blocks and linear-attention state checkpoints | One engine | All pools | `cache.prefixCaching`; serving profile |
| Host-RAM offload | Engine process, pinned host memory | KV blocks evicted from HBM | One engine | Long lanes (7.8) | `cache.offloadGiB`; the runtime's offloading connector |
| Cache-aware routing | EPP memory | Block hashes per pod (no KV) | Pool | Approximate on all pools; precise (KV events) where qualified | 9.2, 12.3 |
| P/D transfer | Network, per request | KV for one request, prefill pod to decode pod | One request | Disaggregated pools (11.2) | NIXL connector |
| Shared memory tier | A separate memory service | KV blocks shared across engines | Pool and scope | **Not in the PoC baseline.** Gated on an approved component (2.3, 12.4) | |
| Disk | | | | **Forbidden** (F17) | |

The design choice is to **move requests to KV, not KV to requests**: with precise routing, a request for a cached prefix goes to the pod that holds it, which needs no data movement and no extra component. A shared tier is only worth approving if E15 shows that routing alone leaves a material share of hits on the table (12.4).

### 12.2 Host-RAM offload
- vLLM: the offloading connector through `--kv-transfer-config` with the CPU block budget from `cache.offloadGiB` (verify the connector name and keys for the pinned version: `OffloadingConnector` with a CPU size setting). SGLang and TensorRT-LLM: their host-cache equivalents where the profile declares `kvConnectors.offloadCpu: true`.
- Memory-only (F17). The pod's memory request equals its limit (6.6), so pinned memory never exceeds the request.
- Restore cost: P5. Q15 judges host-restored hits against it; Q2 is judged on GPU-resident hits only.
- **Hybrid models:** for Gated DeltaNet layers, prefix reuse also needs a state checkpoint at the prefix boundary. E2 and E15 verify that offload stores and restores the linear-attention state, not only the full-attention KV. If it doesn't, a host "hit" still recomputes and is counted as a miss, and that runtime's long profiles set `kvOffloadGiB: 0` and shrink the pod memory limit accordingly (ADR 0011).

### 12.3 KV events and precise routing
- Engines publish block store and evict events (vLLM `--kv-events-config` with a ZMQ publisher; verify keys), and the EPP's precise prefix scorer maintains a per-pod index of block hashes.
- **Subscription direction.** A ZMQ connection through a ClusterIP Service lands on one random EPP replica, so engines must not connect to the EPP Service. Each engine binds its publisher on the pod IP, port 5557, and **every** EPP replica subscribes to every pod it discovers, so the standby's index is as warm as the leader's. If the pinned EPP can't subscribe per pod (3.12), precise-routing pools run 1 EPP replica with the engines connecting to that pod, E6 and E15 measure the cold failover, and ADR 0009 records it.
- **Events contain token IDs** in some runtimes. Token IDs are a recoverable representation of content (F17), so the event stream is content: it is held in EPP memory only, never logged or exported, crosses the network only inside the pool's NetworkPolicy (its EPP replicas → engine on 5557), and is covered by 3.13's encryption check. E11 includes the EPP's memory-only handling in its sink list (logs, events, dumps).
- **Salt and hash agreement:** the engine's block hashes include the cache salt (12.5). The EPP computes its own hashes from the request to look them up, so it must include the same salt in the same position. E15 checks whether the pinned EPP and runtime agree (it needs running engines, so it can't happen in Phase 0). If they don't, the precise scorer finds no matches for salted requests; it is then disabled for that runtime and the report records the gap.
- **Hybrid models:** a block event is a valid hit only if the matching state checkpoint exists. E15 measures predicted versus actual hits on `general-small`.
- **Failure:** if events stop (engine restart, EPP failover), the index for that pod is dropped and the approximate scorer's view is used until events resume. Routing never waits for events.

### 12.4 Shared memory tier (only with an approved component)
This applies only after written approval (2.4); the candidate is LMCache's memory server. The requirements are fixed now so that approval is a yes or no on a complete design:
- Memory-only, with no disk or object-store backing (F17); a backing-store setting present in the configuration fails CI.
- Keys include the cache salt, the model release and the adapter release, so scope isolation is the same as the engine's (12.5).
- One tier per pool, in the pool's AZ, reached only from that pool's engine pods (NetworkPolicy), with transport covered by 3.13.
- Sized from E15's measured miss share and reuse distance; it holds no more than `pool replicas × offloadGiB`.
- Flushed by deleting it when the pool is replaced (15.11).
- E15 is repeated with the tier: it is kept only if it raises the request-level warm share by at least 10 percentage points at the same load.

### 12.5 Cache scope and the salt
- **Scope = authenticated tenant**, narrowed to application or data domain where the `TenantPolicy` says so. The admission plugin derives it; clients can't set it.
- The admission plugin computes `cache_salt = HMAC-SHA256(scopeKey, tenant ‖ scope ‖ modelRelease ‖ adapterRelease ‖ templateDigest ‖ tokenizerDigest)`, base64url (`adapterRelease` empty for base-model requests), and sets it on every request for runtimes whose profile declares `perRequestSalt: true`. `scopeKey` is an admission-plugin secret rotated every 30 days. Rotation invalidates reuse, which is accepted.
- One salt does not namespace every cache. Each reuse boundary is qualified separately (E11).

### 12.6 Per reuse boundary
| Boundary | Required behaviour | If the runtime can't do it |
|---|---|---|
| Engine GPU prefix cache | No hit across different salts. | Disable prefix caching for multi-scope pools on that runtime, or give each scope its own pool. Record in the report. |
| Host KV offload | Same as above; memory-only. | Offload off for that runtime. |
| P/D transfer | Transfer parameters are bound to one request; the decode pod never reads blocks for another request. | P/D off for that runtime. |
| Adapter slots | KV from one adapter or the base model never serves another (salt includes the adapter release, 10.3). | Disable prefix caching on LoRA pools for that runtime. |
| Multimodal processor or encoder cache | Keyed by content hash plus scope, never by a client-supplied ID. Client media IDs are stripped (8.6). | Processor cache off. |
| EPP prefix index | Affects routing only, never reuse. With precise routing, the salt is part of the hash (12.3). | Accept and document (routing affinity only). |

- **Residency and flush.** Offload and GPU caches hold content-derived state in memory only. Maximum residency is bounded by eviction and by pod lifetime (Karpenter `expireAfter: 168h` on GPU NodePools in dev). After a data incident, flush by replacing the pool: create a new revision and delete the old pods (15.11). Don't rely on a reset endpoint. Sleeping engines (13.3) discard their KV cache on sleep.

### 12.7 Media
- Inline images only (8.8). No remote fetch in the PoC, so no redirects, domains or local-file access to control.
- Decoder limits from the serving profile apply **before** GPU admission: bytes, pixels, dimensions and frames. Projected image tokens count in the sizing bound (8.5).
- Modalities a profile doesn't qualify are disabled explicitly in the engine (`--limit-mm-per-prompt` with 0 for that modality, or the runtime's equivalent).

### 12.8 Stable prefixes and PII transformation
Cached-prefix latency (Q2) depends on the final token prefix being identical across requests after guardrails, PII redaction and templating.
- PII placeholders are deterministic within the cache scope (8.4). A placeholder with a per-request random component would break every cached prefix that contains PII.
- The admission plugin never inserts per-request content (timestamps, request IDs) before or inside the system prompt.
- E2 sends the same 35,000-token prefix through the full path from 2 sessions of one tenant and asserts identical prefix token IDs at the renderer and a GPU-resident hit at the engine.

### 12.9 Request surface on the engine
Each engine listens only on `127.0.0.1:8001`. A native sidecar container running Envoy (configuration only) is the pod's only listener for HTTP:
- **8443, generation:** the profile's generation routes over mTLS. Engine and decode pods accept only the ingress's certificate identity (and, in campaign windows, the test identity, F15). **Prefill pods accept only decode pods of the same pool**, never the ingress, so a fail-open pick of a prefill pod (9.1) fails at the TLS handshake and takes the ingress's one connection retry.
- **8002, ops:** health and metrics routes, plus adapter-sync's `/adapters`. `/health_generate` is allowed only from node source IPs (the kubelet), because it can start GPU work; the EPP and Prometheus get `/metrics` and `/health`.
- **8444, management:** the profile's management routes (sleep, wake, adapter load and unload) over mTLS, accepting only the platform operator's identity and, for unload, the pod's own adapter-sync over loopback. It never serves generation. This is what keeps vLLM's development endpoints (needed for sleep mode) unreachable from anywhere else.

Every other path returns 404 at the sidecar, whatever the runtime registers. The request surface is therefore the same for every runtime and doesn't depend on a runtime's API-key coverage. Non-HTTP ports (NIXL, NCCL, KV events) are opened only by the NetworkPolicies in 11.2, 11.4 and 12.3. The sidecar has its own liveness probe (a direct-response route on 8002), so a sidecar fault restarts the sidecar rather than the engine. The sidecar starts before and stops after the engine (native sidecar ordering), and its route timeouts exceed the probe and stream timers in 14.4. E5 measures its overhead.

---

## 13. Model sharing, warmup and cold start

### 13.1 Three ways to avoid paying for idle GPUs
| Mechanism | Idle cost | Time to first token for the next request | Needs | In the PoC |
|---|---|---|---|---|
| Always on (base replicas) | Full GPU | None | Nothing | Core lanes |
| Sleep on a shared GPU | A fraction of a GPU and host RAM for the weights | About 0.1 to 0.5 s plus the request's own TTFT (P13) | Time-sliced GPU; runtime sleep mode; the operator (Mode B) | `bringup` and `general-small-shared` |
| Scale to zero | None | Cold start (P19): minutes on a new node; tens of seconds on a warmed node | KEDA activation; warmup (13.4) | The Mode A fallback (13.5) and E16 |

### 13.2 Shared GPU nodes
- Managed node group `shared-l4` (7.5): two g6.4xlarge, Bottlerocket device-plugin time-slicing with **2 slots per GPU** (verify the setting key, 3.4; if it doesn't exist, 13.5 applies). One L4 per node, so one node is one shared GPU.
- **Co-location:** each deployment in a slot group runs one replica per node in the group: required node affinity to `inference.platform/slot-group`, and required pod anti-affinity on hostname among its own replicas. With two deployments and two nodes of two slots, every node holds one replica of each, so the one-awake rule is exercised on every node.
- Time-slicing gives **no memory isolation**: each engine sees the whole GPU's memory. Safety therefore comes from the rule that **at most one engine per GPU is awake**, enforced by a lease (13.3), and from each engine's memory settings:
  - an awake engine's `gpuMemoryUtilization` is `0.90 − residual × (slots − 1) ÷ total`, where `residual` is a sleeping engine's measured leftover GPU memory (CUDA context and allocator, expected 0.5 to 1 GiB; E16 measures it);
  - engines start one at a time on a node (the start lease, 13.3), because each sizes its KV cache from free memory at start.
- Slot pods use `l4-tp1-shared` (6.5) and `shared-small-l4` (6.6). Each request's priority on a shared pool is at most `standard` (9.3).

### 13.3 Sleep and wake (Mode B)
**State per shared node:** one Kubernetes `Lease` named `gpu-<node>`. Its holder is the one deployment allowed to be awake on that GPU. The operator is the only writer.

**Start sequence for a slot pod:**
1. A `lease-wait` init container (from the operator image) blocks until the operator grants the pod the node's start lease (`Lease` `gpu-start-<node>`, separate from the awake lease `gpu-<node>`).
2. The engine starts with sleep mode enabled (`--enable-sleep-mode`, `VLLM_SERVER_DEV_MODE=1`), loads weights and sizes its KV cache.
3. When the engine is healthy, the operator calls `/sleep?level=1` through the management listener unless this deployment is the one that should be awake, then releases the start lease.

**Wake on demand:**
1. A request for a sleeping deployment queues in its EPP (9.3). The operator watches the pool's EPP queue metric (scrape every 1 s for shared pools, or the EPP's metrics endpoint directly).
2. If another deployment holds the GPU lease and has **no running requests** (running requests 0 in two reads of that pod's own `/metrics` on 8002, 200 ms apart, not the Prometheus series, which scrapes every second), the operator clears the pod's `inference.platform/awake` condition, calls `/sleep?level=1` and waits for `/is_sleeping` to return true. If it has running requests, the operator retries for up to `maxWaitForGpuSeconds` (2 s), then gives up the switch and counts `platform_shared_contention_total`; the queued request then expires at its band's queue wait (5 s, 9.3) with 503 `capacity_exhausted`.
3. The operator moves the lease to the requested deployment and calls `/wake_up`.
4. When `/wake_up` returns, the operator sets the pod's `inference.platform/awake` condition to `True`; the EPP sees a ready endpoint and dispatches the queued request.

**Sleep on idle:** after `idleSleepAfterSeconds` (300 s) with no running or queued requests, the operator puts the awake deployment to sleep and releases the lease.

**Invariants, checked continuously by the operator and by an alert rule:**
- At most one pod per shared node reports awake (`is_sleeping == false`). A violation fires `SharedGpuDoubleAwake` (critical) and the operator sleeps every pod on that node except the lease holder.
- **Readiness follows the lease, not a probe.** Slot pods declare a readiness gate, condition `inference.platform/awake`. The operator sets it to `True` (pods/status patch) right after `/wake_up` succeeds and to `False` right before it calls `/sleep`. The readiness probe stays process-level (`/health`), so a woken pod becomes routable within one status update, not one probe period (14.2's period is 30 s). A pod without the condition is never ready, so a slot pod is unroutable whenever the operator isn't sure it is awake.
- A sleeping pod's liveness probe still passes (`/health` answers while asleep; verify), so sleep never causes a restart.

**Levels:** level 1 keeps weights in host RAM (counted in the slot's memory, 7.8) and discards the KV cache. Level 2 discards weights too and reloads them from the pod's local copy on wake (about 6 s for `general-small` from NVMe, P13). The PoC uses level 1; level 2 is measured once for the report.

**Operator failure:** awake stays awake and asleep stays asleep. Requests for a sleeping deployment shed after their queue wait. `OperatorDown` alerts (18.5).

### 13.4 Warmup and cold start
Cold start is the sum of phases E8 measures: scrape, KEDA poll, HPA, NodeClaim, EC2 launch, node ready, image pull, weight load, compile and graph capture, readiness, EPP discovery, first token. Warmup removes phases from that sum. None of it uses `hostPath`, so pods stay within the restricted Pod Security profile (17.5).

| Phase | Warm mechanism | Mode | Approved parts |
|---|---|---|---|
| EC2 launch, node ready | **Headroom placeholders:** a Deployment of pause pods at priority −10 requesting one node's GPU shape keeps warm nodes in the GPU NodePool; a burst pod preempts a placeholder and lands on its node immediately | A and B | Kubernetes priority and preemption; Karpenter |
| Image pull | **Pre-pulled data volume:** a pipeline job launches a **fresh** instance that has never run a workload, only pulls every pinned runtime image, and snapshots `/dev/xvdb` (so no pod logs, `emptyDir` or request state can be in it; E11 checks the snapshot too); the EC2NodeClass for each GPU NodePool uses it as the data volume's `snapshotID` (verify the pattern for the pinned Bottlerocket). With instance-store RAID0, Bottlerocket's ephemeral-storage bind directories are set to `/var/lib/kubelet` and `/var/log/pods` only, so the container store stays on the snapshot volume (verify the setting; if it can't be set, GPU NodeClasses drop RAID0 and `/dev/xvdb` is 300 GiB) | A and B | CloudFormation, EBS, Bottlerocket |
| Weight load | Runtime streaming loader from the sealed prefix in S3 (default), or a per-pod verified copy on instance-store NVMe (`aws s3 cp` then `sha256sum -c` against the manifest, in an init container) | A and B | Runtime loader; AWS CLI |
| Compile and graph capture | **Sealed compile cache:** once per tuple (artifact, runtime, hardware, serving profile), an in-cluster GPU Job inside a campaign window (C1 and C2 for core pools, C6a for E16) starts the engine with no traffic, writes its compile cache to `emptyDir` and uploads it to a write-only staging prefix (`staging/compile-cache/`); the protected publish job then checks it for content (E11 rules; kernels and graphs only) and runs 15.3 and 15.4 on it; an init container fetches and verifies it into the engine's cache directory on `emptyDir` | A and B | Release pipeline; runtime cache directory setting (verify per runtime) |
| Weight load and compile, Mode B | **Demand warmup:** the operator scales the headroom placeholders up ahead of a scheduled cron floor or when burst demand crosses 80% of the current burst capacity | B | Operator |

- **Placeholders cost quota and money**, so in dev they run only during E16 (C6a), which also measures the warm path that E8 would otherwise need. The report states the production headroom per lane.
- The compile cache is rejected if E11 finds content in it, and the tuple then runs without it.

### 13.5 Mode A fallback
Without the operator there is no safe sleep and wake. Shared pools in Mode A:
- run one model per node on `gpu-1x-l4-od` (no time-slicing; the `shared-l4` node group stays at 0), with `scaleToZero.enabled: true` in the policy: KEDA scales the deployment's only workload between 0 and 1 from the EPP demand signal (activation threshold 1);
- report their first-token time as a cold start (with warmup, 13.4), not as a wake;
- fail Q16's 2 s target, which the report records as the cost of not approving the operator.

---

## 14. Engine lifecycle: probes, drain, cancellation and timers

### 14.1 Startup
`startupProbe` on the runtime's startup path, period 10 s, timeout 5 s, `failureThreshold` = ceil(1.5 × measured p99 cold start ÷ 10), starting at 120 (20 minutes) until E8 measures it. For multi-node leaders the measured value is the whole instance's start (7.3). Init containers (weight copy, compile cache, adapter list, start lease) run before the startup probe and are bounded by their own timeouts in 14.4.

### 14.2 Readiness
- Generation readiness (`/health_generate?timeout_s=B` for vLLM) removes a replica that can't run the model from routing.
- **Budget `B` is set first:** `B = max(20 s, 2 × the p100 /health_generate latency measured at the lane's maximum legitimate load)`.
- **Kubelet settings are explicit** (the kubelet default `timeoutSeconds` is 1 s, which would fail healthy pods): `timeoutSeconds = B + 2`, `periodSeconds = B + 10`, `failureThreshold = 2`. A stalled replica is NotReady within about `2 × periodSeconds + B`.
- **The chunk budget is then chosen to fit `B`:** the largest chunked-prefill budget whose p100 engine step time at the lane's maximum context stays at or below `B / 4` (E3). Planning estimate at 50% of peak FLOPs: a 2,048-token chunk at 256k context takes about 1.5 s on `general-small` and about 1.3 s per rank on `general-large`, versus about 5.8 s for an 8,192-token chunk on `general-small`. ADR 0007 records `B` and the chosen budget per profile.
- **Readiness flap check:** E3 and E6 count readiness transitions at maximum legitimate load. Any flap means generation readiness is unsafe for that runtime and lane: its readiness probe then uses the process path, stall isolation relies on the stall mechanism (14.3), and ADR 0007 records it.

### 14.3 Liveness and stall recovery
- **One liveness probe per container.** By default it is process liveness: `/health` (or the runtime's equivalent), timeout 5 s, period 10 s, failure threshold 6. This restarts dead processes only. vLLM's guidance is to keep `/health` for liveness so that slow servers are taken out of rotation, not restarted.
- **Stall recovery (F19):** a stalled rank that stays stalled must be recovered without a human. The PoC qualifies, in order of preference:
  1. A bounded engine-native timeout (step, RPC or collective timeout) that turns a stall into a process exit, so process liveness restarts it. Check the pinned runtime's options and environment variables.
  2. A **stall liveness variant** that *replaces* the default liveness probe (a container has only one): the generation-readiness path with `timeout_s = 60`, kubelet `timeoutSeconds: 62`, `periodSeconds: 65`, `failureThreshold: 2`, and a probe-level `terminationGracePeriodSeconds: 30` so a hung engine isn't held for the pod's full drain grace. A restart follows between about 2.6 and 3.7 minutes after a stall begins, including the 30 s probe grace.
- A mechanism is qualified only if E10 shows it recovers a stalled rank within its bound **and** E3 and E6 show zero restarts under the worst legitimate load. If neither qualifies for a runtime, stall recovery for that runtime is manual (alert plus runbook) and the report lists it as a production blocker with the missing upstream capability.
- Watchdog stack dumps are **off by default**. They may be enabled only after E11 proves they contain no request content. If dumps are off, E10 still verifies stall detection and recovery.

### 14.4 Timers (one table, all derived)
| Timer | Standard lanes | Long lanes | Rule |
|---|---|---|---|
| Ingress first-token deadline | 30 s | 600 s | Long: replaced by 1.5 × measured p99 TTFT at the lane's maximum input (E3) |
| Ingress total request timeout | 300 s | 1,800 s | |
| Ingress stream idle timeout (between chunks) | 60 s | 660 s | ≥ first-token deadline + margin (prefill is silent) |
| NLB TCP idle timeout and ingress downstream idle timeout | 1,900 s | 1,900 s | Above every timer below it |
| EPP max queue wait | 9.3 | 9.3 | Always below the first-token deadline |
| Engine drain (`drainSeconds`, e.g. vLLM `--shutdown-timeout`) | 300 s | 1,800 s | = ingress total timeout |
| `preStop` | sleep 15 s | sleep 15 s | Time for the EPP and ingress to stop picking the pod; E10 measures endpoint convergence and adjusts |
| Pod `terminationGracePeriodSeconds` | 345 s | 1,845 s | = preStop + drain + 30 s cleanup |
| Karpenter NodePool `terminationGracePeriod` | 2,100 s | 2,100 s | Above the longest pod grace period |
| Ingress pod `terminationGracePeriodSeconds` and Envoy drain timeout | 1,900 s | 1,900 s | Ingress replicas carry long streams too; Envoy drains listeners before exiting |
| NLB target deregistration delay | 1,860 s | 1,860 s | Above the longest stream; the AWS Load Balancer Controller reconciles targets as ingress pods change |
| Ingress retry | Once, only before response commitment, only on connection failure or 503 from a draining pod; retry budget 10% of active requests | Same | The ingress is the only retry owner (8.9). Shared pools add the wake retry in 9.3. Load generator and SDK retries are disabled in tests. |
| Admission plugin call (ext_proc) | 2 s | 5 s | Covers guardrail, PII and renderer calls (stages 2 to 6). Replaced by 1.5 × E5's measured p99 of that sum per lane; a timeout fails closed with 503 |
| Multi-node collective timeout | 120 s | | Below the leader's stall liveness window (about 157 to 222 s), so a dead peer ends every rank first (11.4) |
| Gang placement timeout | 900 s | | Replaced by 1.5 × measured p99 instance start (E14, 7.3) |
| Wake: wait for the GPU | 2 s | | Then the queued request sheds (13.3) |
| Idle before sleep | 300 s | | `idleSleepAfterSeconds` (6.7) |
| Init containers (weight copy, compile cache, adapters, start lease) | 600 s each | 600 s each | A timeout fails the pod start, which E8 counts as a failed start |
| Adapter unload wait | 3 samples, 10 s apart | | Adapter absent from the running and waiting sets (10.4) |

- **Planned removal sequence:** pod marked terminating → `preStop` (EPP and ingress stop new picks) → SIGTERM → engine refuses new work and drains in-flight streams up to `drainSeconds` → exit. A confirmed hang uses a short restart path instead (stall recovery, 14.3).
- **After response commitment** the ingress never replaces a 200 with an error status and never replays emitted content or tool-call deltas. It ends the stream with the `stream_interrupted` terminal event (8.11).

### 14.5 Cancellation and backpressure
- Client cancellation and deadlines propagate ingress → EPP queue → engine (and, for disaggregated requests, to the prefill pod through llm-d's routing sidecar). A disconnected client's request is removed from the EPP queue or aborted in the engine (E9 verifies per runtime).
- Per-stream buffer limits at the ingress (1 MiB); a reader that stalls beyond the stream idle timeout is disconnected, and the engine request is aborted.
- Usage reconciliation: the completion event (18.2) records outcome and token counts even when the final usage chunk is missing (interrupted streams are never accounted as successful).

### 14.6 Preemption
A Spot interruption warning can't make a long stream safe. Planned drain and preemption are reported separately: submitted, completed, interrupted and cancelled counts per cause.

### 14.7 Topology-specific lifecycle
| Case | Startup | Readiness | Liveness | Drain |
|---|---|---|---|---|
| Disaggregated prefill pod | As `single` | `/health_generate` on the engine | As `single` | Refuses new prefills; finishes prefills whose KV hasn't been pulled, up to 60 s after the last one (decode pods then prefill locally) |
| Disaggregated decode pod | As `single`, plus llm-d's routing sidecar ready | `/health_generate` on the engine (local path) | As `single`; the routing sidecar has its own liveness | As `single` |
| Multi-node leader | Whole-instance start (7.3) | `/health_generate` (exercises every rank) | Process, plus the collective timeout (11.4) | The instance drains as a unit (7.11) |
| Multi-node worker | Process start | None (not an endpoint) | Process | Stops after the leader |
| Shared slot pod | After the start lease (13.3) | `/health` plus the `inference.platform/awake` readiness gate (13.3) | `/health`, which passes while asleep | Sleeping pods exit immediately; an awake pod drains as `single` |
| LoRA pod | adapter-sync completes the current list first (10.4) | As `single` | As `single`; adapter-sync has its own liveness | As `single` |

---

## 15. Releases and rollouts
Releases are verified, sealed and immutable (15.1 to 15.6). Every change to what serves traffic rolls out through a revision pool and a canary (15.7 to 15.12).
`task release ARTIFACT=<name> KIND=<model|adapter> SOURCE=<archive>` runs as GitLab jobs on CPU runners. Each job has its own role. Models and adapters go through identical steps; compile caches (13.4) go through steps 15.3 to 15.4 under `releases/compile-cache/` with a manifest and no `ModelArtifact`.

### 15.1 Verify the source
- The upstream archive must match an approved digest or a signed provenance record (`platform-api/provenance/<artifact>.yaml`, approved by the platform owner). No match, no release.
- Detect the real compression format from magic bytes.

### 15.2 Extract safely
- In a bounded, unprivileged workspace (ephemeral volume sized 3 × archive size).
- Reject: absolute paths, `..`, symlinks, hard links, device files, duplicate paths, paths escaping the root, total expansion above 1.2 × the sum of file sizes in the tar headers (gzip's stored size wraps at 4 GiB, so it isn't used), and any file type outside the allow-list (`*.safetensors`, `*.json`, `tokenizer.model*`, `*.txt`, `*.jinja`, `*.tiktoken`). Documentation files (`README*`, `LICENSE*`, `*.md`) are skipped and recorded, not extracted. Pickle-based weights (`*.bin`, `*.pt`, `*.pth`) and executable model code (`*.py`) are rejected unless a security exception is referenced.

### 15.3 Build and sign the release manifest
- Contents: every file's path, size, full-file SHA-256 and full-object CRC64NVME; `config.json`, tokenizer, chat template, processor and generation-config digests; the safetensors index with every shard reference resolved inside the release; the allowed runtime images by digest; the intended launch configuration; for adapters, the base release, rank and target modules from `adapter_config.json`.
- Signed by a separate job whose role can call `kms:Sign` on the release-signing key and cannot write the model bucket. CI, the reconciler and adapter-sync verify the signature before using the release.

### 15.4 Publish, read back, seal
1. Publish to a fresh content-addressed prefix: `s3://<bucket>/releases/<artifact>/<manifest-sha256>/`.
2. Upload with conditional writes (`If-None-Match: *`) so no existing object can be overwritten, and with `--checksum-algorithm CRC64NVME` so S3 stores a full-object checksum for later cheap checks.
3. **Independent readback:** a verifier job with a read-only role streams every object back, computes full-file SHA-256 and compares with the manifest. It also lists the prefix and fails on any object not in the manifest. (S3's SHA-256 checksum for a multipart upload can be a composite of part checksums, so it can't be compared with `sha256sum`; the readback avoids depending on it.) Test with both multipart and single-part objects.
4. **Seal:** the bucket policy (CloudFormation) denies `s3:PutObject` under `releases/*` unless the request carries `If-None-Match` (S3's `s3:if-none-match` condition key; verify), denies `s3:DeleteObject` and `s3:DeleteObjectVersion` under `releases/*` for every principal except a break-glass role that requires MFA, and denies `s3:PutObject` under `releases/*` to every principal whose `aws:PrincipalArn` isn't the publisher role, which only the protected publish job can assume.
5. **Promote:** only after readback passes, the pipeline writes the `ModelArtifact` object (6.2) and opens a merge request referencing the release.
6. **Continuous check:** before every deploy and at the start of every campaign, a job lists each referenced prefix and fails on missing, extra or changed objects (by stored CRC64NVME against the manifest's recorded value).

### 15.5 Loader qualification (E10)
- **vLLM:** Run:ai Model Streamer from the sealed prefix. Prove it is present in the pinned image, works offline with this checkpoint format, uses workload identity through the S3 VPC endpoint and proxy settings, refreshes credentials during long loads, and survives simultaneous cold starts of all pools. Don't infer support from a library's presence.
- **Runtimes without an S3 streaming loader, and the per-pod local copy (13.4):** an init container in the runtime image copies the prefix to instance-store NVMe with `aws s3 cp --recursive`, then runs `sha256sum -c` against the manifest before the engine starts.
- The verified local copy is also measured for vLLM in E8, so the report can compare cold-start time with integrity at load.

### 15.6 Tests
Promotion must fail on: a changed tokenizer, an added file, a missing shard, an object changed after verification, an interrupted publish, a manifest signature mismatch, and an adapter whose base release differs from its `AdapterSet`'s deployment. A previous release must still start from its original bytes after a newer one is published.

### 15.7 Rollout model
Every revision is its own pool (5.5). A release change never mutates a running pool. Stable and candidate pools run side by side, and the admission plugin assigns each request or session to one of them. A candidate has the same topology as stable (a disaggregated candidate has both roles; a multi-node candidate has whole instances).

### 15.8 Procedure (`task canary ALIAS=<a> LANE=<l> CANDIDATE=<poolId>`)
1. **Create** the candidate `ModelDeployment` with weight 0 in the `ModelRoute` and its base replicas (1 for `general-large`, 2 for `general-small`), burst 0.
2. **Readiness** of every candidate pod.
3. **Candidate-only checks:** contract, conformance and structured-output tests through the ingress, using the override header `x-platform-release: candidate`, which the admission plugin honours only for the test identity.
4. **Warm-up** with approved synthetic prefixes for the long lane.
5. **Quality gate** (offline, before any assigned traffic): the evaluation suite (19.5) passes against the candidate and doesn't regress beyond thresholds against the stable pool.
6. **Traffic steps:** 5%, 25%, 50%, 100% of assignments. Before the 50% step, the candidate's base replicas are raised to the stable pool's base. Each step holds until every protected class has at least 1,000 eligible requests on the candidate (at a 99% objective that allows 4 failures, 19.4; with 300 requests a single failure fails the step, so a good candidate would usually abort), or 4 hours pass. The canary pipeline sets each step's planned hold from the class's offered rate at that weight. Not reaching the sample size is **inconclusive**, which aborts; for low-traffic classes the report states that the canary can't judge them at this rate.
7. **Analysis at each step** (candidate-only series by `pool`, compared with stable over the same window and workload mix): completion availability; joint attainment per class with its 95% lower bound at or above the class objective and its point estimate no more than 0.5 percentage points below stable's; p95 TTFT and TPOT within 10% of stable; structured-output validity 100% on the probe set; no interrupted streams beyond stable's rate. **Missing telemetry aborts.**
8. **Promote:** a merge request makes the candidate the alias's stable release for that lane. The old stable keeps its base replicas for 1 hour as rollback (dev), then is removed by merge request.

### 15.9 Release assignment (admission plugin, ADR 0003)
- The admission plugin assigns `stable` or `candidate` by consistent hash of the session key (`x-session-id` from the client, or the request ID when absent) against the current weight. A session stays on one release across turns, so a parser or template change never lands in the middle of a tool-use session.
- Weights live in the `ModelRoute` (6.8) in Git, applied by Argo CD (Mode A) or the operator (Mode B). Each canary step is a merge request created and merged by the protected canary pipeline after the previous step's analysis passes.
- The route rule then maps `alias + lane + assignment` to the stable or candidate InferencePool.
- **Adapter releases** roll out the same way: the new adapter release is added to the `AdapterSet` under its own served name (10.3), and the `ModelRoute` moves the adapter alias between the two served names with the same sticky weighted assignment. The base pool doesn't change.
- **Removal criterion:** retire the function if the ingress gains native sticky weighted routing across InferencePools.

### 15.10 Abort
Abort sets the candidate weight to 0 in the `ModelRoute` by merge request: new requests go to stable, candidate streams drain, the candidate pool stays for diagnosis until a removal merge request. Git holds the state, so Argo CD never restores a rejected candidate.

### 15.11 Emergency replacement
After a data incident or a cache-isolation finding, replace the affected pool: create a new revision from the same release and roll assignments to it, then delete the old pool. This also flushes GPU and host caches (12.6).

### 15.12 Tests
Run the procedure against four deliberately faulty candidates: one that passes health checks but returns invalid structured output; one with slow first tokens; one that receives no traffic; and one with missing metrics. Each must abort automatically. A failing readiness probe alone doesn't exercise the analysis.

## 16. Data handling (F17)

### 16.1 What may be stored
**Allowed metadata:** request ID, trace ID, tenant ID, alias, adapter alias, lane, pool, role, release, runtime, hardware, workload class, priority, token counts, timings, status code, `error.code`, finish reason, outcome. IDs may appear in logs and traces, never in metric labels.

**Approved fixtures:** pinned public datasets and static test fixtures listed in `bench/datasets.yaml` and `tests/fixtures/`, with licence approval. These may be stored. Anything **produced** from them at run time (rendered prompts, token IDs, model outputs, tool arguments, reasoning text) may not.

**Everything else** derived from a request or a response is content and is never persisted, in any environment.

### 16.2 Controls at each producer (before stdout, files or exporters)
A collector can't undo a write that already happened, so every control is at the producer.

| Producer | Control |
|---|---|
| Engines | Request logging off (verify each runtime's flag; vLLM's request logging is opt-in in recent versions, confirm in the pinned one). Log level `INFO`, and E11 proves no content at that level. Engine error bodies are never logged by the ingress (below). |
| Engine process | Core dumps off: Bottlerocket's OCI default resource limit for core file size is 0 (`settings.oci-defaults.resource-limits`; verify the key), because the exec-form command has no shell for `ulimit`; Bottlerocket sets `kernel.core_pattern` to discard (`settings.kernel.sysctl`); kdump is disabled on GPU nodes if the variant supports it (verify), so a kernel panic never writes host memory (KV offload, sleep backups) to disk. Structured-output disk caches off (`VLLM_V1_USE_OUTLINES_CACHE=0`, and each runtime's equivalent); `HOME` and `XDG_CACHE_HOME` are in E11's sinks. `terminationMessagePolicy: File` (never `FallbackToLogsOnError`). Watchdog and debug dumps off (14.3). Disk-backed `emptyDir` survives container restarts, so engines write only non-content data there (compile caches, verified by E11). |
| Ingress | Access log format: allow-listed fields only, no bodies, no query strings, no free-text headers. Body tap and debug logging disabled. Engine error messages are replaced with the platform error contract (8.11) and are never logged or returned. The `baggage` header is stripped. |
| Admission plugin | Logs allow-listed metadata only. The PII rehydration map lives in request memory and is never logged (8.4). Rendered prompts are never held after sizing. |
| EPP | Log level `info` with request logging off (verify the flag). The KV-event index holds token IDs in memory only (12.3) and is never logged, dumped or exported. |
| llm-d routing sidecar | Logs status and timing only (verify the log fields for the pinned version). |
| adapter-sync, operator | Log object names, release IDs and digests only; never request data (they never see any). |
| Renderer | Returns counts only. Logs status and timing only. |
| Tracing | GenAI content capture disabled at the source (ingress and engine options; verify names for the pinned versions). The collector runs an **allow-list** processor that drops every span attribute, event and resource attribute not on `observability/trace-attributes.yaml`. A deny-list alone isn't sufficient. |
| Metrics | `metric_relabel_configs` drop every label not on `observability/metric-labels.yaml`. |
| Kubernetes | No content in events, annotations, ConfigMaps or termination messages. |
| CI | Tests use synthetic markers and compare digests, not texts. pytest runs with `-p no:cacheprovider --show-capture=no` and custom assertion messages that print digests. Only allow-listed JSON summaries are saved as CI artifacts. |
| Effective configuration dumps | Recorded with results (F21), checked by E11 to contain no request bodies or credentials. |

### 16.3 Benchmark outputs
GuideLLM's JSON and YAML outputs include request data by default, so:
- Run GuideLLM with request sampling disabled (`--metrics kind=generative,sample_size=0` in 0.8.1; verify the option in the pinned version) and write outputs only to a memory-backed `emptyDir` (`medium: Memory`, size limit 1 GiB) in the benchmark Job.
- `task bench-sanitise` (a `jq` projection) reads that output and writes `results.json` containing only fields in `bench/result-schema.json`: per-request arrival, first-token, first-visible-answer, last-token and end times, token counts, status, class, scenario, pool and seed, plus aggregates. No text, no token IDs.
- Only `results.json` and the effective configuration are uploaded to `s3://<bucket>/bench-results/<campaign>/<run>/`. The Job's memory volume disappears with the pod.
- Every other benchmark tool used (vLLM, SGLang and TensorRT-LLM bench clients) passes the same E11 check before use. A tool that can't run without writing generated text to disk isn't used.

---

## 17. Security

### 17.1 Network
- VPC CNI NetworkPolicy enforcement in **strict** mode (verify the add-on configuration key and value; standard mode allows traffic until policies are reconciled). E11 tests that pods start correctly under strict mode with all boot dependencies allowed.
- Default deny for ingress and egress in `inference-ingress`, `inference`, `inference-system`, `bench` and `platform`.
- **Strict mode applies default deny to every pod in the cluster, CoreDNS included**, so every namespace needs explicit allow policies, not only ours: `kube-system` (CoreDNS to the VPC resolver and API server; Karpenter to the EC2, SQS, SSM, pricing and STS endpoints and the API server; the AWS Load Balancer Controller to the ELB and EC2 endpoints; the EBS CSI controller to EC2), `gpu-monitoring`, `cert-manager`, `external-secrets`, `argocd` and `keda`. They are rendered in `platform/network-policies/`. If the strict-mode key can't be verified for the pinned VPC CNI add-on, use standard mode and record in ADR 0023 that a new pod is unrestricted until its policy is reconciled; E11 then tests traffic from a pod in that window.

| From | To | Port and purpose |
|---|---|---|
| Company gateway (through the internal NLB, VPC CIDR source) | Ingress | 443 (mTLS) |
| Ingress | Admission plugin | ext_proc gRPC (TLS, 17.3) |
| Ingress | EPPs | ext_proc gRPC (TLS) |
| Ingress | Engine pod sidecars | 8443 (mTLS), generation |
| Ingress, admission plugin | ElastiCache (if used, 2.3) | 6379 (TLS) |
| Admission plugin | Renderers | HTTP, counts only |
| Admission plugin | Company guardrail and PII components | as discovered (3.6) |
| Admission plugin, ingress | Kubernetes API | 443 (platform API objects, Mode B status) |
| EPP | Engine pod sidecars | 8002, metrics and health |
| EPP | Kubernetes API | 443 (pods, InferencePools, objectives) |
| Their pool's EPP replicas | Engine pods (pools using KV events) | 5557 (KV event subscription, 12.3) |
| Decode pods (llm-d routing sidecar) | Prefill pods of the same pool | 8443 (mTLS), NIXL side channel 5600 and UCX data ports (11.2) |
| Multi-node members | Members of the same instance | all TCP (NCCL, 11.4) |
| Operator (Mode B) | Engine pod sidecars | 8444 (mTLS), management; 8002 (`/adapters`, `/metrics`) |
| Operator (Mode B) | EPP | metrics port (queue demand, 13.3) |
| Renderers | S3, STS and EKS Auth VPC endpoints | 443 (tokenizer and template files from the sealed release) |
| Operator, KEDA | Prometheus, Kubernetes API | 9090, 443 |
| Prometheus | Ingress, admission plugin, EPPs, engine sidecars (8002), renderer, operator, DCGM, KEDA, Karpenter | metrics ports |
| Engines, adapter-sync, init containers | S3, STS and EKS Auth VPC endpoints; Pod Identity agent 169.254.170.23 | 443, 80 |
| Shared slot pods (`lease-wait` init container) | Kubernetes API | 443 |
| All | CoreDNS | 53 |
| Telemetry agents | Company log and trace endpoints | as discovered |
| Load generator | Company gateway endpoint (as discovered, 3.6), or the NLB address with the dev test identity (8.2) | 443 |
| Load generator and test identity (**dev-only**, campaign windows; F15 exception) | Engine pod sidecars | 8443 (mTLS with a test client certificate), direct-to-pool measurement |
| Kubelet (node IPs) | Engine pod sidecars | 8002, probes |
| Prometheus | Kubelets (node IPs) | 10250 |
| Kubernetes API server | KEDA metrics server, cert-manager, Karpenter, operator (Mode B CRD validation, if it serves a webhook) and other admission webhooks | webhook ports |
| Ingress controller | Ingress data plane | xDS |
| Argo CD | GitLab | 443 |
| External Secrets, cert-manager | Company secret store and PKI endpoints | as discovered |
| Alertmanager | Team alert channel endpoint | 443 |

- A request to an engine, EPP or operator from any other pod times out (test). The dev-only policy is rendered only while `environments/dev/campaign.yaml` marks a window open.
- **Load generator path:** in dev, the company gateway may not be reachable from the `bench` namespace. The ingress then accepts, in campaign windows only, a dev test identity presented by the load generator, which the admission plugin maps to synthetic tenants. Phase 0 records which path applies (3.6); E5 states which one each result used.

### 17.2 Engine authentication and route surface
- Generation reaches an engine only through its sidecar's mTLS listener (12.9), which accepts the ingress's certificate identity (decode pods of the same pool on prefill pods, and in dev campaign windows the test client's).
- Lifecycle operations reach an engine only through the management listener (12.9), which accepts only the operator's identity.
- Health and metrics are on the sidecar's separate listener, carry no content and need no credential.
- **Route enumeration test** (`tests/security/test_routes.py`): list every path the engine registers (for vLLM from `/openapi.json` in the sandbox; for others from their documented routes plus a path probe). From a pod with Prometheus's identity, call each path on both sidecar listeners. Pass if every path returns 404 or a TLS failure, except the `ops` routes on 8002. Then call the generation routes on 8443 with a certificate that isn't the ingress's, and the management routes on 8444 with one that isn't the operator's: both handshakes must fail. vLLM's development endpoints (`/sleep`, `/collective_rpc` and others enabled by `VLLM_SERVER_DEV_MODE`) must be unreachable on 8443 and 8002.
- Engines run with docs and OpenAPI endpoints disabled in qualified pools.

### 17.3 Encryption in transit
- Company gateway → ingress: mTLS with company certificates (cert-manager and the company issuer); the ingress verifies the company gateway's SAN (8.2).
- Ingress → admission plugin and EPP: TLS with certificate verification. The EPP's serving certificate is issued by cert-manager from the platform CA (not the chart's self-signed default), and the ingress trusts that CA. No `insecureSkipVerify`. If the pinned ingress can't take a CA for ext_proc upstreams, ADR 0012 records the gap and the EPP listener is reachable only from ingress pods (NetworkPolicy).
- Ingress → engine: mTLS from the ingress to each pod's sidecar (cert-manager certificates, SAN-checked), then plaintext on the pod's loopback interface. E5 measures the overhead. If the pinned ingress can't present a client certificate to InferencePool upstreams, the sidecar instead checks a bearer token mounted from a Secret, using Envoy's RBAC header match over the same TLS listener. If it can't originate TLS to InferencePool endpoints at all, the sidecar's generation listener accepts plaintext only from ingress pods (NetworkPolicy) with the same bearer-token check, and the report records the missing encryption as a production finding (ADR 0012).
- Decode → prefill (llm-d routing sidecar to the prefill pod's generation listener) and operator → management listener: mTLS, SAN-checked.
- **Non-HTTP traffic** (NIXL KV transfer, NCCL between multi-node members, KV events to the EPP) has no application-layer encryption. It is permitted only if Phase 0 confirms Nitro in-transit encryption between the instance types and the security owner records acceptance (3.13). Otherwise P/D and multi-node are limited to one node in the PoC and the report states the production requirement.
- Certificate rotation for the ingress, EPPs, sidecars and operator is tested under load in E10: no failed requests.

### 17.4 Images and supply chain
Approved base images; images by digest only; SBOM (`syft`) and scan for every image including third-party runtime images; cosign signature verification at admission if the company runs a signing service. Critical findings above the policy threshold block use.

### 17.5 Pods and nodes
- Pod Security Admission `restricted` everywhere except `gpu-monitoring`, which runs the DCGM exporter (`privileged`, documented exception).
- Engines non-root, `allowPrivilegeEscalation: false`, seccomp `RuntimeDefault`, writable `emptyDir` for `HOME`, `XDG_CACHE_HOME` and runtime cache directories. If a runtime can't run non-root, it needs a scoped exception (escalate).
- `automountServiceAccountToken: false` on engine pods, except shared slot pods, whose `lease-wait` init container reads one `Lease` with a token projected only into that container.
- No `hostPath` volumes anywhere in `inference` (warmup uses snapshots, release artifacts and `emptyDir`, 13.4).
- `VLLM_SERVER_DEV_MODE=1` is set only on shared pools, and only together with the management listener (12.9).
- Bottlerocket: IMDSv2 hop limit 1, no SSH, admin container disabled unless policy allows it, encrypted EBS.

### 17.6 Identity and least privilege
- Model reader role: `s3:GetObject` on `releases/*`, `s3:ListBucket` restricted by `s3:prefix` to `releases/`, `kms:Decrypt` if needed. It can't list or read other prefixes.
- Bench writer role: `s3:PutObject` on `bench-results/*` only.
- adapter-sync uses the model reader role (read-only on `releases/*`).
- Operator (Mode B): Kubernetes RBAC as in 6.13; no AWS role.
- Admission plugin: read on the platform API kinds it uses, read on its scope-key Secret; an ElastiCache user with access to its key prefix only.
- Publisher, verifier and signer roles as in 15. Add-on roles (EBS CSI, Karpenter, External Secrets) are listed with their policies in `infra/cfn/`.
- Workload identity is tested with the real restrictive policies, through the VPC endpoints and proxy exclusions, including credential refresh during a long load (E10).

### 17.7 Audit
EKS control-plane audit logs on. CloudTrail is managed by the company.

---

## 18. Observability and SLOs

### 18.1 Production SLIs (F20)
| SLI | Definition |
|---|---|
| **Completion availability** | Protocol-complete successful outcomes ÷ eligible logical requests. Counted as failures: platform saturation (`capacity_exhausted`), upstream failure, timeout and interrupted streams. Excluded from the denominator: caller cancellation, invalid requests and genuine tenant quota denials (reported separately). |
| **User-perceived latency** | Reported separately: receipt to first model token; receipt to first visible answer token (after any reasoning); receipt to first usable tool call; receipt to terminal event. Streaming and buffered responses are distinguished. |
| **Decode smoothness** | Per-request time per output token for outputs with at least 2 measured tokens; p99 inter-chunk gap; stall fraction (share of requests with any gap above 2 s). One-token and empty results are counted separately. Chunk counts never substitute for token counts. |
| **Joint SLO attainment** | Share of eligible requests that complete **and** meet every applicable latency and protocol criterion **on the same request**. |
| **Goodput** | SLO-compliant completions per second at the stated arrival mix; also per GPU and as cost per 1,000 compliant completions. |
| **Capacity** | Highest sustained offered rate with the class objective met, bounded queues, acceptable quality and no uncontrolled preemption. Raw and uncached prompt tokens per second and generated tokens per second are reported separately. |

Two marginal pass rates of 99% can produce a joint rate of 98% when their failures are disjoint, so joint attainment is never derived by multiplying rates or comparing percentiles.

### 18.2 Content-free completion event (admission plugin, ADR 0004)
- **Emitted by:** the admission plugin, which already sees the response stream to meter tokens (8.10).
- **Per request, it increments** `platform_request_outcomes_total{alias, adapter, lane, pool, class, priority, outcome, slo_met}` (`adapter` is the adapter alias from a finite `AdapterSet`, or empty) and observes `platform_ttft_seconds`, `platform_time_to_visible_answer_seconds`, `platform_time_to_first_tool_call_seconds`, `platform_tpot_seconds` and `platform_max_gap_seconds` with the same labels except `outcome` and `slo_met`. Histogram buckets include every class target as an edge.
- `outcome` ∈ `complete`, `client_cancelled`, `invalid`, `not_entitled`, `quota_exceeded`, `capacity_exhausted`, `upstream_error`, `first_token_timeout`, `timeout`, `interrupted`. `slo_met` is `true` only for `complete` requests meeting every criterion of their class.
- `class` includes `prefill_ahead` (8.7), which no customer SLO counts. No IDs, no content, no free text in any label. The event uses the engine's token counts when the final usage chunk is present and the admission plugin's own count otherwise, and never counts an interrupted stream as successful.
- **Removal criterion:** retire it if the ingress emits per-request joint outcomes natively.
- The ingress's native GenAI latency metrics (with `x-workload-class` mapped through its request-header metric attributes) remain as diagnostics.

### 18.3 Workload classes and targets
| Class | Typical use | TTFT target | TPOT target | Other criteria | Objective |
|---|---|---|---|---|---|
| `interactive` | Chat, Q&A, structured output | 1.0 s | 60 ms | Valid structured output where requested | 99% |
| `coding` | Code generation and edits | 1.5 s | 60 ms | | 99% |
| `reasoning` | Thinking on | 2.0 s (first model token) | 60 ms | Visible answer within 60 s; terminal event within 300 s | 99% |
| `multimodal` | Requests with images | 2.0 s | 60 ms | | 99% |
| `long_context` | Uncached prompts above 32k | Per model and length bucket, frozen before E3 (below) | 80 ms | | 99% |
| `long_context_cached` | Stable long prefixes (system prompts, documents sent ahead) | 1.0 s | 80 ms | | 95% |

`long_context` TTFT targets, frozen now as 1.5 × the pre-registered estimate P7 (19.2), rounded up, so E3 measures against them rather than setting them:

| Model | 32k | 128k | 256k |
|---|---|---|---|
| `general-small` | 9 s | 56 s | 167 s |
| `general-large` | 13 s | 65 s | 171 s |

- Classes are set by the admission plugin (8.7). Naturally slower long traffic never consumes an interactive error budget.
- Targets are frozen independently of any candidate's benchmark. A slower release doesn't move them.
- For `long_context_cached`, the 95% objective is the app-level figure including misses. If 98% of warm requests meet 1 s and no cold ones do, meeting 95% overall needs at least 95 ÷ 98 ≈ 96.94% of requests to be warm. A token hit rate can't prove this: one 100k-token hit and 99 misses of 100 tokens each give about 91% token hits but only 1% request hits. Request-level hit share is measured directly (E2).

### 18.4 SLOs as code
Sloth `PrometheusServiceLevel` resources rendered by the chart per alias, lane and class: completion availability and joint attainment from `platform_request_outcomes_total`. Windows: a 28-day budget (custom period windows; Sloth's defaults are 30 days); burn-rate pairs 5m/1h and 30m/6h (fast), 2h/1d and 6h/3d (slow). If Sloth is unavailable, hand-written rules with the same windows. The rules are rendered and tested with `promtool` so they are ready for staging and prod. GPUs run only in campaign windows in the PoC, so Q5 is judged from the benchmark confidence bounds (19.4), and burn alerts are exercised by the drills, not by a 28-day budget.

### 18.5 Alerting pipeline
- Alertmanager enabled (1 replica in dev) in `platform`, routing to the team's dev alert channel. An always-firing `Watchdog` alert shows the pipeline is alive.
- In dev, alerts are tickets except one page: any data-handling test hit (security incident).
- Absence alerts for every scrape target (ingress, admission plugin, EPPs, engines, adapter-sync, renderer, operator, DCGM, KEDA, Karpenter) and for partial scrape coverage of a pool (`count(up{pool=...}==1) < expected`).
- Every alert has a `runbook_url`.

| Alert | Condition |
|---|---|
| `SLOFastBurn`, `SLOSlowBurn` | Per alias, lane and class (18.4) |
| `PoolNotReady` | Ready base replicas below `base` for 5 minutes |
| `PoolAllNotReady` | No ready replicas for 2 minutes |
| `EngineNoProgress` | Running requests above 0 while the engine's per-step counter (`stepTokens`, 6.3) doesn't increase for 2 minutes. For a runtime without a per-step counter, the window is 2 × the longest legitimate uncached prefill measured in E3. |
| `EngineCrashLoop` | More than 2 restarts in 1 hour |
| `EngineFalseRestart` | Any liveness restart while the pod's token counters were increasing in the previous 2 minutes (flags probe mistuning) |
| `ScalerUnknownDemand` | KEDA scaler errors or empty demand for 3 polling intervals |
| `PartialScrape` | Any pool with fewer ready targets than ready pods |
| `ColdStartOverBudget` | New pod Ready later than the measured p95 × 1.2 |
| `GPUPendingLong` | Pending GPU pods for 15 minutes |
| `XIDErrors` | Any XID from DCGM |
| `GPUOutsideCampaign` | GPU nodes running outside a campaign window (7.9) |
| `DataHandlingHit` | Any canary hit (page) |
| `OperatorDown` | No ready operator replica for 2 minutes (Mode B) |
| `SharedGpuDoubleAwake` | More than one awake engine on a shared node (13.3) |
| `SharedContention` | `platform_shared_contention_total` rising for 10 minutes |
| `AdapterSyncFailed`, `AdapterLoadFailed` | Any failure (10.6) |
| `InstanceIncomplete` | A multi-node instance not fully ready within its gang timeout (7.3) |
| `PDTransferFailures` | KV transfer failures or local-prefill fallbacks above 1% of disaggregated requests for 10 minutes |
| `KVEventsStale` | No KV events from a ready pod for 5 minutes on a pool using precise routing (12.3) |

### 18.6 Retention and storage
- Prometheus local retention **14 days**, on encrypted gp3 PersistentVolumes, starting at 100 GiB and resized from measured usage after the first week.
- Remote-write to the company long-term store if required. KEDA queries the in-cluster Prometheus.
- Logs follow the company retention policy through the required log agent.

### 18.7 Signals and dashboards
- **Engine** (`platform:*` series, 6.12), **GPU** (DCGM: `DCGM_FI_PROF_DRAM_ACTIVE`, `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`, `DCGM_FI_PROF_SM_ACTIVE`, power, clocks and throttle reasons, framebuffer, XID, PCIe bytes; never `DCGM_FI_DEV_GPU_UTIL` as a saturation signal), **EPP** (picks per endpoint, flow-control queue by band, rejections, fail-open events, leader changes, P/D decisions, LoRA affinity hits, KV-event index size), **ingress and admission plugin** (18.2 plus native GenAI metrics, renderer latency, over-routing), **features** (adapters loaded per pod and adapter swaps; P/D transfer time and fallbacks; sleep, wake and contention per shared node; instance starts), **control loops** (KEDA, HPA desired versus ready, NodeClaims, Pending pods, operator reconcile errors), **cost** (instance-hours per pool from node labels).
- **L0** per alias and lane: SLO status and budget, completion availability, joint attainment, goodput, cost per 1,000 compliant completions.
- **L1** per component: rate, errors, latency, saturation.
- **L2** per pool, role, pod and GPU: queue by band, running, KV usage, preemptions, prefix hit token and request ratios, offload hits, step time, cold-start phases, probe failures and restarts.
- Upstream dashboards are vendored as JSON with source and version. Only L0 and the `platform:*` panels are ours. Nobody edits dashboards in the UI.

### 18.8 Cost
Pool cost per second = the pool's instance-hours (from node labels and Karpenter metrics) × the company price per instance-hour ÷ 3,600. `platform:cost_per_1k_compliant` = pool cost per second ÷ compliant completions per second × 1,000. Reports include idle base capacity, system nodes, cross-AZ traffic and failed work, plus a no-traffic case, and separate long-prefill, cached and decode-heavy mixes. Output-token cost is kept for comparison.

## 19. Qualification programme

### 19.1 Campaigns
GPU time runs in campaign windows. Each campaign has a plan in `docs/campaigns/<id>.md`: the pools it runs, the experiments, peak vCPU against 7.6, planned GPU hours and an exit report. The platform owner approves each plan (2.4, cost). Pools are parked outside windows (7.9).

| Campaign | Experiments | Pools | Peak vCPU |
|---|---|---|---|
| C0 Bring-up | Step 3 | `bringup` | 8 |
| CB Build | Steps 5 to 12 | `bringup` plus every core pool at 1 base replica, two revisions per lane for the identity test | 248 |
| C1 Small model | E1, E2, E3, E4, E10 on `general-small` | small standard and long, base | 48 |
| C2 Large model | E1, E2, E3, E4, E10 on `general-large` | large standard and long, base | 192 |
| C3 Platform behaviour | E5, E6, E7, E8 | all core base pools, bursts (Spot drill pool uses Spot quota) | 384 |
| C4 Runtimes and levers | E9, E12 | conformance pools (32), A10G pools (56), `general-large` lever pools (96), `general-small-fp8kv` (16), `general-large` standard base (96) | 296 |
| C5 Release | Canary tests (15.12), E8 repeats | one alias, stable and candidate | 384 |
| C6a Features: adapters, KV tiers, sharing | Steps 14 and 16; E13, E15, E16 | `conformance-lora` (32), shared slot group (32), `general-small` long base (32), `general-small` standard base (16), headroom placeholders for E16 (one g6.2xlarge and one g6.4xlarge, 24), one cold-node start for E16 (g6.2xlarge, 8) | 144 |
| C6b Features: P/D and multi-node | Step 15; E14 | `general-small` P/D (32), `general-large` P/D (96), `general-moe` instance (96), aggregated baselines at the same GPU count: `general-large` standard base (96) and `general-small` standard base (16) | 336 |

E11 (data handling and isolation) runs at the start of every campaign and on every chart, ingress, operator or runtime change inside one. Lever pools in C4 have their own aliases (5.5): `general-large-fp8` and `general-large-mtp` at one replica each beside the BF16 pool, and `general-small-fp8kv` for the long lane. During CB only, lanes run 1 base replica; F16's two-replica rule applies from C1. No campaign exceeds 384 vCPU (7.6).

### 19.2 Pre-registered predictions
Computed before any measurement from the public configs (1.5) and L4 datasheet peaks, so results can confirm or refute a stated expectation. **Method:** prefill FLOPs = 2 × parameters × new tokens + 4 × full-attention layers × attended token pairs × query heads × head dim, at 50% of peak FLOPs. Decode = bytes moved per step (weights per rank, KV per rank and, where stated, linear-attention state) ÷ bandwidth, at 70% of peak. All-reduce and kernel effects are excluded unless stated. These are estimates, not results.

| # | Prediction | `general-small` (1 × L4) | `general-large` (4 × L4, TP=4) | Expectation |
|---|---|---|---|---|
| P1 | HBM left after weights and one 262,144-token sequence (budget 19.8 GiB per GPU at 0.90) | 19.8 − 8.4 − 8.0 ≈ 3.4 GiB | 19.8 − 13.3 − 4.0 ≈ 2.5 GiB per rank (12.5 GiB text weights plus about 0.8 GiB vision encoder if replicated) | **Marginal.** Activations, CUDA graphs, linear-attention state and the vision encoder must fit in this. One maximum-length sequence at a time. |
| P2 | Four sequences at maximum length simultaneously | needs 32 GiB of KV | needs 16 GiB per rank | **Impossible.** `maxNumSeqs: 4` is a scheduler slot count. The engine admits a sequence only when its KV blocks fit, and the EPP queue bounds the wait (E3 tests this overflow policy). |
| P3 | Cached 35k prefix + 2k new tokens, compute only | about 0.44 s | about 0.58 s, plus about 4 GB of all-reduce traffic per GPU over PCIe (about 0.2 to 0.4 s) | Small: **likely** under 1 s at p95 when the hit is GPU-resident and the queue is short. Large: **marginal**. |
| P4 | Same with 0.5k new tokens | about 0.11 s | about 0.14 s plus all-reduce | **Likely** for both. |
| P5 | Restore one 35k prefix from host RAM over PCIe Gen4 (about 20 GB/s effective) | 1.07 GiB, about 55 ms | 0.53 GiB per rank, about 30 ms | **Likely** within budget. |
| P6 | Uncached 35k prefix | about 6.2 s | about 8.8 s | A miss never meets 1 s. App-level 95% needs at least 96.94% of requests to be warm (18.3). |
| P7 | Uncached 32k / 128k / 256k | about 5.7 s / 37 s / 111 s | about 8.2 s / 43 s / 114 s | `long_context` TTFT is seconds to minutes before any queueing. Targets in 18.3 are 1.5 × these. |
| P8 | Interactive TPOT, batch 1, short context | about 40 ms | about 64 ms, plus 3 to 5 ms all-reduce | Small: **likely** at low concurrency. Large: **unlikely** to meet 60 ms without FP8 weights or speculative decoding (E12). |
| P9 | Interactive TPOT, 64 concurrent sequences of 2k context, including FP32 linear-attention state read and written each step (64 × 48 MiB) | about 76 to 91 ms | | Small: the 60 ms target binds at about 24 concurrent sequences, so `C_star` for `interactive` is about 24, not 64. |
| P10 | Long-lane TPOT at 256k depth | about 81 ms | about 84 ms | **Unlikely** at maximum depth; likely at 32k to 128k. |
| P11 | Engine step time, 2,048-token chunk at 256k context | about 1.5 s | about 1.3 s | Bounded steps make probe budgets safe (14.2). An 8,192-token chunk takes about 5.8 s on the small model. |
| P12 | Linear-attention state per sequence (FP32) | 48 MiB | 144 MiB total, 36 MiB per rank | At 64 sequences, the small model reserves about 3 GiB for state: the engine log is authoritative (E4). |

**Projections for the report (not PoC measurements):** an uncached 256k prompt on `general-large`-sized compute would take about 38 s on 4 × L40S and about 7 s on 8 × H100 SXM at the same efficiency, before communication cost. FP8 weights halve decode bytes per rank (P8 becomes about 32 ms at 70% bandwidth), subject to the quality gate (E12).

**Feature predictions** (same method; network transfers at 70% of the AWS "up to" link speed until 3.13 measures it; PCIe Gen4 at about 20 GB/s effective):

| # | Prediction | Estimate | Expectation |
|---|---|---|---|
| P13 | Wake from level-1 sleep (weights from pinned host RAM to HBM) | `bringup` about 0.09 s; `general-small` about 0.45 s; plus re-allocating the KV cache and any graph state (measured) | **Likely** within Q16's 2 s including the request's own TTFT, when the GPU is free. Switching from another awake model adds that model's sleep (about the same again). Level-2 wake reloads weights from NVMe: about 6 s for `general-small`, so **unlikely** within 2 s |
| P14 | GPU memory reserved for adapter slots, 7B-class conformance model, all linear layers | 4 slots at rank 16: about 0.31 GiB; at rank 64: about 1.25 GiB | A 7B BF16 model leaves about 6.3 GiB of a 19.8 GiB budget before activations: rank 16 costs about 5% of that, rank 64 about 20%. `maxRank` matches the largest adapter (16 for the test adapters), and 1.5's KV rule counts the reservation |
| P15 | Loading one rank-16 adapter (about 84 MB) | Host cache to GPU: about 4 ms. Local NVMe to GPU: tens of ms. Sealed store to the pod (adapter-sync): about 0.4 s at 200 MB/s | First request for a host-cached adapter adds milliseconds; a new release becomes routable within the activation window (10.4) |
| P16 | 8 adapters in use on a 2-pod pool with `maxLoras: 4` | With affinity, each pod serves about 4 distinct adapters and swaps rarely. Without it, each pod sees all 8, steps are limited to 4 distinct adapters, and requests wait for slots | **Affinity needed** for Q13's 20% bound. E13 measures both |
| P17 | P/D KV transfer (full-attention KV plus linear-attention state), several TCP flows | 2,048 tokens: about 54 ms (small, 25 Gbps), 82 ms (large, 40 Gbps). 35,000 tokens: about 0.55 s small (1.37 s at 10 Gbps), 0.70 s large; on one 5 Gbps flow about 2.7 s and 5.6 s | Transfer is far cheaper than recompute (P6) but adds to TTFT. P/D on TCP pays off only if decode TPOT under mixed load improves joint attainment (11.3) |
| P18 | `general-moe` across two g6.12xlarge (PP=2, TP=4) | Weights about 8.4 GiB per GPU, leaving about 11 GiB before activations; KV 20 KiB per token in total; pipeline activation per 8,192-token chunk about 32 MiB (about 10 ms at 40 Gbps), against about 1.3 s per chunk if tensor parallelism crossed nodes; batch-1 decode about 7 ms of weight reads plus network latency | **Likely** to serve with TPOT under 40 ms at low concurrency. Throughput depends on pipeline occupancy (E14) |
| P19 | Cold start of a `general-small` replica | Cold node: EC2 launch and node ready 60 to 90 s, image pull 50 to 100 s (depends on image size and mirror throughput, 3.9), weight load about 10 s, compile and graph capture 30 to 60 s: about 150 to 260 s. Warmed node (placeholder node, pre-pulled image, sealed compile cache): about 15 to 30 s | Q16's 50% reduction **likely**. E8 and E16 replace these numbers |

### 19.3 Experiments
Each experiment lists its question, procedure and pass criteria. E1 to E12 cover core serving; E13 to E16 cover the features in 10 to 13. A failure is recorded with its limiting factor and the change that would close it.

**E1 Single-replica characterisation (per profile).** Concurrency and arrival-rate sweeps for each class mix on one replica. Outputs: TTFT, time to visible answer, TPOT, step time and KV usage against load; `C_star` per class (the highest concurrency meeting the class objective); maximum sustainable rate. Effective configuration recorded (F21).

**E2 Cached-prefix fast path (Q2).** Prefixes of 35,000 tokens with suffixes of 32, 512 and 2,048 tokens. Cases: cold, GPU-warm, host-restored, partially shared, evicted, after restart. Active prefixes per replica: 1, 20 and 40. Two replicas, then a zone loss and a canary transition. Routing modes: no affinity, approximate affinity, event-driven affinity where the runtime publishes KV events (E15 extends this). Report p50, p95 and p99 per case and the request-level warm share. Includes the stable-prefix test through the full ingress path (12.8) and offload sizing (7.8) with measured RSS. Before enabling the runtime's hybrid-model prefix-caching options (checkpoint granularity, match units), test correctness and memory overhead on the actual Gated DeltaNet backend. **Pass:** GPU-resident p95 under 1 s at the stated load; app-level figure reported with misses included.

**E3 Long context (Q1, Q4).** Admission at the exact limits (8.11). Concurrency at 32k, 128k and 256k until memory or latency limits. Uncached TTFT per bucket (32k, 128k, 256k). Chunk-budget sweep (1,024 to 8,192) measuring step time, TTFT and co-batched TPOT; choose the largest budget with p100 step under `B / 4` (14.2). Decode TPOT at depth. Compare request-count and token-backlog scaling signals (9.5). Quality at length (19.5). Overflow policy: three concurrent 200k-token requests on one long-lane replica must wait in the EPP or engine queue (the engine admits a sequence only when its KV blocks fit) without a preemption storm or an out-of-memory failure. Then compare a 64k and a 128k profile against 262k for the same traffic: published profiles are the largest that pass quality and latency, and the report recommends which to run in production. **Pass for Q1:** a 262,144-token request (with its reserved generation) completes, passes the long-context quality checks, and doesn't destabilise co-resident requests.

**E4 Memory budget.** For each profile: engine-reported KV capacity in tokens, maximum concurrency at the profile's limit, linear-attention state reservation, encoder reservation, host RSS, pinned and shared memory. Confirms or corrects P1, P2 and P12. `docs/capacity/hbm-<profile>.md` records the figures.

**E5 Mixed load, goodput and SLO attainment (Q3, Q5).** Open-loop arrivals with the production-like class mix through the real ingress, including the 2k to 32k range, one disproportionately busy tenant, slow readers, cancellations, client retries (with SDK retries disabled), and an engine failure during streaming. Split into: interference **within** a pool (tunes the standard lane's chunk budget with mixed lengths) and isolation **between** pools (simultaneous arrivals to both lanes through the ingress). Measures ingress overhead (same scenario with and without the ingress from the test identity), renderer latency, and upstream TLS overhead. **Pass:** the 95% lower bound of joint attainment per class meets its objective at the stated offered load (19.4).

**E6 Overload and EPP failure (Q9).** Define the protected envelope (critical arrival rate within reserved capacity). Run 2× offered load with critical traffic inside the envelope: critical meets its objective; `sheddable` takes the rejections. Then exceed critical capacity: rejection is bounded and fair across tenants. Repeat with the EPP leader killed, with all EPP pods deleted, and with Prometheus down (scaling holds its current state; nothing scales in on unknown demand). Measure active-passive EPP failover with hot prefixes and queued streams; compare active-active only if active-passive fails a condition. **Pass:** every condition above, with no liveness restarts under full load.

**E7 Availability (Q6).** Kill a pod; drain a GPU node; cordon and drain every GPU node in one AZ (FIS where allowed); Spot interruption on the drill pool. Measure the protected envelope with one surviving base replica per lane, recovery time, and in-flight outcomes by cause (14.6). **Pass:** service continues from the surviving zone within the measured envelope; no outcome is misreported.

**E8 Cold start (Q7).** At least 10 scale-out events per profile from arrival to first useful token, broken into phases: scrape, KEDA poll, HPA, NodeClaim, EC2 launch (including insufficient-capacity errors), node ready, image pull, weight load, compile and graph capture, readiness, EPP discovery, first token. Compare the streamer and the verified local copy (15.5); test the sealed compile cache (13.4, only if E11 finds no content in it); E16 adds the warmed-node comparison. Report distributions, including failed starts.

**E9 Runtime conformance (Q8).** The conformance model (1.5) on vLLM, SGLang and TensorRT-LLM: the full contract in 6.4 (including the LoRA, sleep and KV-event items, each recorded as passed, failed or not supported; the P/D and multi-node items run on vLLM only, in E14, and are recorded as not tested for SGLang and TensorRT-LLM) plus E1 and E5 at the same serving limits and offered load, for a like-for-like goodput and cost comparison. Extended: `general-small` on SGLang and TensorRT-LLM on L4, recording whether each runtime supports the architecture on Ada at the pinned version. **Pass per runtime:** every contract test passes; the runtime is then eligible for the tuples it passed.

**E10 Lifecycle and loader (Q12).** `SIGSTOP` one worker rank under load and idle; kill a rank; drain an active long-lane stream longer than 300 s; disconnect while queued and mid-decode; stall a reader; long prefill at peak load. Measure endpoint convergence after pod deletion (adjust `preStop`). Rotate ingress, admission plugin, EPP, sidecar and operator certificates under load. Loader qualification (15.5). **Pass:** stalled ranks leave routing within the readiness bound and are recovered within the stall bound (14.3); queue slots and GPU sequences are released within 2 s of cancellation; no duplicate execution; no successful accounting for truncated streams; no restart of healthy peers.

**E11 Data handling and isolation (Q10, Q11).** Distinct synthetic markers for input, output (prompted to repeat a marker), tool arguments and reasoning. Paths: success, malformed request, timeout, cancellation, shed, engine failure, ingress failure, P/D transfer, adapter request, wake from sleep. Sinks: engine, ingress, admission plugin, EPP, routing sidecar, adapter-sync and operator logs (log platform API), traces, Prometheus series and labels, Kubernetes events and termination messages, container filesystems and `emptyDir` volumes (exec search), benchmark outputs, CI artifacts, the bench results prefix, sealed compile caches. A positive control (the marker written deliberately into an isolated in-memory fixture shipped through the same pipeline) proves each detector works. Missing access to any sink makes the result **inconclusive**, which blocks qualification. Isolation: identical prompts from two synthetic tenants (no cross-tenant hit in any cache tier), distinct images under the same client-supplied ID (stripped, no confusion), repeated same-tenant request (hit), release change (no hit across releases), base model versus adapter and adapter versus adapter (no hit), unentitled adapter (403); route enumeration (17.2); NetworkPolicy denials (17.1).

**E12 Hardware and software levers (conditional).** Run only for predictions or targets that failed:
- FP8 weights on g6 for `general-large` (`general-large-fp8`: dynamic quantisation in the runtime, or an approved FP8 checkpoint), for P8.
- FP8 KV cache on g6, for memory-bound long profiles (`general-small-fp8kv`).
- Multi-token prediction speculative decoding using the models' MTP layer (`general-large-mtp`), for P8 and P10: acceptance rate, verification cost and goodput across the concurrency range, not only at concurrency 1.
- A10G (g5) against L4 on the standard lanes of both PoC models (`a10g-tp1`, `a10g-tp4`): goodput per cost.
- Every lever passes the quality gate against BF16 (19.5) before any result counts.
- **g6e (L40S)** only as a requirement change (0.1): if Phase 0 shows it offered in the region and the platform owner approves the family for measurement. Otherwise the report uses the projections in 19.2.

**E13 LoRA adapters (Q13).** On `conformance-lora` with the three test adapters, plus five synthetic adapters derived from them (re-released copies under new names, so 8 distinct served names). Cases: an adapter released after the pool started (time from merge to first served request, with no restart); first request for an adapter that is host-cached, local-only and not yet synced; 8 adapters with a skewed popularity mix at the base model's E1 load, with and without LoRA affinity; unload during a stream; an adapter with the wrong base release (refused); an adapter alias the tenant isn't entitled to (403). Correctness: adapter outputs match each adapter's reference outputs (greedy, 20 prompts). Isolation: the same prompt through two adapters and the base model never shares a prefix hit (E11 rules). **Pass:** Q13, P15 and P16 confirmed or explained.

**E14 Prefill/decode and multi-node (Q14).** P/D: on `general-small` and `general-large`, the E5 mix and a long-prompt-heavy mix through the P/D pool and through an aggregated pool with the same GPU count. Sweep `decider.minUncachedTokens` (512 to 8,192) and the prefill:decode ratio (1:1 and 1:2 where quota allows). Measure TTFT, TPOT, joint attainment, transfer time against P17, and fallbacks. Faults: kill a prefill pod mid-transfer (the decode pod prefills locally or the request fails with a defined error; nothing hangs); block NIXL ports. Multi-node: `general-moe` start time across 5 placements (sets the gang timeout); greedy output against a single-node reference on 20 short prompts (the same release on one g6.12xlarge with a 4,096-token limit and `gpuMemoryUtilization` 0.95, which fits only because the context is tiny; run before the instance starts, on one of its nodes, so it uses no extra quota); kill the leader, then each worker, measuring time to a serving instance; partial placement (one node unavailable) ends with `InstanceIncomplete` and no stuck capacity after the gang timeout. **Pass:** Q14; P/D recommended per model only if it raises joint attainment at equal GPU count.

**E15 KV tiers and precise routing (Q15).** On `general-small` long (host offload) and standard (precise routing): host-restored hits against P5, including the linear-attention state (12.2); approximate versus KV-event routing on the same replayed traffic (20 and 40 active prefixes per replica, two replicas), measuring request-level warm share and TTFT; salt agreement between EPP and engine (12.3) by sending salted requests and checking predicted against actual hits; event loss (restart an engine, fail over the EPP) and recovery of the index. If a shared tier is approved (12.4), repeat with it. **Pass:** Q15; precise routing is made the default for a pool only if its warm share is higher at the same load.

**E16 Model sharing and warmup (Q16).** Shared slot group with `bringup` and `general-small-shared`: residual GPU memory of a sleeping engine (sets `gpuMemoryUtilization`, 13.2); wake latency with the GPU free and with the other model awake and idle, against P13; contention (requests for both models at once): no double-awake state at any sample of a 1 s probe; shed counts; 100 sleep and wake cycles with greedy output unchanged; operator killed while a wake is in progress (no double-awake, recovery when it returns). Warmup: 10 replica starts each on a cold node, a placeholder node, and a placeholder node with the pre-pulled data volume and sealed compile cache, broken into E8's phases, against P19. Mode A fallback: scale-to-zero first-token time. **Pass:** Q16.

### 19.4 Benchmark method and statistics
- **Open-loop arrivals** (Poisson, and BurstGPT inter-arrival times) for SLO results. Fixed-concurrency sweeps only for characterisation (E1). Closed loops hide queueing.
- **Warm-up** of 5 minutes excluded. Steady-state windows of at least 20 minutes. Three repeats per point with different seeds; any failing repeat fails the point.
- **Cache hygiene:** replace the pool between runs unless the scenario intends a warm cache.
- **Confidence:** a class passes when the one-sided 95% Clopper-Pearson lower bound of joint attainment is at or above its objective. Examples: 300 requests with 0 failures gives 99.01% (passes 99%); 1,000 with 4 failures gives 99.09% (passes); 1,000 with 5 failures gives 98.95% (fails 99%); 500 with 10 failures gives 96.63% (passes 95%). Zero failures in 100 still allows a true failure rate of about 3%; about 299 consecutive successes are needed to bound it below 1%. Correlated bursts need the longer windows and repeats above. `bench/analyse/` computes these bounds from the sanitised results only.
- **Load generator health:** CPU under 70% and rate attainment of at least 99%, or the run is invalid.
- **Every result records:** component versions and digests, the effective engine configuration and the startup log's memory and capacity figures, accelerator, driver, topology, scenario, seed, and campaign.
- The generator runs on `loadgen` nodes in the same VPC (5.6).

### 19.5 Quality evaluation
- lm-evaluation-harness against the ingress endpoint (`local-chat-completions`), with task configs and thresholds in `tests/golden/`.
- Suites: an approved offline general subset; structured extraction; tool continuation across turns; long multi-document synthesis with distractors and an evidence-position sweep; RULER at 32k, 128k and 256k.
- **Absolute floor for a first release** (no production reference exists): for each task the model card publishes a score for, the published score minus 3 points, reproduced with the same harness configuration. A reproduced score below the floor is treated as a serving defect (template, sampling, parser) until shown otherwise. Tasks without a published score (long synthesis, extraction, tool continuation) use the BF16 vLLM baseline from C1 and C2 as the reference for later comparisons, and the report states that no absolute floor exists for them. Later releases and levers must not regress beyond thresholds in `tests/golden/thresholds.yaml`.
- **Correctness of caching:** greedy decoding at batch 1 for 100 prompts, cold versus GPU-warm versus host-restored: outputs must match token for token. Any divergence is investigated and reported (numerical non-determinism is reported, not hidden).
- Effective lengths are verified after rendering. Unexpected truncation fails the test.

### 19.6 Datasets
`bench/datasets.yaml` pins every dataset by revision, with licence, split, columns and filter. CI checks licences against `bench/licences.yaml`. Datasets with unclear or non-commercial licences, or real user text, are not used. Datasets are mirrored through the artifact manager's Hugging Face remote, or downloaded on an approved egress host into `s3://<bucket>/bench-datasets/<name>/<revision>/`. If one can't be approved or mirrored, its synthetic fallback is used and recorded.

| Use case | Short bucket (standard lane) | Long bucket (long lane) | Class |
|---|---|---|---|
| Q&A and chat | `OpenAssistant/oasst2` first user turns | `THUDM/LongBench-v2` bucketed at 32k, 128k and 256k; RULER-generated QA at exact lengths | `interactive` / `long_context` |
| Coding | `likaixin/InstructCoder` | `princeton-nlp/SWE-bench_Lite_oracle` prompts by length | `coding` / `long_context` |
| Reasoning | `HuggingFaceH4/MATH-500`, `AI-MO/aimo-validation-aime` | LongBench-v2 hard items with thinking on | `reasoning` |
| Structured output | JSONSchemaBench schemas (verify dataset ID) | CUAD contracts into a fixed clause schema | `interactive` / `long_context` |
| Multimodal | `lmarena-ai/VisionArena-Chat` | `lmms-lab/DocVQA` pages, 2 to 4 images | `multimodal` |
| Multi-turn reuse | oasst2 conversation trees replayed by turn | long documents reused across 8 questions | `interactive` / `long_context` |
| Cached long prefix | | Synthetic 35k shared prefix per simulated app (1, 20, 40 apps) + 32 to 2,048 new tokens | `long_context_cached` |
| Mid-length gap | Synthetic and LongBench items from 2k to 32k | | `interactive` / `coding` |
| Burst arrivals | BurstGPT arrival times applied to chat prompts | | `interactive` |
| Speculative decoding | SPEED-Bench (E12 only) | | |

Production prompts are never used (F17). Synthetic length distributions are calibrated from the admission plugin's token-count metadata.

---

## 20. The decision report (`docs/report/poc-decision-report.md`)
The PoC's main deliverable. Every claim in it cites a qualification record (6.6) or a measurement, or is labelled as a projection.

### 20.1 Structure
1. **Summary:** which goals are reachable on g5/g6, for which tuples and loads; which aren't and why.
2. **Target table:** Q1 to Q16 per tuple: met, not met or inconclusive, with the evidence reference.
3. **Predictions versus results:** P1 to P19 (19.2), with the explanation for every miss of more than 25%.
4. **Limiting factors:** for each unmet target, the measured bottleneck (compute, memory bandwidth, HBM capacity, PCIe all-reduce, network throughput, software support, queueing) with evidence (DCGM profiling, step times, memory logs, transfer times).
5. **Gap closures:** for each unmet target, the options in order of cost and risk, with measured effect where E12 ran and projected effect otherwise:
   - configuration (profile limits, chunk budget, routing weights, replica counts, decider thresholds);
   - software levers (FP8 weights or KV, speculative decoding, another qualified runtime);
   - platform components needing approval (the operator and CRDs if Mode A applied; a shared KV tier; native gang scheduling);
   - hardware (higher-bandwidth GPUs, NVLink-class interconnect, RDMA or EFA networking for P/D and multi-node, more GPUs per replica, larger host memory);
   - product (a smaller published context limit, different class targets, prefill-ahead adoption by apps).
6. **Runtime findings:** conformance results per runtime, including LoRA, sleep, KV events, P/D and multi-node capabilities; the like-for-like comparison; and which runtimes are eligible for which tuples.
7. **Feature findings:** for LoRA, P/D, multi-node, KV tiers and sharing: whether each is recommended for production, on which hardware, and what it costs.
8. **Production shape** for staging and prod:
   - platform API mode and what Phase 0 decided (3.10), with what Mode A cost if it applied;
   - replicas per lane from the zone-loss gate (7.10) and the protected peak, with one complete P/D or multi-node instance per zone where those topologies are recommended;
   - capacity and quota per account, reservations, Spot policy, warm headroom per lane (13.4);
   - ingress placement (5.7);
   - runtimes and hardware per profile;
   - the operational gaps still open (for example, stall recovery without a qualified mechanism, 14.3).
9. **Cost:** cost per 1,000 compliant completions per profile and mix, idle cost of the recommended base capacity, and the saving from sharing and scale-to-zero for low-traffic models.

### 20.2 Decision rules (applied, not debated)
- **A profile is recommended for production** only if all of its targets are met with evidence and its qualification record is current.
- **Cached long prefix (Q2):** if met on GPU-resident hits but the app-level figure is below 95%, the gap is warm share. Recommend precise routing, offload and prefill-ahead adoption before hardware; recommend a shared tier only if E15 measured its gain.
- **Interactive TPOT on `general-large` (P8):** if unmet on BF16, and FP8 or speculative decoding meets it while passing quality, recommend that lever on g6. If neither does, and P/D meets it at equal GPU count, recommend P/D. Otherwise recommend higher-bandwidth GPUs, sized by the measured bytes per step.
- **Uncached long TTFT (Q4):** the report states the measured TTFT per bucket and the compute needed for any target the product owner sets: required effective FLOPs per second = measured FLOPs per request ÷ target seconds. It maps that to hardware classes using measured efficiency, not datasheet peaks.
- **Context (Q1):** if 262,144 tokens is reachable only at a concurrency of 1 per replica, the report gives the cost per concurrent long request and recommends whether to publish 262,144, 128k or 64k profiles, based on the traffic mix and E3's comparison.
- **Runtimes:** a runtime that fails any conformance item is not eligible for that tuple. Where more than one runtime is eligible, the report recommends the one with the higher goodput per cost at equal quality, unless an operational gap (drain, stall recovery, metrics) applies.
- **P/D and multi-node on TCP:** recommended only where E14 shows a gain at equal GPU count; otherwise the report states the network class (RDMA or EFA) at which the measured transfer cost would fall below the gain, and recommends re-testing on that hardware.
- **Sharing:** recommended for models whose traffic is below one replica's `C_star` for most of the day, if Q16 passed; otherwise scale-to-zero with warmup.

---

## 21. Build steps (each ends with acceptance checks)
All steps run in the dev account only. Every Taskfile target refuses to run if the caller's account isn't the recorded dev account.

### Step 1: Infrastructure (CloudFormation)
**Stack A, Karpenter IAM and queue:** the vendored official template for the pinned version, with minimal added parameters (`PermissionsBoundary`, `RolePath`, `Tags`) recorded in an ADR.

**Stack B, cluster (`infra/cfn/cluster.yaml`):**
1. Cluster role; `AWS::EKS::Cluster` with private endpoint only, `AuthenticationMode: API`, control-plane logging, KMS secrets encryption if required.
2. Managed add-ons: `vpc-cni` (NetworkPolicy enforcement on, strict mode; verify keys), `kube-proxy`, `coredns`, `eks-pod-identity-agent` (or IRSA per 2.3), `aws-ebs-csi-driver` with its role, `eks-node-monitoring-agent`.
3. Managed node groups on Bottlerocket with the 1.4 TOML: `role=system` (3 nodes across 3 AZs, min 3, max 6) and `role=ingress` (3 nodes across 3 AZs).
4. Access entry for the Karpenter node role; Karpenter controller role with Pod Identity association; the Karpenter instance profile if the IAM API isn't reachable from the VPC (3.1).
5. Roles with Pod Identity associations: model reader (engines, init containers, adapter-sync), bench writer, AWS Load Balancer Controller, External Secrets, KEDA (if querying a managed store), each least-privilege (17.6).
6. Release roles: publisher, verifier and signer (15), and the KMS asymmetric signing key.
7. ElastiCache (Valkey) replication group for ingress rate limits, with TLS and a user per client, if allowed (2.3).
8. `AWS::Budgets::Budget` for the account and required tags on every resource.

**Stack C, release store (`infra/cfn/releases.yaml`):** a dedicated release bucket in the dev account (versioning on, KMS encryption, the seal policy from 15.4, `bench-results/` and `bench-datasets/` prefixes with their own policies). Source archives stay in the company bucket, which this project only reads.

**Stack D, warm data volumes (`infra/cfn/warm-volumes.yaml`):** the snapshot-build job's role and the snapshot IDs referenced by the EC2NodeClasses (13.4).

**Acceptance:** `cfn-lint` and `cfn-guard` pass; all stacks reach `CREATE_COMPLETE`; 6 system and ingress nodes Ready across 3 AZs; add-on pods Running; one test pod per namespace (including `kube-system` replacements of CoreDNS and Karpenter after a rollout restart) boots and reaches its declared dependencies under strict NetworkPolicy.

### Step 2: Platform add-ons
Installed by a one-time bootstrap, then owned by Argo CD (one reconciler per object):
Karpenter (in `kube-system`), EC2NodeClasses and NodePools (7.5), DCGM exporter in `gpu-monitoring` (profiling fields verified on L4 and A10G), kube-prometheus-stack with Alertmanager (18.5, 18.6), KEDA, cert-manager with the company issuer, External Secrets, AWS Load Balancer Controller, Gateway API and InferencePool CRDs (vendored), the ingress controller and the company's Envoy AI Gateway build with InferencePool support enabled, and in Mode B the platform API CRDs.

**Acceptance:** a test pod requesting one GPU makes Karpenter launch a Bottlerocket NVIDIA g6 node within the `gpu-1x-l4-od` limit; `nvidia-smi` in the pod shows one L4; a test pod on a `shared-l4` node sees the GPU advertised as 2 slots, and two slot pods of different deployments land on the same node; DCGM metrics reach Prometheus; engine, sidecar and DaemonSet requests fit each GPU instance type's allocatable resources; the node is removed within 15 minutes of deleting the pod; the `Watchdog` alert reaches the alert channel; record the Bottlerocket version and driver in `ENVIRONMENT.md`.

### Step 3: Bring-up (dev-only, `sandbox` namespace)
Release the 0.8B model (Step 4's pipeline may run first; if not, a dev-only manual copy is allowed here and deleted afterwards). Deploy the `bringup` alias with the vLLM runtime profile, no ingress, one replica. Call `/v1/models` and `/v1/chat/completions` from a test pod through the pod's sidecar with the test client certificate.

**Acceptance:** a correct answer; the startup log shows load time and KV capacity; the sandbox namespace is the only place a pool may run with `qualified: false` and without the ingress.

### Step 4: Release pipeline (15)
Release the 0.8B, 4B, 27B and 35B-A3B models, the conformance model and its test adapters.

**Acceptance:** all 15.6 tests pass; five sealed model releases and at least three adapter releases with signed manifests; the daily inventory check is scheduled.

### Step 5: Platform API and reconciler (6)
Schemas in `platform-api/schemas/`; every API object for the core pools; the model-server chart; Argo CD ApplicationSets (Mode A) or the operator and CRDs (Mode B).

**Acceptance:** CI rejects an object with an unresolved reference, an ineligible capability (for example LoRA on a runtime profile without it) and a duplicate `poolId`; rendering the same objects in Mode A and through the operator's renderer gives byte-identical manifests (Mode B only); deleting the operator leaves serving unchanged (Mode B only).

### Step 6: Ingress and admission
Ingress configuration (in `ingress/`, generated from the platform API): listeners and the internal NLB with a TCP listener and the 14.4 idle timeout; company-gateway identity verification and `TenantPolicy` loading for synthetic test tenants; the admission plugin (8) including the renderer service per artifact; rate limits; the error contract; sidecar mTLS identities (12.9); release assignment and the completion event (ADRs 0003 and 0004); the capability documents.

**Acceptance:** admission boundary tests (8.11) pass against the `bringup` alias through the ingress; a connection without the company gateway's certificate is refused; a request from any other pod to an engine or EPP times out; the route enumeration test (17.2) passes for vLLM.

### Step 7: Pools
Deploy `general-small` and `general-large`, both lanes, with EPPs, flow control and InferenceObjectives, inside campaign CB (1 base replica per pool).

**Acceptance:** the identity test: two aliases × two lanes × two revisions running at once; endpoints pairwise disjoint; each test call reaches exactly one intended pool (checked by per-pool counters and by response metadata), including while one pool's EPP is deleted. Load sent only to `general-large` long leaves every other pool's desired replicas unchanged. Contract tests (6.4) pass through the ingress.

### Step 8: Scaling
KEDA ScaledObjects on burst workloads (9.5).

**Acceptance:** with the EPP queue rising while the engine queue stays near zero, desired burst replicas rise; a single cold 128k request doesn't grow the long pool to its maximum; with Prometheus scaled to zero, burst replicas don't decrease; `ScalerUnknownDemand` fires; `paused-replicas` holds a parked pool at 0.

### Step 9: Lifecycle
Probes, drain and timers (14).

**Acceptance:** E10's lifecycle cases pass for vLLM on both PoC models at bring-up scale; the timers table is rendered from the profiles, not hand-set.

### Step 10: Observability
SLIs, SLOs, alerts, dashboards (18).

**Acceptance:** L0 shows completion availability and joint attainment per alias, lane and class from the completion event; deleting a pod fires `PoolNotReady` with a working runbook link; partial-scrape and absence alerts fire when a target is removed.

### Step 11: Data handling and security baseline
**Acceptance:** E11 passes on the bring-up and both PoC aliases, with positive controls found and every sink accessible; image scans and SBOMs exist for every image.

### Step 12: Canary mechanism
**Acceptance:** the four faulty candidates in 15.12 each abort automatically; a good candidate promotes; the previous release still starts from its original bytes.

### Step 13: CI and hygiene (22.2)
**Acceptance:** a merge request runs the full check suite; Renovate (or the equivalent) opens a version-bump merge request against `versions.yaml`.

### Step 14: LoRA (10), inside C6a
`AdapterSet`, adapter-sync, the LoRA serving profile, LoRA affinity in the EPP config, adapter aliases in the `ModelRoute` and `TenantPolicy`.

**Acceptance:** the LoRA conformance items (6.4) pass on vLLM; an adapter added by merge request serves within its activation window without a pod restart; an unentitled tenant gets 403; an adapter with the wrong base release is refused by CI.

### Step 15: P/D and multi-node (11), inside C6b
The two P/D pools and the `general-moe` instance; the NetworkPolicies in 11.2 and 11.4; gang placement as Phase 0 decided (3.11).

**Acceptance:** the P/D and multi-node conformance items (6.4) pass; killing a prefill pod leaves decode serving; killing any `general-moe` member recreates the whole instance; a request never reaches a worker pod.

### Step 16: KV tiers, sharing and warmup (12, 13), inside C6a
Host offload on long lanes; KV events and precise routing where Phase 0 found salt agreement; the shared slot group with the lease loop (Mode B) or scale-to-zero (Mode A); the warm data volume snapshot, the sealed compile cache and headroom placeholders.

**Acceptance:** `SharedGpuDoubleAwake` never fires during 100 forced switches; a sleeping model answers a request; a pod on a node built from the warm data volume pulls no image; a compile cache that E11 finds content in is rejected by the pipeline.

### Step 17: Campaigns and the decision report (19, 20)
Campaigns C1 to C6b, each starting with an approved plan and ending with its exit report and qualification records; then the decision report.

**Acceptance:** every target has a status with evidence; every prediction has a result; every unmet target has its limiting factor and closure options; the production shape section is complete.

### Step 18: Teardown (`task destroy`)
1. Verify the account is the recorded dev account and the cluster carries this project's ownership tag. Refuse otherwise, whatever flags are passed.
2. Suspend Argo CD auto-sync for every application, and in Mode B scale the operator to 0 (so nothing is recreated during teardown).
3. Park all pools (replicas 0, placeholders 0, `shared-l4` node group 0), wait for NodeClaims to reach zero, then delete NodePools and the EC2NodeClasses.
4. Uninstall add-ons in reverse order; delete the platform API CRDs last (Mode B).
5. Delete Stacks D, B and A. **Retain** Stack C's bucket contents (releases, bench results) and audit data unless the platform owner approves deletion in writing. Snapshots referenced by Stack D are deleted with it.

`task destroy` asks for confirmation interactively; `--yes` skips only the prompt, never the account and ownership checks.

---

## 22. Repository, CI and extension points

### 22.1 Layout
```
inference-platform/
├── README.md                    # quick start, task order, how to call, how to run a campaign, teardown
├── Taskfile.yml                 # or Makefile with the same targets
├── versions.yaml                # every pin, resolved source and digest
├── platform-api/
│   ├── schemas/                 # one JSON Schema per kind (6); CRDs are generated from these in Mode B
│   ├── artifacts/               # ModelArtifact objects, generated by the release pipeline (6.2)
│   ├── runtimes/                # RuntimeProfile (6.3)
│   ├── hardware/                # HardwareProfile (6.5)
│   ├── serving/                 # ServingProfile (6.6)
│   ├── deployments/             # ModelDeployment (6.7)
│   ├── routes/                  # ModelRoute (6.8)
│   ├── adapters/                # AdapterSet (6.9)
│   ├── autoscaling/             # AutoscalingPolicy (6.10)
│   ├── tenants/                 # TenantPolicy (6.11)
│   ├── provenance/              # approved source digests
│   └── licences.yaml
├── qualification/               # signed qualification records (6.6)
├── charts/model-server/         # the one chart, with values.schema.json
├── operator/                    # Mode B only: kopf operator, its CRD generator, RBAC
├── ingress/                     # ingress configuration templates; admission/ plugin and fields.yaml
├── tools/adapter-sync/          # the adapter-sync sidecar (10.4)
├── infra/cfn/                   # stacks A, B, C, D; vendor/
├── platform/                    # add-on values, nodepools/ (only place instance types appear), crds/
├── observability/               # rules, allow-lists for trace attributes and metric labels, alerts, dashboards
├── slo/                         # classes.yaml; Sloth resources rendered by the chart
├── tests/{unit,admission,contract,conformance,identity,lifecycle,security,data_handling,features,golden,e2e}/
├── bench/                       # scenarios/, datasets.yaml, licences.yaml, result-schema.json, prep/, analyse/
├── environments/dev/            # overlays: replicas, parked.yaml, campaign windows, budgets
├── argocd/                      # ApplicationSets and projects
├── docs/{ENVIRONMENT.md,adr/,runbooks/,campaigns/,capacity/,models/,report/,consumers.md,ingress-contract.md}
├── .gitlab-ci.yml
├── .gitlab/CODEOWNERS           # platform-api, ingress, operator, infra, environments owners
├── renovate.json
└── .pre-commit-config.yaml
```

### 22.2 CI (GitLab)
Stages: `check`, `test`, `build`, `deploy-dev`, `verify-dev`. `.gitlab-ci.yml` is thin; logic is in Taskfile targets.
- **check:** linters (`ruff`, `mypy --strict`, `yamllint`, `shellcheck`, `hadolint`); `cfn-lint` and `cfn-guard`; schema validation of every platform API object and the cross-reference and eligibility check (6.1); Helm render plus `kubeconform` with CRD schemas; policy tests against the company's real policies where accessible; licence gate (models, adapters and datasets); mandated GitLab security templates.
  - **F23 check:** chart, ingress templates, admission plugin, operator and adapter-sync contain no comparison against a model family or runtime name (a check over `charts/`, `ingress/`, `operator/` and `tools/` for string comparisons with any value found in `platform-api/`).
  - **F24 check:** instance type names appear only in `platform/nodepools/`.
  - **Identity check:** render every `ModelDeployment`; assert unique `poolId`s, disjoint selectors, and that every KEDA query, PodMonitor relabel, PDB and route references a `poolId` that exists.
  - **F17 check:** no KV connector or shared tier configuration with a disk, file or object-store backend.
- **test:** unit tests, admission sizing tests on fixtures (bound ≥ exact count for every fixture), `promtool test rules`, `helm unittest`, operator reconcile tests against a local API server (Mode B).
- **build:** images (admission plugin, operator, adapter-sync) with SBOM, scan and signature; push by digest.
- **deploy-dev:** CloudFormation change sets, then Argo CD sync of the pinned revision; the job waits for sync and health. Campaign starts and parking are merge requests to `environments/dev/` that need the platform owner's approval (CODEOWNERS).
- **verify-dev:** contract, admission, identity, security, data-handling and feature suites through the ingress.
- **Scheduled:** daily CloudFormation drift detection; release inventory check at every deploy and campaign start (15.4); hourly parked-state check (7.9); weekly Renovate. E11 runs at each campaign start (19.1).
- Deploy and verify jobs run on runners inside the dev VPC, assuming the deploy role through GitLab OIDC.

### 22.3 Extension points (designed for, not built)
| Extension | What the design already allows |
|---|---|
| More accelerators (H100-class, on-prem) | New hardware profiles and NodePools; nothing else changes (F24). |
| RDMA-class networking for P/D and multi-node | A NIXL or NCCL transport change in the runtime profile and a new hardware profile; the topology model (7) is unchanged. |
| Instance autoscaling for multi-node | The operator creates instances from the same demand signal (9.5). |
| Embeddings and rerankers | A `task` other than `generate`, with batch and sequence limits, retrieval or ranking quality, latency and items per second instead of TTFT and TPOT. |
| Multi-region | Identical stacks per region; caches stay regional. |
| Shared KV tier | Designed in 12.4; needs component approval. |
| Stateless Responses-style API | Allowed only if qualified stateless; storage, background jobs and server-side continuation stay rejected (F25). |

---

## 23. Templates

### 23.1 `docs/ENVIRONMENT.md`
```markdown
# Environment findings
Date: YYYY-MM-DD   Account (dev): …   Region: …   Partition: …

| Area | Item | Command / evidence | Result | Conclusion |
|---|---|---|---|---|
| Quota | G on-demand vCPUs | aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA | 760 | plan 7.6 valid |
| … | | | | |

## Resolved artifact sources
| Artifact | Version | Source used | Digest / checksum |
|---|---|---|---|
```

### 23.2 `docs/adr/NNNN-title.md`
```markdown
# NNNN. <decision>
Date: YYYY-MM-DD   Status: accepted
## Context
<what the spec expected; what the environment showed; evidence>
## Options
1. … (pros, cons)
## Decision
<choice and why, using 0.1 and the section's decision rule>
## Consequences
<what changes, what to revisit, how to undo>
```

### 23.3 Required ADRs
| # | Decision | Section |
|---|---|---|
| 0001 | Ingress placement: in-cluster (decided; record evidence) | 5.7 |
| 0002 | Canary mechanism: revision pools with release assignment in the admission plugin (Argo Rollouts is outside F22; using it would be a requirement change) | 15.7 |
| 0003 | Admission plugin: identity verification, tenant policy, sizing and renderer call, lane selection, field allow-list, cache salt, release assignment, adapter resolution (owner, tests, budget, removal criterion per function) | 0.3, 8, 12.5, 15.9 |
| 0004 | Admission plugin: completion event (owner, tests, budget, removal criterion) | 18.2 |
| 0005 | Conformance model and test adapters | 1.5 |
| 0006 | Stall recovery mechanism per runtime, or its absence | 14.3 |
| 0007 | Chunk budget and readiness budget per profile | 14.2, E3 |
| 0008 | Scaling signal and `C_star` per lane and role | 9.5, E1, E3, E14 |
| 0009 | EPP HA mode, routing weights and precise routing per pool | 9.1, 9.2, E2, E6, E15 |
| 0010 | Loader per runtime | 15.5 |
| 0011 | Offload size and pod memory per long profile | 7.8, E2 |
| 0012 | Ingress-to-sidecar mTLS, or the bearer-token fallback | 17.3, E5 |
| 0013 | Engine sidecar: listeners, route allow-lists, timeouts | 12.9, 17.2 |
| 0014 | PII placeholder determinism (HMAC-keyed per tenant scope) | 8.4, 12.8 |
| 0015 | Secrets sync choice | 2.3 |
| 0016 | Platform API mode (Phase 0 result) | 3.10, 6.13 |
| 0017 | Gang placement mechanism | 3.11, 7.3 |
| 0018 | adapter-sync sidecar (owner, tests, removal criterion: a runtime resolver that verifies signed releases) | 0.3, 10.4 |
| 0019 | Encryption of non-HTTP traffic (Nitro acceptance or single-node limit) | 3.13, 17.3 |
| 0020 | P/D decider threshold and ratio per model, or not recommended | 11, E14 |
| 0021 | Sharing: residual memory, utilisation and idle timeout | 13.2, 13.3, E16 |
| 0022 | Warmup: data volume snapshot and compile cache per tuple | 13.4, E16 |
| 0023 | NetworkPolicy enforcement mode (strict, or standard with the reconcile gap) | 17.1 |
| 0024 onward | One per E12 lever result | E12 |

---

## 24. Pinned versions as of 20 December 2026 (verify per 3.15)
| Component | Version | Notes |
|---|---|---|
| Kubernetes (EKS) | 1.37 | Standard support end date recorded in Phase 0; PodGroup API Beta, disabled by default (3.11) |
| Karpenter | 1.15.5 | Supports Kubernetes 1.37 per the compatibility matrix |
| vLLM image | `vllm/vllm-openai:v0.35.0` by digest | Default build CUDA 13.2.1; check against the node driver; NIXL bundled (verify) |
| SGLang image | Latest release that supports the conformance model and Qwen3.5, at build time, by digest | E9 |
| TensorRT-LLM image | Latest non-release-candidate release at build time, by digest (`trtllm-serve`) | E9 |
| llm-d router (EPP, gateway mode) and routing sidecar | 1.0.x | Config `apiVersion` from the bundled chart; P/D, LoRA-affinity and precise-prefix plugins verified (3.12) |
| Gateway API Inference Extension CRDs | 1.6.2 | Vendored |
| Envoy AI Gateway (company build) and its ingress controller | The gateway team's pinned versions | Must support InferencePool backends, `failureMode`, ext_proc and client-certificate TLS |
| KEDA | 2.21.2 | Verify fallback behaviour options and `paused-replicas` |
| kopf (Mode B operator) | Latest release at build time | Python 3.12 or later |
| kube-prometheus-stack | Latest 91.x patch | Alertmanager enabled |
| AWS Load Balancer Controller | Latest supported at build time | Internal NLB with TCP listener |
| Envoy (engine sidecar) | The same Envoy version as the ingress data plane, by digest | Configuration only |
| ElastiCache (Valkey) | Latest engine version offered in the region | If allowed (2.3) |
| cert-manager, External Secrets | Latest supported minor at build time | |
| Bottlerocket (NVIDIA variant, Kubernetes 1.37) | Latest approved release at build time, pinned | Built-in device plugin; time-slicing setting verified |
| DCGM exporter | Latest patch at build time | Profiling fields verified |
| GuideLLM | 0.8.1 | Safe output configuration (16.3) |
| lm-evaluation-harness | Latest at build time | |
| Sloth | 0.16.0 | |
| Argo CD | Latest supported minor at build time | |

---

## 25. References
Public links may be blocked internally; read the version matching each pin. AIBrix and Kthena are reference designs only (not dependencies).
- Review of v5 and its sources: `INFERENCE_PLATFORM_REVIEW.md`
- AIBrix architecture: https://github.com/vllm-project/aibrix
- Kthena architecture: https://github.com/volcano-sh/kthena
- Gateway API Inference Extension, supported model servers: https://gateway-api-inference-extension.sigs.k8s.io/implementations/model-servers/
- Envoy AI Gateway InferencePool support: https://aigateway.envoyproxy.io/docs/capabilities/inference/inferencepool-support
- Envoy AI Gateway metrics and request-header attributes: https://aigateway.envoyproxy.io/docs/capabilities/observability/metrics
- llm-d router operations (HA, fail-open): https://llm-d.ai/docs/operations/router
- llm-d P/D disaggregation: https://llm-d.ai/docs/guides/pd-disaggregation
- llm-d autoscaling with EPP metrics: https://llm-d.ai/docs/architecture/advanced/autoscaling/hpa-epp
- llm-d InferencePool reference (`failureMode`): https://llm-d.ai/docs/api-reference/inferencepool
- vLLM online serving and `/health_generate`: https://docs.vllm.ai/en/latest/serving/online_serving/index.html
- vLLM `serve` options (`--shutdown-timeout`): https://docs.vllm.ai/en/stable/cli/serve/
- vLLM sleep mode: https://docs.vllm.ai/en/latest/features/sleep_mode/
- vLLM LoRA resolver plugins: https://docs.vllm.ai/en/latest/design/lora_resolver_plugins/
- vLLM NIXL connector: https://docs.vllm.ai/en/v0.15.1/features/nixl_connector_usage/ (read the pinned version's page)
- vLLM disaggregated serving guide: https://vllm.ai/blog/2026-09-29-disaggregated-serving-guide
- vLLM security guidance: https://docs.vllm.ai/en/v0.35.0/usage/security/
- vLLM metrics: https://docs.vllm.ai/en/v0.35.0/usage/metrics/
- SGLang Qwen3.5 usage: https://docs.sglang.io/docs/basic_usage/qwen3_5
- TensorRT-LLM `trtllm-serve`: https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/index.html
- Cross-runtime metric comparison (vLLM, SGLang, TensorRT-LLM): https://docs.nvidia.com/dynamo/reference/observability/metrics-comparison.md
- Kubernetes PodGroup API (gang scheduling): https://kubernetes.io/docs/concepts/workloads/podgroup-api/
- Kubernetes gang scheduling KEP: https://github.com/kubernetes/enhancements/blob/master/keps/sig-scheduling/4671-gang-scheduling/README.md
- GuideLLM outputs: https://blog.vllm.ai/guidellm/main/guides/outputs
- S3 object integrity and checksum types: https://docs.aws.amazon.com/AmazonS3/latest/userguide/checking-object-integrity-upload.html
- S3 conditional writes: https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html
- Kubernetes probes: https://kubernetes.io/docs/concepts/workloads/pods/probes/
- Kubernetes pod termination: https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/
- Kubernetes HPA algorithm: https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/
- KEDA Prometheus scaler: https://keda.sh/docs/2.21/scalers/prometheus/
- Karpenter scheduling and weights: https://karpenter.sh/docs/concepts/scheduling/
- Karpenter capacity reservations: https://karpenter.sh/docs/tasks/odcrs/
- Karpenter compatibility: https://karpenter.sh/docs/upgrading/compatibility/
- EC2 accelerated instance specifications: https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html
- NLB idle timeout: https://docs.aws.amazon.com/elasticloadbalancing/latest/network/update-idle-timeout.html
- VPC CNI network policy configuration: https://docs.aws.amazon.com/en_en/eks/latest/userguide/cni-network-policy-configure.html
- NVIDIA L4 product brief: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/l4/PB-11316-001_v01.pdf
- Qwen3.5 configs: https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json, https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json; Qwen3.5-35B-A3B defaults: https://huggingface.co/docs/transformers/model_doc/qwen3_5_moe

---

## 26. Definition of done
- [ ] Phase 0 complete: `ENVIRONMENT.md`, verified `versions.yaml`, ADRs, quota plan confirmed, platform API mode and gang placement decided.
- [ ] Stacks A to D deployed in dev from a clean checkout; teardown tested in a scratch run and refuses outside dev.
- [ ] Five sealed, signed model releases and at least three adapter releases; 15.6 tests pass.
- [ ] The inference ingress is the only entry point and accepts only the company gateway's identity; admission boundary, route enumeration, sidecar mTLS and NetworkPolicy tests pass.
- [ ] Identity test passes: pools disjoint across aliases, lanes, roles and revisions, including during EPP failure.
- [ ] Platform API checks pass (Step 5); in Mode B, rendering is identical to Mode A's chart output.
- [ ] Scaling, lifecycle and observability acceptance checks pass (Steps 8 to 10).
- [ ] E11 passes with positive controls and every sink accessible, including the EPP, adapter-sync and the compile cache.
- [ ] Canary mechanism aborts the four faulty candidates and promotes a good one.
- [ ] LoRA, P/D and multi-node, KV tiers, sharing and warmup acceptance checks pass (Steps 14 to 16).
- [ ] Campaigns C1 to C6b complete; every experiment has a result or a recorded reason it was not run (E12 is conditional).
- [ ] Qualification records exist for every tuple that passed.
- [ ] The decision report is complete per 20.1, applies 20.2, and is reviewed by the platform owner.
- [ ] No custom code outside the 0.3 allow-list; every function of the admission plugin, the operator and adapter-sync has its ADR with owner, tests, budget and removal criterion.
- [ ] No GPU node ran outside an approved campaign window, or every exception is recorded.
