<div align="center">

# Awesome Data-Centric Training

**A curated reading list & gentle primer on *Data-Centric Training* for Large Language Models — where data is treated as a first-class optimization variable, not just a static input.**

*Stop tuning the model. Start tuning the data — **which** samples, **how much** of each domain, and **how strongly** every example pushes the gradient.*

<p>
  <a href="https://github.com/haolpku/Awesome-Data-Centric-Training/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-CC--BY--4.0-green?style=for-the-badge" alt="License"></a>
  <a href="https://awesome.re"><img src="https://awesome.re/badge-flat2.svg" alt="Awesome"></a>
  <a href="https://arxiv.org/abs/2603.14712"><img src="https://img.shields.io/badge/Survey-Next--Gen%20LLM%20Training-0070C0?style=for-the-badge&logo=arxiv&logoColor=white" alt="Survey"></a>
</p>

<p>
  <a href="https://github.com/haolpku/Awesome-Data-Centric-Training/stargazers"><img src="https://img.shields.io/github/stars/haolpku/Awesome-Data-Centric-Training?style=for-the-badge&logo=github&color=FFD700" alt="Stars"></a>
  <a href="https://github.com/haolpku/Awesome-Data-Centric-Training/network/members"><img src="https://img.shields.io/github/forks/haolpku/Awesome-Data-Centric-Training?style=for-the-badge&logo=github&color=8A2BE2" alt="Forks"></a>
  <a href="https://github.com/haolpku/Awesome-Data-Centric-Training/issues"><img src="https://img.shields.io/github/issues/haolpku/Awesome-Data-Centric-Training?style=for-the-badge&color=critical" alt="Issues"></a>
  <a href="https://github.com/haolpku/Awesome-Data-Centric-Training/pulls"><img src="https://img.shields.io/github/issues-pr/haolpku/Awesome-Data-Centric-Training?style=for-the-badge&color=blueviolet" alt="PRs"></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Topic-LLM-blueviolet?style=flat-square" />
  <img src="https://img.shields.io/badge/Topic-Data--Centric_AI-ff69b4?style=flat-square" />
  <img src="https://img.shields.io/badge/Paradigm-Data_Selection-informational?style=flat-square" />
  <img src="https://img.shields.io/badge/Paradigm-Data_Mixture-informational?style=flat-square" />
  <img src="https://img.shields.io/badge/Paradigm-Data_Reweighting-informational?style=flat-square" />
  <img src="https://img.shields.io/badge/Mode-Online%20%2F%20Offline-informational?style=flat-square" />
</p>

<p>
  <b>
    <a href="#-why-this-repo">Why</a> ·
    <a href="#-what-is-data-centric-training">Primer</a> ·
    <a href="#️-taxonomy-at-a-glance">Taxonomy</a> ·
    <a href="#-data-selection">Selection</a> ·
    <a href="#-data-mixture">Mixture</a> ·
    <a href="#️-data-reweighting">Reweighting</a> ·
    <a href="#-systems--frameworks">Systems</a> ·
    <a href="#-contributing">Contribute</a> ·
    <a href="#-citation">Cite</a>
  </b>
</p>

<p>
  <a href="./papers/selection.md">📘 Data Selection papers</a> ·
  <a href="./papers/mixture.md">📗 Data Mixture papers</a> ·
  <a href="./papers/reweighting.md">📙 Data Reweighting papers</a> ·
  <a href="./papers/systems.md">🛠 Systems & Frameworks</a> ·
  <a href="./papers/surveys.md">📚 Related Surveys</a>
</p>

</div>

---

## 🔥 News

- **2026.04** — v0.1 of this repository released. A gentle, opinionated primer on **Data-Centric Training** for LLMs.
- **2026.03** — Companion survey *Towards Next-Generation LLM Training: From the Data-Centric Perspective* now on [arXiv](https://arxiv.org/abs/2603.14712).
- **Rolling** — We track new selection / mixture / reweighting papers monthly. ⭐ Star this repo and you will never miss one.
- We warmly welcome **PRs** — see [Contributing](#-contributing).

---

## 💡 Why this repo?

**The biggest lever on LLM quality in 2026 is no longer the architecture — it is the data pipeline *inside* the training loop.**

Most "data for LLM" material you will find online stops at *data preparation* (crawling, cleaning, deduplication). That is only half of the story. Once a curated corpus hits the trainer, a new set of questions takes over:

- **Selection** — of all these prepared samples, *which subset* should actually reach the optimizer this epoch?
- **Mixture** — from Common Crawl, code, math, books: *in what proportions* should we sample, and should those proportions change mid-run?
- **Reweighting** — even if every sample is kept, *how much should each example push the gradient* — equally, or more on the hard / underrepresented ones?

These three operations — **Selection, Mixture, Reweighting** — are what we call **Data-Centric Training**. They treat data as a *dynamic* optimization variable rather than a static input. The field is moving fast (LESS, DoReMi, ODM, NICE, TSDS, Aioli, ADAPT, Mixtera, DataFlex …), but it is scattered across isolated repos with inconsistent interfaces — hard to learn, harder to compare.

This repo exists to:

1. **Teach the concept.** One afternoon of reading should be enough to explain the three paradigms to a teammate.
2. **Map the zoo.** A clean taxonomy separates *granularity* (sample vs. domain), *decision type* (binary, distribution, continuous), and *timing* (offline vs. online).
3. **Point to code.** Every paper links to its implementation — or to a unified one in [DataFlex](https://github.com/haolpku/DataFlex) / [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) / [Mixtera](https://github.com/eth-easl/mixtera).
4. **Stay current.** PRs welcome; new papers merged in days, not months.

> 💬 **If this repo saves you an afternoon, please give it a ⭐ — it is the single biggest signal for us to keep maintaining it.**

---

## 🧭 What is Data-Centric Training?

Classical LLM training is **model-centric**: fix the data, search over architectures, optimizers, and schedules. Data-centric training flips the script.

Given a corpus $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$ partitioned into $K$ domains, and model parameters $\theta$ with per-sample loss $\ell(\theta; x_i, y_i)$, *three* new optimization variables enter the picture:

| Paradigm | Formal variable | Decision type | Granularity | Intervenes at |
|---|---|---|---|---|
| **Data Selection** | $\mathcal{S} \subseteq \mathcal{D}$, $\lvert \mathcal{S}\rvert \le B$ | Binary (in / out) | Sample | Before the batch |
| **Data Mixture**   | $\mathbf{w}\in \Delta^{K-1}$ (simplex) | Distribution over domains | Domain | During sampling |
| **Data Reweighting** | $\lambda_i \ge 0$ | Continuous scalar | Sample | During backprop |

All three are instances of a **unified per-sample reweighting** formalism: selection is 0/1 reweighting; mixture is domain-shared reweighting; general reweighting allows arbitrary non-negative scalars. That is why a single framework (e.g. [DataFlex](https://github.com/haolpku/DataFlex)) can host all three with a shared interface.

A second, orthogonal axis is **timing**:

- **Offline** methods make a one-shot decision *before* training (e.g. **DoReMi** proxy-model weights, **TSDS** distribution-matching subset).
- **Online** methods update their decision *during* training using the evolving model / optimizer state (e.g. **LESS**, **ODM**, loss-based reweighting).

Online methods unlock bigger wins, but require tighter integration with the training loop — efficient gradient access, full-rank materialization under ZeRO-3, and careful invocation scheduling. Most public implementations are single-GPU prototypes; making them production-ready is itself a research direction.

**One-sentence takeaway.** Data-centric training = *dynamic* control over *which* samples, *in what mixture*, with *what weight* — guided by the model's evolving state, not a frozen heuristic.

---

## 🗺️ Taxonomy at a glance

We organize the field along **three paradigms × two timing modes**, plus a shared **systems** layer:

```
                      ┌─────────────────────────────────────────────┐
                      │          Data-Centric Training              │
                      └─────────────────────────────────────────────┘
                                          │
        ┌─────────────────────────┬───────┴──────────┬───────────────────────────┐
        ▼                         ▼                  ▼                           ▼
┌───────────────┐        ┌────────────────┐  ┌────────────────┐        ┌──────────────────┐
│ Data Selection│        │  Data Mixture  │  │ Data Reweight  │        │ Systems & Infra  │
│ (sample / 0-1)│        │ (domain / Δ^K) │  │ (sample / λ∈ℝ) │        │ (trainers, ZeRO, │
└───────┬───────┘        └───────┬────────┘  └───────┬────────┘        │  data planes)    │
        │                        │                   │                 └──────────────────┘
  ┌─────┴─────┐           ┌──────┴──────┐       ┌────┴────┐
  ▼           ▼           ▼             ▼       ▼         ▼
Offline     Online     Offline       Online   Offline   Online
(MoDS,     (LESS,     (DoReMi,      (ODM,    (static)  (Loss-
 Alpagasus, NICE,      DoGE,         Aioli,            Reweight,
 TSDS,      LearnAlign,REGMIX)       ADO,              Hard-sample,
 NEAR)      Loss,                    Sheared)          ADAPT)
            Delta Loss,
            Reweight)
```

| Paradigm | Typical signal | Cost per decision | Best when … |
|---|---|---|---|
| **Selection** | Gradient · Loss · Distribution | Medium–High | Corpus has many low-utility samples; compute budget is tight |
| **Mixture** | Validation loss · Excess loss · Bandit reward | Low–Medium | Pre-training, multi-domain corpora (web/code/math/…) |
| **Reweighting** | Per-sample loss · Influence · Embedding similarity | Low (uses existing forward pass) | SFT / continual training; avoid discarding any sample |

**Rule of thumb from the literature.** (1) Online ≥ offline in final performance — but offline converges faster in early steps and needs no training-loop access. (2) Smaller models benefit *more* from data-centric methods (less capacity to tolerate bad samples). (3) Mixture and reweighting are complementary: mixture fixes domain imbalance; reweighting fixes sample-level imbalance *within* domains.

---

## 📖 Table of Contents

- [Why this repo?](#-why-this-repo)
- [What is Data-Centric Training?](#-what-is-data-centric-training)
- [Taxonomy at a glance](#️-taxonomy-at-a-glance)
- [Data Selection](#-data-selection)
  - [Offline selection](#offline-selection)
  - [Online selection](#online-selection)
- [Data Mixture](#-data-mixture)
  - [Offline mixture](#offline-mixture)
  - [Online mixture](#online-mixture)
- [Data Reweighting](#️-data-reweighting)
  - [Classical sample reweighting](#classical-sample-reweighting)
  - [Reweighting for LLMs](#reweighting-for-llms)
- [Systems & Frameworks](#-systems--frameworks)
- [Benchmarks & Empirical Takeaways](#-benchmarks--empirical-takeaways)
- [Related Surveys](#-related-surveys)
- [Starter Kit](#-starter-kit-what-we-recommend-running-first)
- [Contributing](#-contributing)
- [Citation](#-citation)
- [Star History](#-star-history)
- [Authors & Contact](#-authors--contact)

---

## 🎯 Data Selection

> Full list with annotations: [`papers/selection.md`](./papers/selection.md)

**Definition.** Choose a subset $\mathcal{S}^* \subseteq \mathcal{D}$ with $|\mathcal{S}^*|\le B$ that maximizes downstream performance:
$$\mathcal{S}^* = \arg\max_{\mathcal{S}\subseteq \mathcal{D},\,|\mathcal{S}|\le B}\; \operatorname{Perf}(\theta^*(\mathcal{S})).$$

The decision is **binary at the sample level**, applied *before* a sample enters a training batch. Data selection shines when (a) the prepared corpus is very large, (b) a portion of it is low-utility or harmful, and (c) compute is the bottleneck.

### Offline selection

*The decision is precomputed before training and never updated.* Cheapest to deploy; cannot adapt to the evolving model state.

<details open>
<summary><b>Quality-scoring / LLM-as-judge</b></summary>

- **MoDS** — Du et al., 2023. DeBERTa-based quality scoring + k-center greedy for diversity. [[arXiv]](https://arxiv.org/abs/2311.15653)
- **Alpagasus** — Chen et al., 2023. ChatGPT-rated quality, retain only high-quality Alpaca instances. [[arXiv]](https://arxiv.org/abs/2307.08701)
- **LIFT** — Xu et al., 2023. GPT-4 rewrite-to-complexify, then deduplicate. [[arXiv]](https://arxiv.org/abs/2312.11508)
- **Superfiltering / "What Makes Good Data"** — Liu et al., ICLR 2024. Scoring models trained from GPT-3.5 labels for quality + complexity. [[arXiv]](https://arxiv.org/abs/2312.15685)
- **InsTag** — Lu et al., ICLR 2024. GPT-4-generated tags characterize complexity/diversity. [[arXiv]](https://arxiv.org/abs/2308.07074)
- **SelectLLM** — Parkar et al., 2024. Clustering + GPT-4 filtering for coverage-balanced subsets. [[arXiv]](https://arxiv.org/abs/2401.16553)

</details>

<details open>
<summary><b>Distribution-matching / coreset</b></summary>

- **TSDS** — Liu et al., NeurIPS 2024. Distribution-matching selection for task-specific fine-tuning; closed-form scoring in embedding space. [[arXiv]](https://arxiv.org/abs/2410.11847)
- **NEAR** — Distribution-based anchor retrieval (see [`papers/selection.md`](./papers/selection.md)).
- **Coreset / k-center / submodular** — classical lineage applied to instruction tuning.

</details>

### Online selection

*The selection policy is updated during training based on the current model state.* Higher wall-clock cost, but much higher ceiling.

<details open>
<summary><b>Gradient-based influence</b></summary>

- **LESS** — Xia et al., 2024. Per-example influence via low-rank gradient projection; picks samples whose gradients align with a held-out validation set. [[arXiv]](https://arxiv.org/abs/2402.04333) [[code]](https://github.com/princeton-nlp/LESS)
- **LearnAlign** — Li et al., 2025. Extends LESS-style gradient alignment to RL data selection. [[arXiv]](https://arxiv.org/abs/2506.11480)
- **Data Selection via Optimal Control** — Gu et al., 2024. Formalizes selection as optimal control over the training trajectory. [[arXiv]](https://arxiv.org/abs/2410.07064)
- **Data Efficacy for Language Model Training** — Dai et al., 2025. A theoretical lens on how data decisions propagate through training. [[arXiv]](https://arxiv.org/abs/2506.21545)

</details>

<details open>
<summary><b>Loss-based / heuristic</b></summary>

- **Loss-based selection** — keep high-loss (hard) or low-loss (confident-on-target) samples at each interval.
- **Delta Loss** — select samples with the largest loss *decrease* in a recent window (implicit difficulty curriculum).
- **Preference Curriculum** — Zhang et al., ACL 2025. Pretrain on the model's currently "preferred" data. [[paper]](https://aclanthology.org/2025.findings-acl.1234/)

</details>

<details open>
<summary><b>Black-box / non-differentiable</b></summary>

- **NICE** — Wang et al., ICML 2025. Black-box optimization (e.g. Bayesian) against non-differentiable evaluation metrics (accuracy, pass@1). [[paper]](https://openreview.net/forum?id=NICE)

</details>

<details open>
<summary><b>Per-iteration selection</b></summary>

- **OPUS** — Wang et al., 2026. Principled per-iteration data selection in pre-training with bounded overhead. [[arXiv]](https://arxiv.org/abs/2602.05400)

</details>

---

## 🧪 Data Mixture

> Full list with annotations: [`papers/mixture.md`](./papers/mixture.md)

**Definition.** Optimize a sampling distribution $\mathbf{w}\in \Delta^{K-1}$ over $K$ domains:
$$\mathbf{w}^* = \arg\min_{\mathbf{w}\in \Delta^{K-1}}\; \mathcal{L}_{\mathrm{val}}(\theta^*(\mathbf{w})).$$

Decisions are **distributional at the domain level**, applied during data sampling. Mixture is the dominant lever during **pre-training**, where corpora span heterogeneous sources (CC, C4, code, math, books, ArXiv, StackExchange).

### Offline mixture

*Weights are derived once — from a proxy model, regression, or bilevel optimization — and then used as a static mixture for the main run.*

- **DoReMi** — Xie et al., NeurIPS 2023. Train a small proxy model with Group-DRO to minimize worst-case excess loss; use the resulting domain weights to resample for the main model. [[arXiv]](https://arxiv.org/abs/2305.10429) [[code]](https://github.com/sangmichaelxie/doremi)
- **DoGE** — Fan et al., 2023. Bilevel generalization-estimation-based reweighting robust to unknown target mixtures. [[arXiv]](https://arxiv.org/abs/2310.15393)
- **REGMIX** — Liu et al., 2024. Treat mixture prediction as regression over many small proxy runs. [[arXiv]](https://arxiv.org/abs/2407.01492)
- **Sheared LLaMA (mixture component)** — Xia et al., 2023. Per-domain weights derived from reference-model losses. [[arXiv]](https://arxiv.org/abs/2310.06694)

### Online mixture

*Weights are updated during pre-training in response to live loss signals — typically via multi-armed bandits or adaptive curves.*

- **ODM** — Albalak et al., 2023. Online data mixing as Exp3 multi-armed bandit with loss-based rewards. [[arXiv]](https://arxiv.org/abs/2312.02406)
- **Aioli** — Chen et al., 2024. Unified optimization view of mixing; models cross-domain interaction via validation loss. [[arXiv]](https://arxiv.org/abs/2411.05735)
- **Adaptive Data Optimization (ADO)** — Jiang et al., 2024. Fit per-domain loss curves with scaling laws and reallocate training mass. [[arXiv]](https://arxiv.org/abs/2410.11820)
- **Actor-Critic ODM** — Ma et al., 2025. Actor-critic RL for online domain weight updates. [[arXiv]](https://arxiv.org/abs/2505.23878)
- **Dynamic Mixing for MoE-SFT** — Zhu et al., NAACL 2025. Adjust domain weights using gate-load divergence signals during MoE fine-tuning. [[paper]](https://aclanthology.org/2025.naacl-long.84/)

---

## ⚖️ Data Reweighting

> Full list with annotations: [`papers/reweighting.md`](./papers/reweighting.md)

**Definition.** Assign a continuous weight $\lambda_i \ge 0$ to each training sample, modifying the objective to:
$$\mathcal{L}_{\mathrm{reweight}}(\theta) = \sum_{i=1}^{N} \lambda_i \cdot \ell(\theta; x_i, y_i).$$

Unlike selection, reweighting *keeps every sample* but modulates its gradient contribution. Decisions are **continuous at the sample level**, applied **during backpropagation**. This is the most fine-grained paradigm, and it reduces to selection (when $\lambda_i \in \{0,1\}$) or to mixture (when all $\lambda_i$ in a domain are tied).

### Classical sample reweighting

Pre-LLM foundations from robust and curriculum learning.

- **Learning to Reweight** — Ren et al., ICML 2018. Weights derived from gradient direction on a clean held-out set; downweights noisy / mislabeled samples. [[arXiv]](https://arxiv.org/abs/1803.09050)
- **Meta-Weight-Net** — Shu et al., NeurIPS 2019. Learn an explicit weighting function via meta-learning. [[arXiv]](https://arxiv.org/abs/1902.07379)

### Reweighting for LLMs

Scaling these ideas to billion-parameter models raises new challenges: cost of per-sample signals, full-rank gradients under sharding, and interaction with sample packing.

- **Self-Influence Reweighting** — Thakkar et al., EMNLP 2023. Weights from training-dynamic self-influence signals for pre-training. [[paper]](https://aclanthology.org/2023.emnlp-main.125/)
- **Hard-Sample Reweighting** — Chen et al., 2024. "Take the bull by the horns" — emphasize hard samples for improved continual-training generalization. [[arXiv]](https://arxiv.org/abs/2402.14270)
- **Dynamic Loss-Based Reweighting** — Sow et al., 2025. Higher-loss samples get larger weights with principled damping; improves pretraining convergence. [[arXiv]](https://arxiv.org/abs/2502.06733)
- **ADAPT** — Zhao et al., 2026. Per-sample weights from embedding similarity to a validation anchor set; unifies selection, mixture, and reweighting under a common reweighting formalism, arguing online reweighting generalizes better than offline curation.

---

## 🛠 Systems & Frameworks

> Full list: [`papers/systems.md`](./papers/systems.md)

Data-centric methods rely on a handful of *model-dependent operations*: sample embeddings, inference outputs, validation feedback, and full-rank gradients. Most public implementations are single-GPU prototypes that do **not** scale. A few projects aim to fix this.

| Project | Scope | Distinctive capability |
|---|---|---|
| [**DataFlex**](https://github.com/haolpku/DataFlex) | Selection + Mixture + Reweighting, on top of LLaMA-Factory | Unified trainer abstractions (Select / Mix / Weight); full-rank gradient acquisition under **DeepSpeed ZeRO-3** via `safe_get_full_grad`; drop-in replacement for standard LLM training. First unified benchmark for data-centric dynamic training. |
| [**Mixtera**](https://github.com/eth-easl/mixtera) | Declarative data plane for mixture & ordering | Specify *which* samples, *in what proportion*, *in what order*, with dynamic mixture adjustment at the data-access layer. |
| [**LLaMA-Factory**](https://github.com/hiyouga/LLaMA-Factory) | General LLM fine-tuning | Base layer many data-centric systems build on; 100+ supported models. |
| [**LESS (official)**](https://github.com/princeton-nlp/LESS) | Gradient-based selection | Reference implementation; single-GPU only. |
| [**DoReMi (official)**](https://github.com/sangmichaelxie/doremi) | Offline mixture | Three-step proxy-model pipeline; limited multi-node support. |
| [**DataFlow**](https://github.com/OpenDCAI/DataFlow) | Pre-training data *preparation* + workflow automation | Pairs well with data-centric training at the corpus side. |

**Why this matters.** A method is only as useful as its implementation scales. A key empirical finding from the [DataFlex benchmark](https://arxiv.org/abs/2603.14712): moving LESS from single-GPU to 8×GPU under ZeRO-3 cuts runtime by ~57% *and* improves accuracy — an engineering win that was simply unavailable in the original codebase.

---

## 📊 Benchmarks & Empirical Takeaways

Representative numbers from the [DataFlex](https://arxiv.org/abs/2603.14712) unified benchmark (seven selection algorithms, two mixture methods, one reweighting method — all under a single trainer interface):

### Data selection (SFT, Open-Hermes-2.5, MMLU)

| Method | Mode | Mistral-7B | Llama-3.2-3B |
|---|---|---|---|
| Static full-data | — | 0.394 | 0.319 |
| Random | — | 0.393 | 0.431 |
| Loss | Online | 0.400 | 0.429 |
| Delta Loss | Online | 0.412 | 0.434 |
| NICE | Online | 0.418 | 0.428 |
| NEAR | Offline | 0.419 | 0.344 |
| TSDS | Offline | 0.429 | 0.345 |
| **Reweight (loss-based)** | Online | **0.429** | **0.453** |
| **LESS** (online-extended) | Online | **0.452** | 0.450 |

**Takeaways.** *(i)* Online methods that use model-dependent signals (LESS, Reweight, Delta Loss) consistently top the table. *(ii)* The gap is **model-size dependent**: +5.8 pp on Mistral-7B, +13.4 pp on Llama-3.2-3B — smaller models benefit *more* from careful data handling. *(iii)* Offline methods converge faster early but plateau.

### Data mixture (pre-training, Qwen2.5-1.5B, SlimPajama)

| Method | Mode | SlimPajama-6B MMLU | SlimPajama-30B MMLU | 30B overall log-PPL |
|---|---|---|---|---|
| Natural proportions | — | 25.27 | 25.51 | 3.584 |
| **DoReMi** | Offline | 25.84 | **25.97** | 3.562 |
| **ODM** | Online | **26.04** | 25.63 | **3.429** |

**Takeaways.** DoReMi & ODM are **complementary**: DoReMi improves perplexity on *high-resource* domains (CC, C4); ODM wins on *specialized* domains (StackExchange, ArXiv, Book). At 30B, the static baseline wins zero domains.

### System efficiency

| Method | Original | DataFlex (unified) | Speedup |
|---|---|---|---|
| LESS, ratio 0.05, 1×GPU | 1,640 s | 1,579 s | −3.7% |
| LESS, ratio 0.5, 1×GPU  | — | — | −7.1% |
| LESS, ratio 1.0, 8×GPU (ZeRO-3) | 30,239 s (1×GPU only) | **12,965 s** | **−57.1%** |
| MoE-SFT online mixer | 18,919 s | **18,062 s** | −4.5% |

The biggest win is **architectural**: full-rank gradient acquisition under ZeRO-3 turns single-GPU prototypes into multi-node systems without algorithmic changes.

---

## 📚 Related Surveys

- **Towards Next-Generation LLM Training: From the Data-Centric Perspective** — Liang et al., 2026. The most direct companion to this list. [[arXiv]](https://arxiv.org/abs/2603.14712)
- **Data Preparation for Large Language Models** — Liang et al., JCST 2026. Focuses on the *preparation* side (cleaning, filtering, dedup, synthesis) — complementary to the *training* side tracked here. [[Springer]](https://link.springer.com/article/10.1007/s11390-026-5948-8) · [[Awesome list]](https://github.com/haolpku/Awesome-LLM-Data-Preparation)
- **DataFlow** — Liang et al., 2025. LLM-driven unified data preparation & workflow automation. [[arXiv]](https://arxiv.org/abs/2512.16676)
- **Data-Centric AI: Perspectives & Challenges** — Zha et al., 2023/2025.
- **A Survey on Data-Centric LLMs** — Zhou et al., 2025.
- **Data Management for LLMs** — Wang et al., 2023.
- **Multimodal LLMs from a Data-Centric Perspective** — Bai et al., 2024.

See [`papers/surveys.md`](./papers/surveys.md) for full annotations.

---

## 🚀 Starter kit (what we recommend running first)

If you have one afternoon and eight GPUs, run this menu:

1. **Baseline** — standard full-data SFT in LLaMA-Factory on Open-Hermes-2.5 (100k subset).
2. **Offline selection** — add **TSDS** or **NEAR** via DataFlex; compare MMLU after 1 epoch.
3. **Online selection** — add **LESS** (online-extended) with `warmup_step=100, update_step=50, update_times=30`.
4. **Reweighting** — add **loss-based Reweight**; observe Llama-3.2-3B jump from 0.319 → 0.453 MMLU.
5. **Mixture (if pre-training)** — swap natural SlimPajama proportions for **DoReMi** or **ODM**.
6. **Ablate scheduling** — try `update_step∈{20,50,100,200}`; online methods are surprisingly robust to this knob.

If you have one afternoon and *one* GPU, just read `papers/selection.md` end-to-end and browse [DataFlex](https://github.com/haolpku/DataFlex) examples.

---

## 🤝 Contributing

We enthusiastically welcome community contributions — this is a living list.

**Fastest path:**
1. Open an **Issue** using the [*Add a paper*](./.github/ISSUE_TEMPLATE/add-paper.yml) template — paste the title, year, venue, and one-line contribution. We will add it.
2. Or open a **PR** editing the right file in [`papers/`](./papers). See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for the 30-second format.

Please be specific about *which paradigm* (Selection / Mixture / Reweighting) and *which timing mode* (Online / Offline) a new paper belongs to — that is what makes this list more useful than a generic LLM list.

---

## 📄 Citation

If this repository helps your research, please cite the companion survey and the DataFlex system:

```bibtex
@article{liang2026datacentric,
  title   = {Towards Next-Generation LLM Training: From the Data-Centric Perspective},
  author  = {Liang, Hao and Zhao, Zhengyang and Han, Zhaoyang and Qiang, Meiyi and
             Ma, Xiaochen and Zeng, Bohan and Cai, Qifeng and Li, Zhiyu and
             Tang, Linpeng and Zhang, Wentao and others},
  journal = {arXiv preprint arXiv:2603.14712},
  year    = {2026}
}

@article{dataflex2026,
  title   = {DataFlex: A Unified Framework for Data-Centric Dynamic Training of Large Language Models},
  author  = {Anonymous},
  journal = {NeurIPS (under review)},
  year    = {2026}
}
```

For the data-**preparation** side (collection, cleaning, dedup, synthesis), please cite:

```bibtex
@article{liang2026dataprep,
  title     = {Data Preparation for Large Language Models},
  author    = {Liang, Hao and Wong, Zhen Hao and Liu, Ruitong and Wang, Yuhan and
               Qiang, Meiyi and Zhao, Zhengyang and Shen, Chengyu and He, Conghui and
               Zhang, Wentao and Cui, Bin},
  journal   = {Journal of Computer Science and Technology},
  volume    = {41},
  number    = {1},
  pages     = {289--317},
  year      = {2026},
  publisher = {Springer},
  doi       = {10.1007/s11390-026-5948-8}
}
```

---

## 📈 Star History

<a href="https://star-history.com/#haolpku/Awesome-Data-Centric-Training&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=haolpku/Awesome-Data-Centric-Training&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=haolpku/Awesome-Data-Centric-Training&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=haolpku/Awesome-Data-Centric-Training&type=Date" />
  </picture>
</a>

---

## 👥 Authors & Contact

This repository is maintained by researchers at **Peking University**, **Beijing Zhongguancun Academy**, and **Shanghai AI Laboratory**, in conjunction with the DataFlex system and the *Next-Generation LLM Training* survey.

- **Hao Liang** (梁昊) — hao.liang@stu.pku.edu.cn
- **Zhengyang Zhao** (赵正阳), **Zhaoyang Han** (韩兆阳), **Meiyi Qiang** (强美伊), **Xiaochen Ma** (马骁晨), **Bohan Zeng** (曾博涵), **Qifeng Cai** (蔡启峰)
- **Wentao Zhang** (张文涛) — wentao.zhang@pku.edu.cn
- **Bin Cui** (崔斌), corresponding author — bin.cui@pku.edu.cn

> Found a bug, a missing paper, or a broken link? [Open an issue](../../issues) — we read them all.

---

<div align="center">

**If this repository helps you, please consider giving it a ⭐ — that is how we know to keep shipping updates.**

*Last updated: 2026-04. Maintained alongside the arXiv survey [`2603.14712`](https://arxiv.org/abs/2603.14712) and the [DataFlex](https://github.com/haolpku/DataFlex) system.*

</div>
