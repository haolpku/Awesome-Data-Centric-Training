# 📙 Data Reweighting — Annotated Papers

> Back to [main README](../README.md) · Companions: [`selection.md`](./selection.md) · [`mixture.md`](./mixture.md) · [`systems.md`](./systems.md) · [`surveys.md`](./surveys.md)

**What.** Assign a continuous scalar weight $\lambda_i \ge 0$ to each training sample and modify the training objective to:
$$\mathcal{L}_{\mathrm{reweight}}(\theta) = \sum_{i=1}^{N} \lambda_i \cdot \ell(\theta; x_i, y_i).$$

Every sample is retained, but its gradient contribution is modulated. Decisions are **continuous at the sample level** and applied **during backpropagation** — the finest-grained of the three paradigms.

**Reductions.**
- $\lambda_i \in \{0,1\}$ ⇒ data **selection**.
- $\lambda_i = w_k / |\mathcal{D}_k|$ (shared within domain) ⇒ data **mixture**.
- $\lambda_i \in \mathbb{R}_{\ge 0}$ (free) ⇒ general **reweighting**.

So reweighting is the *most general* data-centric paradigm — but it is also the *most expensive* per step, because every sample must be forwarded at least up to its loss before the weight can be applied.

---

## Table of Contents

- [Classical sample reweighting](#classical-sample-reweighting)
- [Reweighting for LLMs](#reweighting-for-llms)
- [Unification with selection & mixture](#unification-with-selection--mixture)
- [Practical gotchas](#practical-gotchas)

---

## Classical sample reweighting

Pre-LLM foundations from robust learning and curriculum learning.

- **Learning to Reweight** — Ren et al., ICML 2018. Weights are derived from the gradient direction on a clean held-out set; downweights noisy or mislabeled samples. The meta-learning ancestor of LESS. [[arXiv]](https://arxiv.org/abs/1803.09050)
- **Meta-Weight-Net** — Shu et al., NeurIPS 2019. Learn an *explicit* weighting function $\lambda(\ell_i) = \mathrm{MLP}_\phi(\ell_i)$ via meta-learning; avoids per-step second-order computation. [[arXiv]](https://arxiv.org/abs/1902.07379)
- **Focal / self-paced / curriculum weighting.** The broader family; hard-sample or easy-first schedules.

---

## Reweighting for LLMs

Scaling classical ideas to billion-parameter LLMs raises new challenges:

1. Per-sample signals (influence, gradient norm) are expensive at scale.
2. Full-rank gradients are sharded under ZeRO-3 / FSDP.
3. Sample packing / cross-entropy reduction interacts with per-sample weighting.
4. Most methods need a validation anchor set, which is a new artifact to curate.

Recent work addresses these one by one.

- **Self-Influence Reweighting** — Thakkar et al., EMNLP 2023. Per-sample weights from training-dynamic self-influence signals (how much a sample's own loss moves when it is used). Applied to pre-training. [[paper]](https://aclanthology.org/2023.emnlp-main.125/)
- **Hard-Sample Reweighting** ("Take the Bull by the Horns") — Chen et al., 2024. Emphasize hard samples during continual training; shows consistent generalization gains on language-model continual pretraining. [[arXiv]](https://arxiv.org/abs/2402.14270)
- **Dynamic Loss-Based Reweighting** — Sow et al., 2025. $\lambda_i = f(\ell_i)$ for a monotone $f$ (higher loss → higher weight), with principled damping to avoid divergence. The cheapest of the three — only needs the per-sample training loss you are already computing. [[arXiv]](https://arxiv.org/abs/2502.06733)
- **ADAPT** — Zhao et al., 2026. Per-sample weights from similarity between each sample's embedding and a *validation anchor set*; argues (with experiments) that online reweighting generalizes better than offline curation. Provides the unification formalism that selection ⊂ mixture ⊂ reweighting.

---

## Unification with selection & mixture

A recurring theme in the 2025–2026 literature: **selection and mixture are special cases of reweighting**.

- **Selection as 0/1 reweighting.** Setting $\lambda_i \in \{0,1\}$ recovers the selection objective; samples with $\lambda_i = 0$ contribute no gradient.
- **Mixture as domain-level reweighting.** If every sample in domain $\mathcal{D}_k$ shares weight $\lambda_i = w_k / |\mathcal{D}_k|$ for $\mathbf{w} \in \Delta^{K-1}$, the mixture objective is recovered.
- **General reweighting.** Free $\lambda_i \ge 0$.

This unification is *conceptually* clean but does not remove the *engineering* distinction: selection / mixture can decide *before* a sample is even forwarded (saving compute); reweighting must forward every sample to compute $\ell_i$ before applying $\lambda_i$. [DataFlex](https://github.com/haolpku/DataFlex) therefore still exposes three trainers (Select / Mix / Weight) — they share the unified formalism but differ in *when* the decision intervenes in the pipeline.

---

## Empirical takeaways

From the [DataFlex benchmark](https://arxiv.org/abs/2603.14712) (Open-Hermes-2.5 100k, MMLU):

| Backbone     | Static full-data | Loss Reweight | Δ       |
|--------------|------------------|---------------|---------|
| Mistral-7B   | 0.394            | 0.429         | **+3.5 pp** |
| Llama-3.2-3B | 0.319            | **0.453**     | **+13.4 pp** |

Reweighting is remarkably cheap (it needs only the per-sample loss you already compute), and on the smaller backbone it **beats every selection method tried**. This is arguably the most under-rated paradigm — start here if you don't want to pay for gradient projection.

---

## Practical gotchas

- **Normalization.** If weights are not re-normalized to preserve the effective batch size, the optimizer's implicit learning rate changes. Prefer $\sum_i \lambda_i = N$ within a batch.
- **Sample packing.** Reweighting interacts subtly with packed sequences (multiple samples concatenated into one forward). Either unpack for weighting, or weight *per token* using a mask.
- **Reduction = "none".** Compute per-sample loss with reduction disabled, apply $\lambda_i$, then reduce to scalar — not the reverse.
- **Cold-start damping.** Very early in training, losses are all high. Pure loss-based $\lambda_i = \ell_i$ explodes; use a warm-up or a bounded function (e.g. $\ell_i / (1 + \bar{\ell})$).
- **Gradient accumulation.** Weights should apply at the micro-batch level, not after accumulation; otherwise batches are re-weighted after the fact.

---

## Contributing

New paper? See [`CONTRIBUTING.md`](../CONTRIBUTING.md). Specify the **signal** ($\ell_i$, influence, embedding similarity, …) and the **scope** (pre-training / continual / SFT / RLHF).
