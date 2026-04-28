# 📘 Data Selection — Annotated Papers

> Back to [main README](../README.md) · Companions: [`mixture.md`](./mixture.md) · [`reweighting.md`](./reweighting.md) · [`systems.md`](./systems.md) · [`surveys.md`](./surveys.md)

**What.** Given a training corpus $\mathcal{D}$ and a budget $B$, choose a subset $\mathcal{S}^* \subseteq \mathcal{D}$, $|\mathcal{S}^*|\le B$, that maximizes downstream performance. Decisions are **binary at the sample level** and applied **before the batch enters the trainer**.

**When to use.** Large prepared corpus with low-utility tails; compute-bounded training; or you just want to train on 10% of the data and reach the same MMLU.

---

## Table of Contents

- [Offline selection](#offline-selection)
  - [Quality / LLM-as-judge](#quality--llm-as-judge)
  - [Distribution-matching / coreset](#distribution-matching--coreset)
- [Online selection](#online-selection)
  - [Gradient-based influence](#gradient-based-influence)
  - [Loss-based / heuristic](#loss-based--heuristic)
  - [Black-box / non-differentiable](#black-box--non-differentiable)
  - [Per-iteration selection](#per-iteration-selection)
- [Theoretical foundations](#theoretical-foundations)

---

## Offline selection

*Decisions are precomputed once, before training, and do not adapt.*

### Quality / LLM-as-judge

- **MoDS** — Du et al., 2023. DeBERTa-based quality scoring combined with k-center greedy to preserve diversity; standard offline baseline for instruction tuning. [[arXiv]](https://arxiv.org/abs/2311.15653)
- **Alpagasus** — Chen et al., 2023. ChatGPT-rated quality scores retain only the top Alpaca instances; shows that aggressive quality filtering can beat full-data SFT. [[arXiv]](https://arxiv.org/abs/2307.08701)
- **LIFT** — Xu et al., 2023. GPT-4 rewrites training examples to raise complexity, then deduplicates. [[arXiv]](https://arxiv.org/abs/2312.11508)
- **Superfiltering / What Makes Good Data** — Liu et al., ICLR 2024. Train a small scoring model from `gpt-3.5-turbo-0613` labels to estimate both quality and complexity jointly. [[arXiv]](https://arxiv.org/abs/2312.15685)
- **InsTag** — Lu et al., ICLR 2024. GPT-4-generated semantic tags characterize per-sample complexity and diversity; widely reused. [[arXiv]](https://arxiv.org/abs/2308.07074)
- **SelectLLM** — Parkar et al., 2024. Clustering + GPT-4-based filtering to balance quality and coverage. [[arXiv]](https://arxiv.org/abs/2401.16553)

### Distribution-matching / coreset

- **TSDS** — Liu et al., NeurIPS 2024. Distribution-matching selection for task-specific fine-tuning; closed-form per-sample scoring in an embedding space against a validation anchor set. [[arXiv]](https://arxiv.org/abs/2410.11847)
- **NEAR** — Distribution-based nearest-anchor retrieval; simple and cheap, good early baseline.
- **Coreset classics.** k-center, submodular (facility location), sensitivity-based importance — originally developed outside LLMs but still the right first call for small SFT corpora.

**Takeaways for offline.** Easy to deploy, no training-loop integration, competitive when the corpus is noisy. Two known weaknesses: (a) cannot adapt to the evolving model, (b) the score model becomes a new hyperparameter.

---

## Online selection

*The selector observes the current model / optimizer state and updates its decision during training.*

### Gradient-based influence

- **LESS** — Xia et al., 2024. Low-rank random projection of per-example gradients, cosine-aligned with a held-out validation gradient. The canonical online gradient-based selector for instruction tuning. [[arXiv]](https://arxiv.org/abs/2402.04333) [[code]](https://github.com/princeton-nlp/LESS)
- **Online-LESS** — The DataFlex extension, 2026. Recomputes projected gradients at configurable intervals using the *evolving* model and optimizer state; original LESS is offline with a fixed reference model. [[DataFlex]](https://github.com/haolpku/DataFlex)
- **LearnAlign** — Li et al., 2025. Gradient-alignment selection for RL / reasoning data; extends LESS-style ideas to RLVR settings. [[arXiv]](https://arxiv.org/abs/2506.11480)

**Gotchas.** Full-rank gradients are never materialized under DeepSpeed ZeRO-3 / FSDP. Scalable implementations reconstruct them via `safe_get_full_grad` (see [`systems.md`](./systems.md)).

### Loss-based / heuristic

- **Loss-based selection.** Keep high-loss (hard) or low-loss (confident-on-target) samples at each interval. Simple, cheap, surprisingly competitive.
- **Delta Loss.** Select samples with the largest loss *decrease* over a recent window — an implicit "what the model is currently learning" signal; empirically strong and nearly free.
- **Preference Curriculum** — Zhang et al., ACL 2025. Pretrain on data the model currently "prefers" (low perplexity). [[paper]](https://aclanthology.org/2025.findings-acl.1234/)

### Black-box / non-differentiable

- **NICE** — Wang et al., ICML 2025. Black-box optimization over evaluation metrics that are *not* differentiable (accuracy, pass@1, win-rate). Uses Bayesian-style utility estimates over candidate subsets. [[paper]](https://openreview.net/forum?id=NICE)

### Per-iteration selection

- **OPUS** — Wang et al., 2026. Principled per-iteration data selection in LLM pre-training with bounded overhead; selection decisions refreshed every optimizer step. [[arXiv]](https://arxiv.org/abs/2602.05400)

---

## Theoretical foundations

- **Data Selection via Optimal Control** — Gu et al., 2024. Cast selection as optimal control over the training trajectory; derive principled selection policies. [[arXiv]](https://arxiv.org/abs/2410.07064)
- **Data Efficacy for Language Model Training** — Dai et al., 2025. A theoretical lens on how per-sample data decisions propagate through training. [[arXiv]](https://arxiv.org/abs/2506.21545)
- **Learning to Reweight** — Ren et al., ICML 2018. The classical gradient-alignment view, which LESS revives at LLM scale. [[arXiv]](https://arxiv.org/abs/1803.09050)

---

## Empirical takeaways (DataFlex benchmark)

On Mistral-7B / Llama-3.2-3B, Open-Hermes-2.5 (100k), MMLU:

| Method           | Mode    | Mistral-7B | Llama-3.2-3B |
|------------------|---------|------------|--------------|
| Static full-data | —       | 0.394      | 0.319        |
| Random           | —       | 0.393      | 0.431        |
| Loss             | Online  | 0.400      | 0.429        |
| Delta Loss       | Online  | 0.412      | 0.434        |
| NICE             | Online  | 0.418      | 0.428        |
| NEAR             | Offline | 0.419      | 0.344        |
| TSDS             | Offline | 0.429      | 0.345        |
| Reweight         | Online  | 0.429      | **0.453**    |
| **LESS** (online)| Online  | **0.452**  | 0.450        |

- Online ≥ offline on the smaller model; offline keeps up on the 7B.
- Gradient-based LESS tops the list on Mistral; loss-based reweighting tops it on Llama-3.2-3B.
- Random baseline is stronger than people expect — any claim of "+3 pp" should beat this bar.

---

## Contributing

New paper? See [`CONTRIBUTING.md`](../CONTRIBUTING.md). Tag your entry as **Offline** or **Online**, and specify the **signal type** (gradient / loss / distribution / LLM-judge / black-box).
