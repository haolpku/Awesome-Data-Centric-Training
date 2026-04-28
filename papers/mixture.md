# 📗 Data Mixture — Annotated Papers

> Back to [main README](../README.md) · Companions: [`selection.md`](./selection.md) · [`reweighting.md`](./reweighting.md) · [`systems.md`](./systems.md) · [`surveys.md`](./surveys.md)

**What.** Given a corpus partitioned into $K$ domains, optimize the sampling distribution $\mathbf{w}\in \Delta^{K-1}$ (the probability simplex) that minimizes a validation criterion:
$$\mathbf{w}^* = \arg\min_{\mathbf{w}\in \Delta^{K-1}}\; \mathcal{L}_{\mathrm{val}}(\theta^*(\mathbf{w})).$$

Decisions are **distributions at the domain level**, applied **during data sampling**. Mixture is the dominant lever in **pre-training**, where multi-source corpora (CC, C4, code, math, books, ArXiv, StackExchange, Wikipedia, …) make *what proportion* a first-class design decision.

---

## Table of Contents

- [Offline mixture](#offline-mixture)
- [Online mixture](#online-mixture)
- [Mixture for MoE / SFT settings](#mixture-for-moe--sft-settings)
- [Pre-LLM foundations](#pre-llm-foundations)
- [Empirical takeaways](#empirical-takeaways)

---

## Offline mixture

*Domain weights are derived once — from a proxy model, regression, or bilevel optimization — then used as a static mixture for the main run.*

- **DoReMi** — Xie et al., NeurIPS 2023. Train a small proxy model with Group-DRO on *excess loss* over a reference model; use the converged domain weights to resample for the target model. Works remarkably well as a drop-in for multi-domain pre-training. [[arXiv]](https://arxiv.org/abs/2305.10429) [[code]](https://github.com/sangmichaelxie/doremi)
- **DoGE** — Fan et al., 2023. Bilevel formulation of domain reweighting with generalization estimation; robust to unknown / shifted target mixtures. [[arXiv]](https://arxiv.org/abs/2310.15393)
- **REGMIX** — Liu et al., 2024. Treat mixture optimization as a regression problem over many small proxy runs; fast and scalable. [[arXiv]](https://arxiv.org/abs/2407.01492)
- **Sheared LLaMA (mixture component)** — Xia et al., 2023. Per-domain weights from reference-model losses; paired with structured pruning to accelerate pre-training. [[arXiv]](https://arxiv.org/abs/2310.06694)

**Takeaways for offline.** Single-shot, cheap at main-run time, composes with any trainer. Weaknesses: cost of the proxy run, mixture can become stale as the model's needs shift.

---

## Online mixture

*Domain weights are updated during pre-training based on live loss / reward signals — multi-armed bandits are the dominant design pattern.*

- **ODM** — Albalak et al., 2023. Online data mixing as the classical Exp3 multi-armed bandit; each domain is an arm, each batch yields a loss-based reward. Establishes that dynamic mixtures beat static ones on SlimPajama. [[arXiv]](https://arxiv.org/abs/2312.02406)
- **Aioli** — Chen et al., 2024. A unified optimization framework for mixing; explicitly models *cross-domain interactions* — how training on domain A affects validation loss in domain B. [[arXiv]](https://arxiv.org/abs/2411.05735)
- **Adaptive Data Optimization (ADO)** — Jiang et al., 2024. Fit per-domain loss curves with scaling laws and reallocate training mass to maximize global loss descent. [[arXiv]](https://arxiv.org/abs/2410.11820)
- **Actor-Critic ODM** — Ma et al., 2025. Replace Exp3 with actor-critic RL; smoother allocation, better on long pre-training schedules. [[arXiv]](https://arxiv.org/abs/2505.23878)

---

## Mixture for MoE / SFT settings

Mixture is not only a pre-training tool. Recent work brings it into SFT and MoE routing.

- **Dynamic Mixing for MoE-SFT** — Zhu et al., NAACL 2025. Adjust SFT domain weights using *gate-load divergence* signals every $m$ steps; improves instruction-tuning quality for LLaMA-MoE. [[paper]](https://aclanthology.org/2025.naacl-long.84/)
- **LLaMA-MoE** — Zhu et al., EMNLP 2024. The MoE backbone reused in many dynamic-mixture experiments. [[paper]](https://aclanthology.org/2024.emnlp-main.1020/)

---

## Pre-LLM foundations

- **Group DRO** (Sagawa et al., ICLR 2020). The minimax-over-groups objective that DoReMi builds on.
- **Mixture-of-distributions in multi-task learning.** Long lineage; DoReMi / ODM are the LLM reincarnations.

---

## Empirical takeaways

From the [DataFlex benchmark](https://arxiv.org/abs/2603.14712): Qwen2.5-1.5B pre-trained from scratch on SlimPajama.

### SlimPajama-6B

| Method | MMLU (↑) | Overall log-PPL (↓) |
|---|---|---|
| Natural proportions | 25.27 | 4.143 |
| **DoReMi** (offline) | 25.84 | **4.134** |
| **ODM** (online) | **26.04** | 4.142 |

### SlimPajama-30B

| Method | MMLU (↑) | Overall log-PPL (↓) |
|---|---|---|
| Natural proportions | 25.51 | 3.584 |
| **DoReMi** (offline) | **25.97** | 3.562 |
| **ODM** (online) | 25.63 | **3.429** |

**Pattern.**
- At 30B scale the static baseline wins **zero** domains — dynamic mixtures consistently help.
- DoReMi and ODM are **complementary**: DoReMi wins on *high-resource* domains (CC, C4); ODM wins on *specialized* domains (ArXiv, StackExchange, Book).
- DoReMi requires a proxy-model pipeline before the main run; ODM avoids that at the cost of per-step bookkeeping. Choose by compute budget.

---

## Gotchas for practitioners

- **Proxy-model mismatch.** DoReMi-style weights are tuned on a small proxy; they may not transfer perfectly to a 10× larger target model. Validate on a scaled-down run first.
- **Bandit stationarity.** ODM / Exp3 assume quasi-stationary rewards. For very long runs, ADO's scaling-law fit can be more stable.
- **Domain granularity.** "Code" is not one domain; Python, C, and JavaScript have different loss dynamics. Finer partitions usually help but need more statistical horsepower per arm.
- **Compatibility with ZeRO-3.** Most public implementations are single-node. See [`systems.md`](./systems.md) for scalable implementations.

---

## Contributing

New paper? See [`CONTRIBUTING.md`](../CONTRIBUTING.md). Tag **Offline** / **Online** and list the **signal** used (validation loss / excess loss / bandit reward / regression).
