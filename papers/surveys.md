# 📚 Related Surveys

> Back to [main README](../README.md) · Companions: [`selection.md`](./selection.md) · [`mixture.md`](./mixture.md) · [`reweighting.md`](./reweighting.md) · [`systems.md`](./systems.md)

Surveys that overlap with *Data-Centric Training*, ordered from most-to-least overlap with the scope of this repository.

---

## Direct companions

- **Towards Next-Generation LLM Training: From the Data-Centric Perspective** — Liang et al., 2026. The closest companion to this list. Discusses selection, mixture, reweighting, and systems in one place; the taxonomy in our README mirrors this paper. [[arXiv]](https://arxiv.org/abs/2603.14712)
- **Data Preparation for Large Language Models** — Liang et al., JCST 2026. Focuses on the **preparation** side (crawling, cleaning, deduplication, synthesis). If this repository is about what happens *inside* the training loop, this survey covers what happens *before* it. [[Springer]](https://link.springer.com/article/10.1007/s11390-026-5948-8) · [[Awesome list]](https://github.com/haolpku/Awesome-LLM-Data-Preparation)

## Adjacent surveys

- **DataFlow: An LLM-Driven Framework for Unified Data Preparation and Workflow Automation** — Liang et al., 2025. A systems-oriented take on data preparation. [[arXiv]](https://arxiv.org/abs/2512.16676)
- **A Survey on Data-Centric LLMs** — Zhou et al., 2025.
- **Data Management for LLMs** — Wang et al., 2023.
- **Datasets for LLMs: A Survey** — Liu et al., 2024.
- **Data-Centric AI: Perspectives and Challenges** — Zha et al., 2023 / 2025. Broader than LLMs, but foundational.
- **A Survey of Multimodal LLMs from a Data-Centric Perspective** — Bai et al., 2024. Sister domain (multimodal); many selection / mixture ideas carry over. [[arXiv]](https://arxiv.org/abs/2405.16640)

## Classical foundations

- **Learning to Reweight Examples for Robust Deep Learning** — Ren et al., ICML 2018. The meta-learning ancestor of LESS and ADAPT. [[arXiv]](https://arxiv.org/abs/1803.09050)
- **Distributionally Robust Optimization (Group DRO)** — Sagawa et al., ICLR 2020. Foundations of DoReMi.

---

## How this list is different

Surveys are great for depth; this repo is optimized for **breadth + currency + code-pointers**. If you are starting a project tomorrow, use the surveys above for context and this repo for tracking the latest method + its implementation.

---

## Contributing

Missing an important survey? See [`CONTRIBUTING.md`](../CONTRIBUTING.md).
