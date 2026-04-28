# 🛠 Systems & Frameworks for Data-Centric Training

> Back to [main README](../README.md) · Companions: [`selection.md`](./selection.md) · [`mixture.md`](./mixture.md) · [`reweighting.md`](./reweighting.md) · [`surveys.md`](./surveys.md)

Data-centric algorithms only matter if they **run**. Single-GPU prototypes that do not scale past a 100k SFT run have limited research value for modern LLM training. This page tracks **frameworks, infrastructure, and engineering tricks** that turn data-centric methods into production training components.

---

## Table of Contents

- [Unified frameworks](#unified-frameworks)
- [Reference implementations of single methods](#reference-implementations-of-single-methods)
- [Core system primitives](#core-system-primitives)
  - [Full-rank gradient acquisition under ZeRO-3 / FSDP](#full-rank-gradient-acquisition-under-zero-3--fsdp)
  - [Trainer–component interaction patterns](#trainer-component-interaction-patterns)
  - [Efficient model-dependent operations](#efficient-model-dependent-operations)
- [Engineering-comparison table](#engineering-comparison-table)

---

## Unified frameworks

Frameworks that host *multiple* data-centric paradigms under a single interface — the fastest path to apples-to-apples comparison.

- **DataFlex** — 2026. A unified data-centric *dynamic* training framework built on top of LLaMA-Factory. Provides three trainer abstractions (**Select Trainer**, **Mix Trainer**, **Weight Trainer**) plus pluggable selectors / mixers / weighters. Ships seven selection algorithms, two mixture methods, and one reweighting method behind a single YAML config. Full-rank gradient acquisition under DeepSpeed ZeRO-3 via `safe_get_full_grad` is *solved* at the system level. [[repo]](https://github.com/haolpku/DataFlex) [[paper]](https://arxiv.org/abs/2603.14712)
- **Mixtera** — Böther et al., 2025. A declarative *data plane* for foundation-model training: specify which samples, in what proportion, in what order; supports dynamic mixture adjustment at the data-access layer. Complements trainer-side frameworks like DataFlex. [[arXiv]](https://arxiv.org/abs/2502.19790)
- **LLaMA-Factory** — Zheng et al., ACL 2024 (Demo). The workhorse training framework many data-centric systems extend. 100+ supported backbones, LoRA / QLoRA / full-parameter, DeepSpeed / FSDP integration. [[paper]](https://aclanthology.org/2024.acl-demos.38/) [[repo]](https://github.com/hiyouga/LLaMA-Factory)

---

## Reference implementations of single methods

Useful to read, but most of these are single-GPU prototypes with pinned dependencies. For production use, prefer the unified frameworks above.

- **LESS (official)** — Princeton NLP, 2024. Single-GPU; pins `transformers 4.36.2`, which blocks Llama-3 / Qwen-2.5; pipeline is fragmented scripts. [[repo]](https://github.com/princeton-nlp/LESS)
- **DoReMi (official)** — Xie et al., 2023. Three-step proxy-model pipeline; no native multi-node support; strict offline preprocessing. [[repo]](https://github.com/sangmichaelxie/doremi)
- **DoGE / REGMIX / ODM / Aioli / ADO** — usually released as research-grade code; single-node, limited config surface.

**Related on the preparation side** (not training, but complementary):

- **DataFlow** — OpenDCAI, 2025. LLM-driven framework for unified *data preparation* and workflow automation. Plugs in before the trainer. [[arXiv]](https://arxiv.org/abs/2512.16676) [[repo]](https://github.com/OpenDCAI/DataFlow)
- **Data-Juicer** — Alibaba, 2024. Extensible data-processing library for LLMs. [[repo]](https://github.com/modelscope/data-juicer)
- **NeMo Curator** — NVIDIA. GPU-accelerated corpus curation & deduplication. [[repo]](https://github.com/NVIDIA/NeMo-Curator)

---

## Core system primitives

Data-centric methods all require a common set of *model-dependent operations*:

1. Sample **embeddings** (for distribution-based methods like TSDS, NEAR).
2. **Inference outputs** / per-sample losses (for loss-based selection, reweighting).
3. **Validation feedback** (for influence estimation, bandits).
4. Full-rank **gradients** (for LESS, LearnAlign, influence-style methods).

Most of these are straightforward on one GPU. **Under distributed training**, they are not. A scalable data-centric framework must solve them once, at the system level, so algorithm authors don't re-implement them per method.

### Full-rank gradient acquisition under ZeRO-3 / FSDP

**The hardest primitive.** Under DeepSpeed ZeRO-3 or PyTorch FSDP, parameters, gradients, and optimizer states are sharded across data-parallel workers — *no single rank ever holds a full-rank gradient*. Naive per-sample gradient extraction either silently returns a zero-padded shard or crashes with a shape mismatch.

**Solution** (as used in [DataFlex](https://github.com/haolpku/DataFlex)):

- Use DeepSpeed's `safe_get_full_grad` to reconstruct full-parameter gradients from sharded partitions on demand.
- Use `safe_get_full_optimizer_state` to access Adam moments (needed for LESS-style influence projection).
- Expose the reconstructed tensor to selectors / weighters through a uniform API, so the same algorithm code works on 1 GPU, 8 GPUs, or 32 GPUs across 4 nodes.

This is the capability that turns the original LESS single-GPU prototype into the 57%-faster 8×H20 implementation reported in the DataFlex benchmark.

### Trainer–component interaction patterns

Three patterns in use:

| Trainer        | Pattern                                     | Frequency                                                |
|----------------|---------------------------------------------|----------------------------------------------------------|
| Select Trainer | Pause → invoke selector → rebuild dataloader| Every `update_step` after `warmup_step`, `update_times`× |
| Mix Trainer    | Pause → update domain weights → resample    | Every `update_step` after `warmup_step`                  |
| Weight Trainer | Forward (no reduction) → weight → backprop  | **Every step** after warmup                              |

A good framework hides all three behind the same registry and pluggable-component API. Adding a new algorithm is then: write a subclass, register it with a decorator, reference it by name in the YAML config.

### Efficient model-dependent operations

- **Don't do it every step.** Gradient-based selection is expensive; running it every step wastes compute. Typical cadence: `update_step=50` to `200`.
- **Cache decisions.** Reuse the last selector output for `k` optimizer steps.
- **Use proxy signals where possible.** Per-sample training loss is already computed — free signal for loss-based methods.
- **Parallelize without central coordination.** Each worker computes local signals; gather only when the global decision is formed.

---

## Engineering-comparison table

From the [DataFlex paper](https://arxiv.org/abs/2603.14712):

| Dimension                    | LESS (orig.) | DoReMi (orig.) | DataFlex |
|------------------------------|:-:|:-:|:-:|
| Multi-GPU / multi-node       | ❌ | ❌ | ✅ |
| ZeRO-3 / FSDP support        | ❌ | ❌ | ✅ |
| Standard model interface     | ❌ | ❌ | ✅ |
| Up-to-date dependencies      | ❌ | — | ✅ |
| Unified config entry point   | ❌ | ❌ | ✅ |
| Config-based domain addition | —  | ❌ | ✅ |

And the headline system-efficiency numbers:

| Benchmark                         | Original     | DataFlex      | Change    |
|-----------------------------------|--------------|---------------|-----------|
| LESS, ratio 0.05, 1×H20           | 1,640 s      | 1,579 s       | −3.7%     |
| LESS, ratio 0.5, 1×H20            | (reference)  | (reference)   | −7.1%     |
| LESS, ratio 1.0, **8×H20 ZeRO-3** | 30,239 s (1×GPU only) | **12,965 s** | **−57.1%** |
| TSDS, 100k train / 1k valid       | 69.91 s      | 69.03 s       | −1.3%     |
| MoE-SFT online mixer (2,000 steps)| 18,919 s     | **18,062 s**  | −4.5%     |

**The punchline.** The biggest wins are not from "a smarter algorithm" but from a properly engineered training infrastructure — especially ZeRO-3-aware gradient access.

---

## What we would like to see next

Open problems for systems work in this area:

1. **FSDP2 support** for full-rank gradient acquisition with better memory locality.
2. **Joint multi-paradigm optimization** — a single trainer that simultaneously does selection + mixture + reweighting with a unified policy.
3. **Cross-run caching** of selector decisions (many hyperparameter sweeps only differ in lr / warmup).
4. **Standardized evaluation harness** for data-centric methods — like `lm-evaluation-harness` but for apples-to-apples data-policy comparison.
5. **Production-grade observability** — per-domain / per-sample dashboards, weight distributions, selector stability.

Pointers to work in any of these directions are very welcome; please open a PR.

---

## Contributing

New system, tool, or engineering write-up? See [`CONTRIBUTING.md`](../CONTRIBUTING.md). We especially want **benchmark numbers** and **scalability claims** backed by runnable code.
