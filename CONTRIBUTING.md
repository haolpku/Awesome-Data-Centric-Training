# Contributing

Thanks for helping improve **Awesome Data-Centric Training**! This list gets better every time a community member sends a pointer, fixes a broken link, or reorganizes an entry.

## TL;DR

- **Just have a paper to add?** Open an [issue with the *Add a paper* template](./.github/ISSUE_TEMPLATE/add-paper.yml) — takes 60 seconds. We will take it from there.
- **Want to edit the list directly?** Open a PR. Follow the format below.

---

## What belongs here

This repository is scoped to **data-centric *training*** for Large Language Models — i.e., methods that treat data as an active optimization variable *during* training. Concretely:

- **Data selection** — choosing subsets $\mathcal{S}\subseteq \mathcal{D}$ before / during training (online or offline).
- **Data mixture** — optimizing the sampling distribution $\mathbf{w}\in \Delta^{K-1}$ over domains.
- **Data reweighting** — per-sample weights $\lambda_i$ applied at backpropagation time.
- **Systems & frameworks** that host the above (DataFlex, Mixtera, LLaMA-Factory extensions, …).
- **Empirical benchmarks** comparing data-centric methods apples-to-apples.

### What does **not** belong here

- Papers about *data preparation* (crawling, cleaning, dedup, PII removal, synthesis) — those live in the sister list [Awesome LLM Data Preparation](https://github.com/haolpku/Awesome-LLM-Data-Preparation).
- Generic LLM / training / scaling-law papers without a data-centric mechanism.
- Promotional posts without a verifiable venue / arXiv / code link.

---

## Format for new entries

Each paper should be a single Markdown list item in the appropriate file under [`papers/`](./papers):

```md
- **Short name** — Author et al., Venue Year. One-line description of the data-centric contribution. [[arXiv]](https://arxiv.org/abs/XXXX.YYYYY) [[code]](https://github.com/...) [[HF]](https://huggingface.co/...)
```

**Rules of thumb.**

- Use the short recognizable name first (LESS, DoReMi, ODM, NICE, TSDS) — not the full paper title.
- Include author family name(s), venue, and year — these help readers triage.
- The one-line description should describe **what the paper does as a data-centric method**, not what the paper is about generically. Good: *"LESS picks per-example subsets by projecting and cosine-aligning gradients with a validation set."* Bad: *"A new instruction-tuning method."*
- Prefer `arXiv` + `code` links. Drop fields that don't exist.
- Put new entries in **chronological order** within their sub-section (oldest first).
- **Tag the paradigm**: Selection / Mixture / Reweighting / Systems.
- **Tag the timing**: Online / Offline. This is what makes this list more useful than a generic LLM list.

---

## Which file to edit?

| Paper topic | File |
|---|---|
| Data selection (offline or online) | [`papers/selection.md`](./papers/selection.md) |
| Data mixture (offline or online) | [`papers/mixture.md`](./papers/mixture.md) |
| Data reweighting | [`papers/reweighting.md`](./papers/reweighting.md) |
| System / framework / benchmark | [`papers/systems.md`](./papers/systems.md) |
| Related survey | [`papers/surveys.md`](./papers/surveys.md) |

If a paper spans paradigms (e.g., ADAPT unifies selection + mixture + reweighting), add it to the primary section and cross-link.

---

## PR process

1. Fork and create a feature branch: `git checkout -b add-mypaper`.
2. Edit the right file(s). Keep changes minimal; one PR ≈ one topic.
3. Double-check that all links render and point to the canonical source (arXiv abs page, official GitHub, HuggingFace).
4. If you update the main README, please keep the paradigm taxonomy consistent with the paper subpages.
5. Open a PR. Describe *why* the paper fits and in which sub-section you placed it.
6. A maintainer will review within ~7 days.

**Please do not** submit papers that are your own work without at least one citation trail (venue / arXiv) — we are building a survey-quality list, not a promotional channel.

---

## Benchmark / reproducibility contributions

We especially welcome PRs that add **head-to-head benchmark numbers** under a shared framework (e.g., [DataFlex](https://github.com/haolpku/DataFlex)). If you have run LESS vs. TSDS vs. Reweight on the same backbone, please share the config and the numbers — even a single-table PR moves this list forward.

---

## Code of conduct

Be kind, be specific, assume good intent. We reject submissions with promotional framing or without verifiable sources, but we will always explain why.

---

Thanks! ⭐ If you haven't yet, star the repo — it keeps maintainers motivated.
