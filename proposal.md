# Project Proposal — Reinforcement Learning for Personalized Multi-Source Query Generation in Content Discovery

> Internal discussion draft. Builds on the original intern proposal (`original_doc.md`); adds the
> concrete pipeline, the Week 1-2 data results that de-risk it, and the evaluation plan.

---

## Problem

Modern content-discovery surfaces show users tappable natural-language prompts — *"Gripping mystery
shows to binge"*, *"Breaking stories everyone's watching"*. Behind each prompt sits a retrieval call,
and the prompts come from **four distinct intent sources**:

- **Trending** — what the crowd is engaging with right now
- **Personalized** — the user's established tastes
- **Exploratory** — unfamiliar territory the user hasn't engaged with
- **Zeitgeist** — current real-world events and cultural moments

Today the retrieval stage issues **one dense query built from a single flat encoding of the user
profile** (summarized offline from behavioral history — lossy, possibly stale, partially missing for
sparse users). This causes three failures:

1. **Source identity collapses.** Every source pulls from the same flat profile, so the *exploratory*
   source ends up retrieving near-neighbors of established tastes — it can't actually explore.
2. **Profile–context mismatch is invisible.** When the current session contradicts the long-term
   profile (genre shift, lapsed-returning user, adult watching kids' content), retrieval can't detect
   or adjust.
3. **Sparse-profile users degrade uniformly** instead of gracefully routing around missing signal.

**The core issue: one flat query cannot serve four different intents.**

---

## Hypotheses

- **H1 (main).** A small generative model that emits **one retrieval sub-query per source**, trained
  via RL against an **end-to-end retrieval-quality reward**, beats both deterministic template
  stitching and flat-profile retrieval.
- **H2 (most novel).** Conditioning the generator on **short-term session state** lets the policy learn
  *when to down-weight* profile sections inconsistent with the current session — one unified mechanism
  for staleness, cold-start, and intent-shift.
- **H3.** A **diversity-control token** at generation time lets a single policy sweep the full
  relevance↔diversity Pareto frontier **without retraining**.

---

## Why Publishable (Novelty)

- **No existing work combines all three lines.** Query generation for personalized retrieval is
  supervised/zero-shot (PBR, DMQR); RL-for-retrieval generates a *single* query (LeReT); multi-query
  methods are prompt-engineered, not RL-trained per source. We sit at the **empty intersection** of
  multi-source query generation × behavioral-reward RL × controllable retrieval.
- **H2 is genuinely under-explored.** Almost no public work treats the LLM-summarized profile as an
  **uncertain input the retriever must reason over**, dynamically down-weighting it when the session
  disagrees. This is our sharpest differentiator.
- **Deployable framing.** ≤1B policy + frozen retriever; reward is offline retrieval recall — no human
  labels, no online experiment needed to train.

> Three contributions, not more. Everything else (data balance, pseudo-label QC, debiasing) is
> *engineering that makes the experiments honest* — it goes in Implementation/Appendix, never the
> contribution list.

---

## Method / Pipeline

```
                          ┌─────────────────── per-USER inputs ──────────────────┐
  Long-term profile  ─────┤  profile summary (from history)                       │
  Session state      ─────┤  recent clicks in current session                     │
                          └───────────────────────────────────────────────────────┘
                          ┌─────────────────── per-TIME inputs (shared) ─────────┐
  Trending context   ─────┤  global top-trending categories/titles (hourly)       │
  Zeitgeist context  ─────┤  burst entities / events of the day (daily)           │
                          └───────────────────────────────────────────────────────┘
  Diversity token    ─────  <div:0.1 … 0.9>

        ▼                          ▼                         ▼
   ┌────────────────────────────────────────────────────────────────┐
   │   Policy (≤1B LLM)  →  4 sub-queries, one per source            │
   └────────────────────────────────────────────────────────────────┘
        ▼ Trending q     ▼ Personalized q   ▼ Exploratory q   ▼ Zeitgeist q
   ┌────────────────────────────────────────────────────────────────┐
   │   Frozen retriever (BGE) → top-K news per sub-query             │
   └────────────────────────────────────────────────────────────────┘
        ▼
   Reward = retrieval recall vs per-source ground-truth targets
            (+ aux: cross-source diversity, novelty, format, diversity-following)
        ▼
   Training: SFT warm-start (pseudo-labels filtered by recall) → GRPO
```

**Key design choices:**

- **Per-source ground-truth targets** are mined from real click logs (see Results) — this is what
  makes the recall reward objective and label-free.
- **Per-time context is injected separately from per-user profile.** Trending/Zeitgeist are external,
  time-varying facts that cannot be inferred from a profile; without them the model would hallucinate
  stale "trending" content. Computed once per hour/day, shared across all users (cheap).
- **Two-stage training:** SFT gives a non-zero starting point (pseudo-queries reverse-constructed from
  targets, then *filtered by retrieval recall* — quality is enforced by an objective judge, not by GPT);
  GRPO then optimizes the real reward (4 sub-queries = a natural rollout group, no critic needed).

---

## Datasets

- **MIND (Microsoft News)** — primary. Has impression sessions, second-level timestamps, Wikipedia
  entities (for Zeitgeist), and natural cold-start news. We validate H1/H2/H3 here.
- **KuaiRand (random-exposure subset)** — later. Its randomly-exposed clicks are **unbiased
  exploration ground truth**, used to validate the Exploratory source free of exposure bias.

---

## What's Already Done — Week 1-2 Results (de-risks the whole project)

We built and validated the full data pipeline on MIND-small (50K users, 157K impressions, 6 days).
**No model trained yet** — this stage proves the supervision signal exists.

**1. The four sources are real and minable from logs.** Per-source ground-truth targets, mined under
strict no-future-leakage rules:

| Source | Mined target instances | Impressions with signal | Coverage |
|---|---|---|---|
| Personalized | 130,962 | 97,053 | 63% |
| Trending | 118,903 | 99,245 | 63% |
| Exploratory | 73,734 | 62,248 | 40% |
| Zeitgeist | 42,415 | 38,975 | 27% |

→ Every source clears the SFT/RL data requirement (~5-10K) by **4-26×**. Exploratory/Zeitgeist are
sparser (expected), but absolute volume is ample. **GO.**

**2. The Zeitgeist signal is meaningful, not noise.** Burst-entity detection recovered the real news
of that week with no supervision: *Santa Clarita / Saugus High School* (the Nov-14 shooting),
*Ukraine / Adam Schiff / Erdoğan* (impeachment hearings + state visit), NFL teams on game-day,
Veterans Day. This is strong face-validity that the source definitions capture genuine intent.

**3. Baselines confirm the problem is real (the H1 motivation).** Flat-profile retrieval over the full
corpus — exactly what production does today — achieves **Recall@20 ≈ 0.02**. A flat query simply
cannot find the right content in an open-corpus discovery setting. This is the gap our method targets.
*(A sanity-check rerank mode confirms the retriever and targets are wired correctly: dense > BM25,
Personalized > Exploratory, as expected.)*

**Bottom line: the data supports training. The signal is there, it's clean, and the flat baseline is
demonstrably weak — exactly the setup H1 needs.**

---

## Evaluation

**H1 — does multi-source RL beat flat / templates?**
Compare *Ours (SFT+GRPO)* against: flat+BM25, flat+BGE, DMQR fixed templates, multi-vector, SFT-only.
Report Recall@K / NDCG@K, aggregated **and per source**. Success = beats templates and flat,
especially on Exploratory/Zeitgeist where flat collapses.

**H2 — does session conditioning handle mismatch?**  *(the key evidence)*
**Bucketed evaluation** — aggregate metrics hide H2 (≈80% of sessions are continuation-type and
dominate the average). Report separately on:

| Bucket | Expectation |
|---|---|
| Continuation sessions (~80%) | roughly flat |
| Session-shift (history ≠ session category) | **H2 lifts here** |
| Cold-start (truncated history) | **H2 lifts here** |

Success = the *-session* ablation drops most on the shift/cold-start buckets. Cold-start subsets are
synthesized by truncating history of normal users (controlled, unlimited supply).

**H3 — diversity control.**
Sweep the diversity token; plot the (Recall, intra-list-diversity) Pareto frontier; compare against
retraining a fixed-diversity model per point.

**Honest success criteria.** Exploratory/Zeitgeist signal is inherently weaker and noisier (exposure
bias: logged data rarely shows users exploratory content). We do **not** expect their absolute numbers
to match Personalized. Success is measured as **improvement relative to each source's own baseline**
and **higher retrieval novelty**, not absolute parity. Unbiased Exploratory validation uses KuaiRand
random exposure.

---

## Risks & Mitigations (brief)

| Risk | Mitigation |
|---|---|
| Reward hacking (query embeds target title) | mask target-title substrings; cross-source penalty |
| Mode collapse to one source | per-source reward + cross-source diversity term |
| Source/scenario imbalance | per-source reward normalization; oversample sparse sources/buckets |
| Sparse exploratory signal (exposure bias) | KuaiRand random-exposure; continuous-novelty targets; aux reward |
| GRPO instability at 1B | KL-to-SFT anchor; fall back to PPO+reward-model or REINFORCE demo |

---

## Timeline

- **Wk 1-2 ✅ Done** — data pipeline, 4-source targets, contexts, baselines. *Signal validated, GO.*
- **Wk 3** — GPT-4o SFT pseudo-labels (recall-filtered) → SFT Qwen2.5-1.5B. Gate: val recall ≥ template baseline.
- **Wk 4-6** — GRPO RL. Gate: aggregate recall +5% = success, +10% = paper-grade.
- **Wk 7-8** — H2/H3 ablations; KuaiRand exploratory validation; write-up.
