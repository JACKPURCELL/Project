# Reinforcement Learning for Multi-Intent Parallel Query Generation

> Internal discussion draft. Status: ✅ validated · 🔶 designed, not yet built.
> This version repositions the work: research question deepened from "single flat representation serving multiple intents" to "single-objective next-item → multi-intent parallel"; positioned within the GPT4Rec→Rec-R1 lineage; solution details moved to internal report (v5).

---

## Introduction / Motivation

One person, on a single evening, may want several different things: revisit a familiar genre, discover something new, follow a news story, see what everyone is watching. **These intents coexist and pull against each other.** Yet most personalized systems use one offline-computed profile to serve all of them; even systems with multi-interest representations or real-time signals still frame recommendation as a **single objective** (predicting the next interaction), without serving coexisting intents separately.

> **Research question: can we extend personalized retrieval from a single objective (predicting the next interaction) to "multi-intent parallel generation," serving each coexisting intent independently rather than collapsing them into one objective?**

**Why this matters beyond one product.** The same tension recurs across domains: in news it is timely/trending vs. established taste; in e-commerce, repeat-purchase vs. cross-category discovery; in music, familiar styles vs. finding new artists. The *kinds* of intent vary by domain, but "a single objective cannot serve coexisting intents" is a problem common to any personalized-retrieval setting.

**What this lineage does (generate a query from user history, then retrieve items; refined step by step):**

- **GPT4Rec (Amazon, 2023):** founded the "generate query then retrieve" paradigm. Feeds the user's history item titles to GPT-2, beam-searches several "hypothetical search queries," then retrieves items.
  - Limit: the multiple queries come from beam search, with no clear semantics and prone to redundancy; and it still serves the single objective of "predict the next real item."
- **GLoSS (2025):** keeps "generate query then retrieve," upgrading the retriever to **dense semantic retrieval** (retrieve by semantic similarity, no lexical overlap required). Generator is a LoRA-tuned LLaMA-3.
  - Limit: stronger retrieval, but the task is still single-objective, the target is always "the user's real next item."
- **Rec-R1 (2025, primary baseline):** adds an **RL loop**, using a retrieval metric (NDCG/Recall) as reward and GRPO to optimize the generator. Shows RL can surpass GPT-4o's zero-shot generation without harming general capability. **"Using RL to generate queries for recommendation" is mature here, hence not our selling point.**
  - Limits: single query / single intent; no handling of conflict between long-term preference and current context; no controllable diversity; the target is still "the next real item," so it cannot produce intents beyond history.

**A separate line, multi-interest (kNN-Embed, etc.):** represents one user with multiple vectors. But these are clustered sub-tastes of the *known* history, **latent and uninterpretable**, and **cannot produce intents beyond known preference.**

### The Real Gap

The entire generative-retrieval line (GPT4Rec/GLoSS/Rec-R1) is **all "predict the next real interaction," a single objective**, with no notion of multiple intents. Compress a user's coexisting intents into one objective, and the system learns only the dominant one (almost always continuing established preference); the rest are **structurally erased**: the surface meant to surface new content only returns near-neighbors of known preference. Multi-interest uses multiple vectors but stays **uninterpretable and trapped within known preference.** **We are the first to model personalized retrieval as multi-intent parallel, interpretable NL query generation.**

**Evidence: multiple intents genuinely coexist in real data, this is not a hypothetical problem.** Mining real user clicks on MIND (news), all four intents are abundantly present (under strict no-future-leakage):

| Intent | Personalized | Trending | Exploratory | Zeitgeist |
|---|---|---|---|---|
| Real target instances | 130,962 | 118,903 | 73,734 | 42,415 |

Even the sparsest, Zeitgeist, has 40K+. Users *do* express multiple intents in parallel; collapsing them into one objective discards real demand, not an imagined one.


### Two Failures (mapping exactly to H1, H2)

Compress multiple intents into one objective (a single flat query, or directly predicting the next interaction), and:

1. **Source identity collapses** (→ H1): sharing one objective, the intent meant to explore can only retrieve near-neighbors of known preference.
2. **No recourse when the profile is unreliable** (→ H2): the long-term profile and the current context may conflict, or the profile itself may be sparse or missing (cold start); personalized systems today **trust the profile unconditionally**, so they can neither judge whether long-term preference or current context is more reliable, nor reallocate retrieval effort across intents accordingly. The decision "should the system trust what it already believes about the user" simply cannot be expressed today.

**Core tension: a single objective cannot serve coexisting multiple intents. This is what the three hypotheses below address.**

---

## Hypotheses

> Using RL to generate queries for recommendation is a mature paradigm (Rec-R1); **not the contribution**. The contribution is the task definition plus the two new problems multi-intent creates.

- **H1 (main, task redefinition):** extend personalized retrieval from a single objective (predicting the next interaction) to **generating retrieval queries in parallel for multiple coexisting intents.** Hypothesis: making the intents explicit serves the non-dominant intents that a single objective erases. Key evidence: **intent distinctiveness** (queries correspond to genuinely different intents, not collapsed). Expected to beat single-objective generation, templates, and flat retrieval.
- **H2 (most novel, intent conflict):** when long-term preference and current context conflict, or long-term preference is missing/stale, the model should learn to **judge their reliability and dynamically reallocate retrieval effort across intents accordingly.** This is the "trust the prior or trust the present" problem facing any personalized retrieval, covering staleness / cold-start / preference shift in one mechanism.
- **H3 (controllable):** a single policy, via one control signal, sweeps the relevance-diversity trade-off at inference time, with no retraining per preference.

**Three differentiating contributions:**

| | Layer | Differentiator |
|---|---|---|
| **H1** | Task | single objective → multi-intent parallel (no one in the line does this) |
| **H2** | Mechanism (sharpest) | treats the profile as an *uncertain input*, uses behavioral reward to down-weight it on conflict and reallocate effort. Rec-R1 itself admits "predicting the next item from history alone is hard"; H2 answers this directly |
| **H3** | Control | one policy sweeps the relevance-diversity Pareto (no one does controllable diversity) |

**Deployable:** ≤2B policy + frozen retriever; reward is offline recall, requiring no human labels and no online experiment.

---

## Method (Overview; mechanism details in report)

One prompt interface, one ≤2B model, one query per intent at a time. H1/H2/H3 are three fields of the same interface.

```
[PROFILE]            long-term profile               ← per user
[SESSION]            recent clicks this session      ← per user (H2 uses this)
[DIVERSITY]          diversity level <div:0.3>       ← caller-specified (H3 uses this)
[TRENDING/ZEITGEIST] global trending/events (precomputed)  ← per time
[SOURCE]             the intent to serve now         ← decides which query to generate
   ↓  generate one natural-language retrieval query
```

- **H1 multi-intent:** one query per intent, each retrieves separately, reward = that source's recall. In content discovery, the intent sources instantiate as **Personalized** (established taste), **Exploratory** (unfamiliar territory), **Trending** (what the crowd is watching), and **Zeitgeist** (real-world events, specific to news-like settings). Different intents read different fields: personalized/exploratory lean on PROFILE+SESSION; trending/zeitgeist must use the external CONTEXT (time-varying facts that cannot be inferred from the profile).
- **H2 trust which:** PROFILE and SESSION are both in the input; the model weighs them via attention, with **no extra token and no "which to trust" labels**. On conflict, leaning on SESSION retrieves better, so RL rewards it, and the model learns "conflict → trust the present, agreement → rely on history." *Falsifiable prediction:* the effect concentrates on personalized/exploratory; trending/zeitgeist barely change.
- **H3 controllable diversity:** `<div>` is an input; during training we sweep different levels and reward "retrieval diversity matching the requested level." One model covers the whole curve.
- Why H2 needs no token but H3 does: "trust profile or session" can be inferred from existing fields; "how diverse" cannot, so it must be given explicitly.

---

## Worked Example: Ours vs Rec-R1 (real data, generations illustrative)

> Data follows the real structure of MIND-small / Amazon Beauty (category taxonomy, real events, real product types). **The generated queries are illustrative (model not trained), shown to convey the paradigm difference, not measured outputs.**

### Example 1: MIND (highlights H2, whom to trust on conflict)

A long-time sports user who, **that week** (Nov 2019, a real event window), clicked on shooting coverage and impeachment hearings.

```
[PROFILE]  long-term: NFL, NBA, soccer (sports fan)
[SESSION]  this week: Santa Clarita high-school shooting · impeachment hearing live · Veterans Day
[real target click] a follow-up on the shooting (category: news, absent from history)
```

| | Generated query (illustrative) | Problem / Effect |
|---|---|---|
| **Rec-R1** (single-objective) | `"NFL highlights and NBA trade rumors"` | Locked to historical taste. The user is actually following breaking news this week, but a single objective only continues sports, so it **misses the real target**. |
| **Ours** (multi-intent + H2) | Personalized: `"NFL week 10 recap"`<br>Exploratory: `"in-depth political investigations"`<br>Trending: `"most-read stories today"`<br>**Zeitgeist: `"Santa Clarita school shooting updates"`** | The Zeitgeist source catches the week's event; **H2 detects the conflict between session (breaking news) and profile (sports), down-weights sports for that intent and trusts the present**, hitting the target. |

**In one line:** a single objective pins the user to the historical profile; our Zeitgeist source plus H2 lets "what they are following this week" override "what they usually like."

### Example 2: Amazon Beauty (highlights H1, multi-intent vs single-intent)

A user who regularly buys lipstick and foundation.

```
[PROFILE]  purchase history: matte lipstick, liquid foundation, concealer (face makeup)
[real target] next purchase: an eyeshadow palette (category: eyeshadow, never bought before, exploratory)
```

| | Generated query (illustrative) | Problem / Effect |
|---|---|---|
| **Rec-R1** (single-objective) | `"matte lipstick and liquid foundation"` | Continues bought categories. Eyeshadow is a category the user never touched, so a single objective **cannot retrieve it** (it only recommends more lipstick/foundation). |
| **Ours** (multi-intent) | Personalized: `"long-wear matte lipstick"`<br>**Exploratory: `"eyeshadow palettes for beginners"`**<br>Trending: `"best-selling beauty this month"` | The Exploratory source deliberately steps outside face makeup and hits the eyeshadow target, while still keeping personalization. |

**In one line:** a single objective only offers "more of the same"; multi-intent has one query dedicated to "stepping outside the comfort zone," which catches the exploratory purchase.

> Both examples share one point: **single-objective = neighbors of history; multi-intent = an explicit slot for exploration / zeitgeist.** This is exactly what H1 (split the intents) and H2 (trust the present on conflict) set out to prove.

---

## Training Plan (Overview)


- **Model:** Generator: Qwen3.5-2B; Retriever: BGE-base-en-v1.5, frozen.
- **Training:** GRPO directly optimizing retrieval recall (following Rec-R1). No reward model, no human labels.
  - *Why RL*: supervision is indirect. What we want to optimize is the generated query, but the only observable signal is the user's behavior on items, with a retriever in between, so there is no way to supervise the query directly. RL uses the retrieval result as reward, doing exactly this credit assignment across the retriever.
- **SFT warm start:** before RL, warm-start with SFT on pseudo-labels (reverse-construct a query from each source's targets: extract category-level commonality, filter by recall to ensure quality), giving RL a non-zero start.
- Hyperparameters / compute / stability details: in report.

---

## Datasets

- **MIND (news): primary.** The only dataset that fully instantiates all 4 sources, with high source distinctiveness (Week 1-2 verified Zeitgeist recovers real events). Core claim + H2 + H3 validated here.
- **Amazon (Beauty/Toys/Sports): secondary.** The standard dataset for this line (GPT4Rec/GLoSS/Rec-R1), for direct comparison and ready baselines, and to show "swap domain and source set, the method still holds."
- **KuaiRand: optional.** Random-exposure subset for unbiased validation of the exploratory intent.

> MIND proves "new"; Amazon proves "robust + general."

---

## Data Processing and Source Construction (Overview)

**Key point: a source is not a label the dataset ships with; it is constructed from behavioral logs by rule.** Same method, different domains, different sources. This is how "a source is an instantiation, not a fixed assumption" lands.

| Source | MIND (news, primary) | Amazon (e-commerce, secondary) |
|---|---|---|
| Personalized | matches history preference ✅ | matches history preference ✅ |
| Exploratory | new category beyond history ✅ | new category beyond history ✅ |
| Trending | global hot ✅ strong | time-window best-sellers ⚠️ weak |
| Zeitgeist | entity burst (events) ✅ | ❌ no counterpart |

> Concrete rules, continuous novelty, sampling strategy: in report. Honest note: e-commerce yields only ~2.5 distinguishable sources (no Zeitgeist, weak Trending), which is why the core claim sits on MIND, where source distinctiveness is high.

---

## Done: Week 1-2 ✅ (De-risking)

Built and validated the full data pipeline on MIND-small (50K users, 157K impressions, 6 days). **No model trained yet**; this stage only proves the supervision signal exists.

**1. The four sources are real and minable.** Under strict no-future-leakage, each source yields ground-truth far exceeding the training need (~5-10K), by **4 to 26x**:

| Source | Target instances | Impressions with signal | Coverage |
|---|---|---|---|
| Personalized | 130,962 | 97,053 | 63% |
| Trending | 118,903 | 99,245 | 63% |
| Exploratory | 73,734 | 62,248 | 40% |
| Zeitgeist | 42,415 | 38,975 | 27% |

**2. Zeitgeist is real signal, not noise.** Unsupervised burst detection recovered that week's real news: the Santa Clarita shooting, impeachment hearings, Veterans Day; the source definition captures genuine intent.

**3. The problem is real (H1 motivation).** Flat-profile full-corpus retrieval (today's production approach) reaches only **Recall@20 ≈ 0.02**. This is the gap we target. *(An in-candidate rerank sanity check confirms correct wiring: dense > BM25, Personalized > Exploratory.)*

**Bottom line: signal is present and clean, the status quo is clearly weak. GO.**

---

## Evaluation

- **Metrics:** Recall@K / NDCG@K (K=5,10), per-source and aggregate. Aligned with the RecSys generative-retrieval line (GPT4Rec/GLoSS/Rec-R1); familiar to reviewers, with ready baselines.
- **Baselines** (details in report):
  - **B1 single-representation retrieval:** encode the profile into one vector and retrieve directly (contrast: multi-intent vs. single flat representation).
  - **B2 Rec-R1 (single-objective):** its most natural form, generating one information-rich query. **Fairness control:** all methods return the same final top-K, comparing recall under one result budget (closing the "you win because you retrieve more" objection). Per-source comparison directly exposes where the single objective misses the exploratory / zeitgeist intents.
- **Auxiliary metric, LLM judge (secondary, does not replace recall):** recall cannot measure "whether the intents are genuinely distinct," so an LLM judge corroborates three things: **intent distinctiveness** across the queries, **readability**, and whether the exploratory query is **genuinely exploratory** (not personalization in disguise). Strictly auxiliary: a judge cannot measure retrieval hits, and it must never share the judge used for reward (avoiding circular evaluation).
- **Retrieval scope (important):** no full-corpus retrieval (exposure bias crushes absolute recall to 0.02). Use in-candidate rerank / a controlled candidate pool (real candidates + sampled negatives). The exploratory intent is additionally validated on KuaiRand random exposure (unbiased).
- **H1:** Ours vs. B1 / B2. Success = better overall + the exploratory intent not erased + clear source distinctiveness.
- **H2:** report by bucket (aggregate hides H2, since ~80% are continuation-type):

| Bucket | Expectation |
|---|---|
| Continuation (~80%) | roughly flat |
| Session shift | **H2 lifts here** |
| Cold-start (truncated history) | **H2 lifts here** |

  Key evidence = **−session ablation**: removing the session field drops most on the shift / cold-start buckets, pinpointing the causal contribution.
- **H3:** sweep the level, plot the (Recall, diversity) Pareto, check follow-error shrinks with training.
- **Honest success criteria:** do not require exploratory/zeitgeist to match personalized in absolute terms; success = improvement relative to each source's own baseline + higher novelty.

---

## TODO

- **Cold-start / session-shift subset construction (serves H2):** natural cold-start is only ~2% of users, so synthesize it (truncate history to the first 1-3 clicks, use later clicks as targets; filter shift cases where history category ≠ session category). Depends on the still-open H2 session-data decision; build once settled.
