# Reinforcement Learning for Multi-Intent Parallel Query Generation

> Internal discussion draft. Status: ✅ validated · 🔶 designed, not yet built.
> This version repositions the work: research question deepened from "single flat representation serving multiple intents" to "single-objective next-item → multi-intent parallel"; positioned within the GPT4Rec→Rec-R1 lineage; solution details moved to internal report (v5).

---

## Introduction

Modern personalized systems frame recommendation as **one single objective**: predict the user's next interaction. One offline-computed profile, optimized toward one target, serves the user's entire demand.

But the user's demand is not single. **One person, on a single evening, may want several different things**: revisit a familiar genre, discover something new, follow a news story, see what everyone is watching. These intents **coexist and pull against each other.** Compress them into one objective, and the system learns only the dominant one (almost always continuing established preference); the rest are structurally ignored.

This is not specific to one product or domain. **The same tension appears everywhere**: in news it is timely/trending vs. established taste; in e-commerce, repeat-purchase vs. cross-category discovery; in music, familiar styles vs. finding new artists. The *kinds* of intent vary by domain, but "a single objective cannot serve coexisting intents" is a structural limitation of any personalized retrieval.

> **Research question: can we extend personalized retrieval from a single objective (predicting the next interaction) to "multi-intent parallel generation," serving each coexisting intent independently rather than collapsing them into one objective?**

---

## Related Work

The closest existing line, **generating retrieval queries from user history**, has matured rapidly, but remains locked to a single objective. "Generating queries/profiles with an LLM for recommendation" splits by training method into three lines:

- **Line 1, Prompting (no training):** prompt an LLM to generate a profile/query, e.g. **LLM-REC** (expand item descriptions), **ONCE** (summarize history into a profile).
  - *Gap*: the model itself never learns; it just follows a prompt, so quality is hit-or-miss and is never tuned toward "does this actually recommend well."
- **Line 2, SFT (supervised fine-tuning):** e.g. **GenUP** (generate an NL profile, then fine-tune for POI recommendation).
  - *Gap*: it teaches the model from "correct answers," but there is no correct answer for "what a good user profile looks like," so the model just copies the fixed style of its training examples and cannot learn anything better.
- **Line 3, RL / preference alignment (train using "did it recommend well" as feedback), where we sit:** let the model improve itself from recommendation quality, exceeding the SFT ceiling.
  - **GPT4Rec (2023)** founded "generate query then retrieve"; **GLoSS (2025)** upgrades the retriever to dense semantic retrieval.
  - **Rec-R1 (2025, primary baseline):** trained with retrieval hit-rate as the reward, in a reinforcement-learning loop. **"Using RL to generate queries for recommendation" is mature here, hence not our selling point.**
  - **LangPTune / LettinGo (2025):** also trained with RL/DPO, but they generate a user **profile** (not a query), scored by recommendation quality.
  - *Gap*: whether it outputs a query or a profile, it produces just **one**, aimed at just **one** target: guessing the single item the user will click/buy next.

A separate idea, **multi-interest** (kNN-Embed, etc.), does give one user several vectors for several interests, but those vectors are **clustered from past behavior, so they are not human-readable (just numbers, not text), and they can only capture tastes the user has already shown, never an unfamiliar new area or something happening right now.**

**Shared blind spot:** across all three lines, every work produces a single query/profile serving a single target. Even those that produce several, or chase "diversity," only describe that same single target more fully; **none serves the different intents a user holds at the same time.** **None treats recommendation as "multi-intent parallel generation": a genuine gap in an already well-studied area.**

---

## Problem Statement

**Multiple intents genuinely coexist in real data; this is not a hypothetical problem.** Mining real user clicks on MIND (news), all four intents are abundantly present (under strict no-future-leakage):

| Intent | Personalized | Trending | Exploratory | Zeitgeist |
|---|---|---|---|---|
| Real target instances | 130,962 | 118,903 | 73,734 | 42,415 |

Even the sparsest, Zeitgeist, has 40K+. Users *do* express multiple intents in parallel; collapsing them into one objective discards real demand.

**The same holds across domains.** On Amazon Beauty (e-commerce) we likewise mine three clean sources (Personalized 117K / Exploratory 583K / Trending 112K), and **Trending overlaps Personalized by only 13%**: about 87% of trending purchases fall outside the user's historical categories, showing that "what's hot now" is a real intent independent of established taste, not a degenerate copy of popularity. The kinds of intent vary by domain (e-commerce has no Zeitgeist), but coexisting multi-intent is the constant.

**Compressing multiple intents into one objective produces two failures (mapping exactly to H1, H2):**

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
| Trending | global hot ✅ strong | 7-day best-sellers ✅ usable (13% overlap with P) |
| Zeitgeist | entity burst (events) ✅ | ❌ no counterpart |

> Concrete rules, continuous novelty, sampling strategy: in report. Honest note: e-commerce yields three clean sources (P/E/T; measured Trending overlaps P by only 13%; no Zeitgeist); the core claim still sits on MIND, which has all four sources and higher distinctiveness.

---

## Done: Data Validation ✅ (De-risking)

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

**4. Validated across domains (Amazon Beauty).** The same source construction runs on e-commerce, cleanly yielding three sources (Personalized 117K / Exploratory 583K / Trending 112K), all far above the training need. Key check: **Trending overlaps Personalized by only 13%**, showing "what's hot now" is a real signal independent of established taste, not a degenerate copy of popularity. Produces a train-ready table (729K samples, with profile/session/three-source labels). *(H2's main evidence still lives on MIND: Amazon is review data and lacks real browsing sessions.)*

**Bottom line: signal is present and clean (validated on two domains), the status quo is clearly weak. GO.**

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
