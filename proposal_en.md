# Reinforcement Learning for Personalized Multi-Intent Query Generation

> A proposal for personalized retrieval that serves a user's multiple coexisting intents with a separate query each, validated on public datasets (MIND, Amazon Reviews, KuaiRand).

---

## Introduction

Modern personalized systems frame recommendation as **one single objective**: predict the user's next interaction. One offline-computed profile, optimized toward one target, serves the user's entire demand.

But the user's demand is not single. **One person, on a single evening, may want several different things**: revisit a familiar genre, discover something new, follow a news story, see what everyone is watching. These intents **coexist and pull against each other.** Compress them into one objective, and the system learns only the dominant one (almost always continuing established preference); the rest are structurally ignored.

This is not specific to one product or domain. **The same tension appears everywhere**: in news it is timely/trending vs. established taste; in e-commerce, repeat-purchase vs. cross-category discovery; in music, familiar styles vs. finding new artists. The *kinds* of intent vary by domain, but "a single objective cannot serve coexisting intents" is a structural limitation of any personalized retrieval.

> **Research question: can personalized retrieval serve multiple coexisting intents independently, rather than collapsing them into one objective?**

---

## Related Work

The closest existing line, **generating retrieval queries from user history**, has matured rapidly, but remains locked to a single objective. Work on serving user interests through generated text (or learned vectors) for recommendation splits into four lines:

- **Line 1, Prompting (no training):** prompt an LLM to generate a profile/query, e.g. [LLM-REC](https://arxiv.org/abs/2307.15780) (2023, expand item descriptions), [ONCE](https://arxiv.org/abs/2305.06566) (2023, summarize history into a profile).
  - *Gap*: the model itself never learns; it just follows a prompt, so quality is hit-or-miss and is never tuned toward "does this actually recommend well."
- **Line 2, SFT (supervised fine-tuning):** e.g. [GenUP](https://arxiv.org/abs/2410.20643) (2024, generate an NL profile, then fine-tune for POI recommendation).
  - *Gap*: SFT does learn, but only by imitating its training labels; it gets no signal on whether the result actually retrieves well, so it cannot improve beyond those labels.
- **Line 3, RL / preference alignment (train using "did it recommend well" as feedback), where we sit:** let the model improve itself from recommendation quality, exceeding the SFT ceiling.
  - [GPT4Rec](https://arxiv.org/abs/2304.03879) (2023) founded "generate query then retrieve"; [GLoSS](https://arxiv.org/abs/2506.01910) (2025) upgrades the retriever to dense semantic retrieval.
  - [Rec-R1](https://arxiv.org/abs/2503.24289) (2025) trains the generator with retrieval hit-rate as the reward, in a reinforcement-learning loop. It generates a single query aimed at predicting the next item.
  - [LangPTune](https://arxiv.org/abs/2410.18870) (2024) / [LettinGo](https://arxiv.org/abs/2506.18309) (2025) also train with RL/DPO, but generate a user **profile** (not a query), scored by recommendation quality.
  - *Gap*: whether it outputs a query or a profile, it produces just **one**, aimed at just **one** target: guessing the single item the user will click/buy next.
- **Line 4, Multi-interest (learned vectors, not generated text):** represent one user with several vectors for several interests, e.g. [kNN-Embed](https://arxiv.org/abs/2205.06205) (2022, a smoothed mixture over clustered item embeddings) or [GPR4DUR](https://arxiv.org/abs/2310.20091) (NeurIPS 2024, a density over the item-embedding space with uncertainty-driven exploration).
  - *Gap*: the representation is latent (an implicit representation in embedding space, lacking interpretability), and it only captures tastes the user has already shown. Even the newer uncertainty-driven "exploration" probes within the user's **known** interests, rather than producing an intent genuinely beyond history (an unfamiliar area, or something happening right now).

**Shared blind spot:** across all four lines, every work produces a single query/profile (or vectors clustered from history) serving a single target. Even those that produce several, or chase "diversity," only describe that same single target more fully; **none serves the different intents a user holds at the same time.**

---

## Problem Statement

**Multiple intents genuinely coexist in real data, and this holds across domains.** Mining real user clicks (under strict no-future-leakage), each intent is abundantly present on both a news dataset (MIND) and an e-commerce one (Amazon Beauty), far above the training need:

| Real target instances | Personalized | Exploratory | Trending | Zeitgeist |
|---|---|---|---|---|
| **MIND** (news) | 130,962 | 73,734 | 118,903 | 42,415 |
| **Amazon Beauty** (e-commerce) | 117,083 | 583,152 | 112,411 | n/a (no counterpart) |

The kinds of intent vary by domain (e-commerce has no Zeitgeist), but coexisting multi-intent is the constant. On Amazon, **Trending overlaps Personalized by only 13%**: about 87% of trending purchases fall outside the user's historical categories, showing that "what's hot now" is a real intent independent of established taste, not a degenerate copy of popularity. Collapsing these intents into one objective discards real demand.

**Compressing multiple intents into one objective produces two failures:**

1. **Source identity collapses.** Sharing one objective, the intent meant to explore can only retrieve near-neighbors of known preference.
2. **No recourse when the profile is unreliable.** The profile can be wrong in two ways, and the system handles neither:
   - *Conflict*: the long-term profile and the current context point to different intents (a taste shift, a returning lapsed user).
   - *Missing*: the profile is sparse or absent (cold start).
   - In both cases, today's systems trust the profile unconditionally. They cannot judge whether long-term preference or current context is more reliable, nor reallocate retrieval effort accordingly. The decision "should the system trust what it already believes about the user" cannot be expressed at all.

**Core tension: a single objective cannot serve coexisting multiple intents. This is what the three hypotheses below address.**

---

## Hypotheses

To address this problem, we hypothesize that generating separate retrieval queries per intent lets the system serve coexisting intents without erasing the non-dominant ones. (Using RL to generate queries for recommendation is itself mature, per Rec-R1; the contribution is this task redefinition plus the new conflict problem multi-intent creates.) Specifically:

- **H1 (multi-intent, separate query per intent):** this holds even for the non-dominant intents a single objective erases (e.g. exploration). Proven by **intent distinctiveness**: the per-intent queries retrieve genuinely different intents rather than collapsing into one.
- **H2 (grounding each query in profile vs. session):** when the long-term profile and the current context point to different intents (or the profile is stale/missing), the model should learn, per intent, **whether to ground its query in the profile or in the current session**. This is the "trust the prior or trust the present" problem facing any personalized retrieval, covering staleness / cold-start / preference shift in one mechanism. Proven by bucketed evaluation and a session ablation (see Evaluation Plan).

**Two differentiating contributions:**

| | Layer | Differentiator |
|---|---|---|
| **H1** | Task | single objective → multi-intent (a separate query per intent; no one in the line does this) |
| **H2** | Mechanism | treats the profile as an *uncertain input* and uses behavioral reward to down-weight it on conflict. Rec-R1 itself admits "predicting the next item from history alone is hard"; H2 answers this directly |

---

## Proposed Approach

One prompt interface, one ≤2B policy, generating separate retrieval queries per intent, so that a single policy produces the queries for all intents. The same interface carries both contributions as input fields:

```
[PROFILE]    long-term profile                 ← per user
[SESSION]    recent activity this session      ← per user (H2 reads this)
[CONTEXT]    external, time-varying signals     ← per time (precomputed, shared)
[INTENT]     the set of intents to serve        ← a separate query per intent
   ↓  one policy → separate natural-language retrieval queries, per intent
```

The set of intents is a parameter of the setup, not of the method. In our content-discovery instantiation it is four (Personalized, Exploratory, Trending, Zeitgeist; see Worked Example), but the architecture is unchanged for any intent set.

- **H1 (multi-intent):** the policy produces a separate query per intent, each retrieved separately and rewarded by its own recall. Intents draw on different fields (e.g. external CONTEXT carries time-varying facts the profile cannot). *Generation can be **per-intent** (one forward pass per intent, clean and independent) or **joint autoregressive** (the queries generated in one pass, each conditioned on the previous, which suppresses redundancy at the root); we treat this as a design choice to ablate.*
- **H2 (trust which):** PROFILE and SESSION both sit in the input; the model weighs them via attention, with **no extra token and no labels**. When they conflict, grounding in SESSION retrieves better, so RL rewards it and the model learns "conflict → trust the present, agreement → rely on history." *Falsifiable prediction:* the effect concentrates on the profile-driven intents, not the context-driven ones.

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

---

## Datasets

We use two domains, each chosen for a specific role; intents are constructed from behavioral logs by rule (not dataset labels), so the same method instantiates a domain-appropriate intent set on each.

- **MIND (news), primary.** A standard news-recommendation benchmark (1M users, click logs with timestamps and entities). Relevant because it is the one setting where all four of our content-discovery intents are naturally constructible, including time- and event-driven ones (Trending, Zeitgeist); we validate the core claim, H1 and H2 here.
- **Amazon Reviews (Beauty/Toys/Sports), secondary.** The standard benchmark for this line (GPT4Rec/GLoSS/Rec-R1), enabling direct comparison and ready baselines. Relevant because it tests generality: a different domain with a different, smaller intent set (Personalized/Exploratory/Trending; no Zeitgeist), where the method should still hold.
- **KuaiRand, for the exploratory intent.** Standard logs suppress exploration (the system rarely surfaces it), so exploratory recall is biased downward everywhere. KuaiRand's random-exposure subset is the one source of *unbiased* exploration ground-truth, used to validate that intent specifically.

**Intent construction (per domain):**

| Intent | MIND (news) | Amazon (e-commerce) |
|---|---|---|
| Personalized | matches history preference | matches history preference |
| Exploratory | new category beyond history | new category beyond history |
| Trending | global hot (strong) | 7-day best-sellers (usable; 13% overlap with Personalized) |
| Zeitgeist | entity burst (events) | no counterpart |

> Amazon yields three clean intents (no Zeitgeist); the core claim sits on MIND, which carries the full set.

---

## Evaluation Plan

**1. Metrics.** Reported per-intent and aggregate; the first two match the RecSys generative-retrieval line (GPT4Rec/GLoSS/Rec-R1), so results are comparable.
- **Recall@K** (K=5,10): does the retrieved set cover the user's actual targets?
- **NDCG@K** (K=5,10): are the hits ranked near the top?
- **LLM-judge** (secondary): covers what recall cannot, namely whether the queries are genuinely distinct intents (not near-duplicates) and whether the exploratory query is truly exploratory rather than personalization in disguise. Auxiliary only, and never the same judge used for any reward, to avoid circular evaluation.

**2. Baselines.**
- **B1, single-representation retrieval:** encode the profile as one vector and retrieve (the single flat representation).
- **B2, single-objective generation (Rec-R1):** its natural form, one information-rich query.
- **B3, prompt-engineered multi-intent:** prompt an off-the-shelf LLM to produce one query per intent, no training. Isolates the value of *training* the multi-intent policy from merely *asking* for multiple queries.
- *Fairness control:* all methods return the same final top-K, so comparison is at equal result budget (not "we retrieve more").

**3. Evaluation setup.** The retrieval protocol follows each dataset's standard, as in Rec-R1's per-task setup:
- **Amazon (e-commerce):** full-catalog retrieval over the item set, leave-one-out, matching the field standard (GPT4Rec/GLoSS/Rec-R1/TIGER) so results are directly comparable.
- **MIND (news):** a controlled candidate pool (real candidates + sampled negatives) rather than full-corpus retrieval. On news logs, full-corpus recall is dominated by exposure bias (items never shown count as misses, collapsing absolute recall), so a candidate pool gives a meaningful signal.
- For the exploratory intent, whose candidates are most suppressed by exposure bias, we additionally evaluate on KuaiRand's unbiased random-exposure subset.

**4. Per-hypothesis tests.**
- **H1:** Ours vs. B1 / B2 / B3, aggregate and per-intent. Success = better overall, the exploratory intent not erased, and clear intent distinctiveness.
- **H2:** bucketed evaluation, since an aggregate hides it (~80% of cases are continuation):

  | Bucket | Expectation |
  |---|---|
  | Continuation (~80%) | roughly flat |
  | Session shift | **H2 lifts here** |
  | Cold-start (truncated history) | **H2 lifts here** |

  Causal evidence comes from a **−session ablation**: removing the session field should drop most on the shift / cold-start buckets.

**Success criteria.** We do not require exploratory/zeitgeist to match personalized in absolute recall (their signal is sparser and exposure-biased); success is improvement over each intent's own baseline, plus higher retrieval novelty.

---

## Preliminary Findings

Built and validated the full data pipeline on MIND-small (50K users, 157K impressions, 6 days). **No model trained yet**; this stage only confirms the supervision signal exists and the pipeline works.

**1. The sources are minable at scale.** Under strict no-future-leakage, each intent yields ground-truth far exceeding the training need (the per-source counts in Problem Statement, 4 to 26x the ~5-10K needed), with per-source impression coverage confirmed.

**2. Zeitgeist is real signal, not noise.** Unsupervised burst detection recovered that week's real news: the Santa Clarita shooting, impeachment hearings, Veterans Day. The source definition captures genuine intent.

**3. The status quo is weak.** The flat-profile full-corpus approach (today's production setup) gives very low recall, confirming the gap we target.

**4. Pipeline runs across domains.** The same construction runs on Amazon Beauty and produces a train-ready table (729K samples, with profile/session/three-source labels), confirming the method is not tied to one domain. *(H2's main evidence still lives on MIND: Amazon is review data and lacks real browsing sessions.)*

**Bottom line: the supervision signal is present and the pipeline is validated on two domains; training can begin.**

---

## TODO

- **Cold-start / session-shift subset construction (serves H2):** natural cold-start is only ~2% of users, so synthesize it (truncate history to the first 1-3 clicks, use later clicks as targets; filter shift cases where history category ≠ session category). Depends on the still-open H2 session-data decision; build once settled.

---

## Timeline (16 weeks, Jun 1 – Sep 20, 2026)

Two hard milestones: midterm (week 9, Jul 27 – Aug 2) and final present + paper (week 16, Sep 14 – 20). Amazon runs in parallel with MIND throughout (shared code), so there is no separate Amazon phase.

**Phase 1 · Weeks 1-4 · Jun 1 – Jun 28 · Build + H1 end-to-end**
- Wk 1-2 (done): data pipeline for MIND and Amazon, sources validated.
- Wk 3: SFT data and training framework ready (covers both datasets); create cold-start / profile-session balance training examples.
- Wk 4: SFT warm-start + SFT full loop on MIND (generate → retrieve → recall).

**Phase 2 · Weeks 5-9 · Jun 29 – Aug 2 · Sharpen H1 + design RL**
- Wk 5: first SFT numbers vs B1/B3.
- Wk 6-7 (OOO for ACL, Jul 6-8): tune SFT warm-up, add B2 baseline, per-intent results; run H1 on Amazon too.
- Wk 8: design the reward + full RL plan (GRPO); lock a clean story and slides.
- **Wk 9 (Jul 27 – Aug 2, midterm): present working H1 (both domains) + the complete RL/reward plan.**

**Phase 3 · Weeks 9-12 · Jul 27 – Aug 23 · RL + H2**
- Wk 9-10: RL training (GRPO) on the SFT model; get it stable, beat SFT-only.
- Wk 10-11: continue evaluation + −session ablation; the core novel result.
- Wk 12: catch up anything that slipped, tidy results.

**Phase 4 · Weeks 12-16 · Aug 17 – Sep 20 · Experiments + paper**
- Wk 12-13: experiments still running while the paper draft begins (parallel).
- Wk 14: last experiments wrap; results go into the paper as they land.
- Wk 15-16 (Sep 14 – 20): polish figures and ablations, internal review; final present + paper complete.

> Note: ACL (out of office Jul 6-8) falls in week 6; H1 and the H2 probe are completed before it, so it lands on the most-buffered part of the schedule. Intro and related work are already written (this proposal), so the paper draft starts ahead.

---

## Extensions (beyond the core hypotheses)

**Controllable diversity.** Once intents are generated separately, a single control signal can let the caller dial how diverse the retrieved set is per intent (precise vs. broad), sweeping the relevance-diversity trade-off at inference time without retraining. This is a useful product feature rather than part of the core claim; the mechanism is left to future work.
