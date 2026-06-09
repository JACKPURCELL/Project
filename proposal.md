# Project Proposal — Reinforcement Learning for Personalized Multi-Source Query Generation in Content Discovery


## Problem

Modern content-discovery surfaces show users tappable natural-language prompts — *"Gripping mystery
shows to binge"*, *"Breaking stories everyone's watching"*. Behind each prompt is a retrieval call,
and the prompts come from **four distinct intent sources**:

- **Trending** — what the crowd is engaging with right now
- **Personalized** — the user's established tastes
- **Exploratory** — unfamiliar territory the user hasn't engaged with
- **Zeitgeist** — current real-world events and cultural moments

Today the retrieval stage issues **one dense query built from a single flat encoding of the user
profile** (summarized offline from behavioral history — lossy, possibly stale, partially missing for
sparse users). Three failures follow:

1. **Source identity collapses.** All sources pull from the same flat profile, so the *exploratory*
   source retrieves near-neighbors of established tastes — it can't actually explore.
2. **Profile–context mismatch is invisible.** When the current session contradicts the long-term
   profile (genre shift, lapsed-returning user, adult watching kids' content), retrieval can't detect
   or adjust.
3. **Sparse-profile users degrade uniformly** instead of gracefully routing around missing signal.

**Core issue: one flat query cannot serve four different intents.**

---

## Hypotheses

- **H1 (main).** A small generative model that emits **one retrieval sub-query per source**, trained
  via RL against an **end-to-end retrieval-quality reward**, beats both deterministic template
  stitching and flat-profile retrieval.
- **H2 (most novel).** Conditioning on **short-term session state** lets the policy learn *when to
  down-weight* a stale profile and trust the current session instead — one mechanism for staleness,
  cold-start, and intent-shift. **No new token, no labels** (SESSION is just a prompt field; the recall
  reward does the rest). Proven by **bucketed evaluation + a −session ablation**.
- **H3.** A caller-specified **diversity-control token `<div:·>`** lets a single policy sweep the
  relevance↔diversity Pareto frontier **without retraining**, trained via a diversity-following reward.

> **Why H2 needs no token but H3 does:** "trust profile or session?" is fully inferable from the
> PROFILE/SESSION fields already in the prompt — adding a token would be a redundant device. "How
> diverse should results be?" is an external instruction the prompt cannot reveal, so H3 needs an
> explicit `<div>` input.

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

---

## Method

Everything is realized through **one prompt interface**. A single ≤1B policy is called once per
source; H1/H2/H3 are three fields in the same prompt. This is the heart of the design — the group
should focus here.

```
[USER PROFILE]      long-term profile summary (from history)        ← per-user
[SESSION]           recent clicks in the current session            ← per-user  (H2: just a field)
[DIVERSITY]         <div:0.3>  0.1 … 0.9                            ← caller-specified token (H3)
[TRENDING CONTEXT]  global top-trending categories/titles (hourly)  ← per-time
[ZEITGEIST CONTEXT] global burst entities/events (daily)            ← per-time
[SOURCE]            {Trending | Personalized | Exploratory | Zeitgeist}
→ Generate a natural-language discovery prompt:
```

`<div>` is the only control token (an input the caller clamps). H2 needs no token — it's just the
`[SESSION]` field plus a reward that does the rest.

**3.1 Multi-source generation (H1) — 🔶 designed.**
The policy emits one sub-query per `[SOURCE]`. Each sub-query retrieves top-K from a frozen BGE index;
reward = retrieval recall vs that source's ground-truth targets (mined in Week 1-2). Different sources
read different fields: Personalized/Exploratory lean on PROFILE+SESSION; Trending/Zeitgeist must use
the per-time CONTEXT fields (these are *external, time-varying* facts that cannot be inferred from a
profile — without them the model hallucinates stale trends).

**3.2 Session conditioning (H2) — 🔶 designed.**
SOURCE and reliance are *orthogonal*: `[SOURCE]` names the intent (Personalized vs Exploratory…);
reliance is *which* signal — long-term PROFILE or current SESSION — the query should lean on. H2 is
about the latter. Example: an NFL fan (profile=sports) now reading politics — under `Personalized`,
"match taste" could mean sports (trust profile) *or* politics (trust session); under `Exploratory`,
"avoid the known" flips direction depending on which is treated as "known". The policy weighs PROFILE
vs SESSION via attention and decodes directly — **no extra token, no labels.** The recall reward
(computed against the user's *actual* session clicks) does the teaching: when the two disagree, leaning
on SESSION retrieves better, so GRPO rewards it. This is the RL + dynamic down-weighting that LLM-TUP
(static attention-fusion) doesn't do. *Prerequisite:* the batch must contain enough shift/cold-start
cases or the policy never sees the situation — hence oversampling them (a precondition for H2, not a
cosmetic detail). *Predicted asymmetry:* H2 should move Personalized/Exploratory most; Trending/Zeitgeist
ride on external context and barely change — a falsifiable check.

**3.3 Diversity control token (H3) — 🔶 designed.**
*Diversity here = how heterogeneous the returned top-20 list is internally* (intra-list diversity, ILD
= mean pairwise distance among results), **not** how far from the user's taste. E.g. for a sports fan
under `Personalized`: low div → all NFL; high div → NFL + NBA + MLB + betting (still sports, but spread
across sub-areas). `<div:d>` is an **input** prefix; during SFT/RL we randomly sweep `d ∈ {0.1…0.9}` and
add `R_followdiv = 1 − |ILD(retrieved) − d|`, so the policy learns to widen/narrow on command. At
inference the caller clamps `<div>`; **one policy sweeps the whole frontier without per-point
retraining** (after CoRec). H3 needs an explicit token precisely because how-diverse is an external
instruction the prompt can't otherwise reveal.

**3.4 Reward design — 🔶 designed.**
- **Main:** `R_recall(s) = Recall@K(retrieved | targets[s])`, K=20, per source, position-debiased.
- **Auxiliary:** `R_div` (novelty bonus for Exploratory), `R_format` (valid NL, 5–25 words),
  `R_cross = −max_{s'≠s} cos(q_s, q_{s'})` (the 4 queries must differ — key to preventing source collapse).
- **H3:** `R_followdiv` (above).
- **Total:** `R = R_recall + 0.2·R_div + 0.1·R_format + 0.2·R_cross + 0.3·R_followdiv`; each component
  normalized to [0,1], reward whitening via running mean/std.

---

## Training Plan: Qwen3.5-2B + GRPO on MIND  🔶

**Data construction.**
- Source: MIND `behaviors.tsv` (impression sessions) + `news.tsv` (title, abstract, category, Wikipedia entities).
- Long-term profile: LLM-summarized NL summary of history (cached). Session state: clicked titles in the prior 30 min.
- Per-time context (precomputed, shared across users — cheap): Trending (hourly) and Zeitgeist (daily).
  **Same statistics produce both the context (input) and the Trending/Zeitgeist targets (supervision)** — one computation, two uses.
- 4-source ground-truth targets: mined from clicks (the Week 1-2 deliverable; see Results).
- **Strict no-future-leakage:** every time-windowed statistic uses only data before time *t*.

**Model.**
- Generator policy: **Qwen/Qwen3.5-2B**. Retriever: **BGE-base-en-v1.5** (768-d), encodes all news, **frozen**.
- Reward = retrieval recall (scalar); no learned reward model needed.

**Stage 1 — SFT warm-start.**
- Pseudo-labels are **reverse-constructed from the targets** (take each source's target news, abstract
  their *category/genre-level commonality* — never the literal title, to prevent reward-hacking — into
  one query). A query derived from the answer almost always retrieves it back.
- **Quality is enforced by an objective judge, not GPT:** every candidate is filtered by `recall ≥ baseline`.
  GPT-4o is only a fallback (N=8 candidates, keep highest-recall) for samples the cheap method fails on.
- **~5–10K filtered samples are likely enough** (Instruct model + LoRA learns fast). SFT need not be
  perfect — it only needs to give RL a non-zero start. Gate: val Recall@20 ≥ flat-profile baseline.
- Hyperparams: lr 1e-5, batch 64, 2–3 epochs, BF16, LoRA r=16. **KL anchor for RL = the post-SFT model.**

**Stage 2 — GRPO RL.**
- **GRPO** (no critic → saves memory; the 4 sources form a natural rollout group). *Choosing GRPO is an
  engineering call (native group, no critic), not an empirical GRPO>PPO claim.*
- Group: per `(profile, session, diversity)` prompt, sample 4 sources × 4 trajectories = 16; normalize advantage within group.
- KL: β=0.05 to the SFT model. Exploration: temp 1.0 / top-p 0.95 (train), 0.7/0.9 (infer), entropy bonus 0.01.
- Hyperparams: lr 5e-7, rollout batch 512, mini-batch 64, 1000–2000 steps. Stability: reward clip ±5σ,
  grad clip ≤1.0, val Recall@20 every 100 steps with 3-strike early stop, BGE frozen.
- Framework: **verl** or OpenRLHF (not TRL). Compute: SFT ~1 day; RL ~3–5 days on 8×A100-80G.

**Open design point — joint vs. independent generation.** SFT: independent (one forward per source,
clean). RL: consider *joint* autoregressive generation of all 4 (each query sees the previous ones →
avoids repetition at the root, stronger than `R_cross`). Make it an ablation — it directly tests the
source-collapse claim.

---

## Datasets

- **MIND (Microsoft News)** — primary. Impression sessions, second-level timestamps, Wikipedia
  entities (Zeitgeist), natural cold-start news. Validates H1/H2/H3.
- **KuaiRand (random-exposure subset)** — later. Randomly-exposed clicks are **unbiased exploration
  ground truth** → validates the Exploratory source free of exposure bias.

---

## What's Already Done — Week 1-2 Results ✅ (de-risks the project)

Full data pipeline built & validated on MIND-small (50K users, 157K impressions, 6 days). **No model
trained yet** — this stage proves the supervision signal exists.

**1. The four sources are real and minable.** Per-source ground-truth targets, mined under strict
no-future-leakage rules:

| Source | Mined target instances | Impressions with signal | Coverage |
|---|---|---|---|
| Personalized | 130,962 | 97,053 | 63% |
| Trending | 118,903 | 99,245 | 63% |
| Exploratory | 73,734 | 62,248 | 40% |
| Zeitgeist | 42,415 | 38,975 | 27% |

→ Every source clears the SFT/RL data need (~5–10K) by **4–26×**. Exploratory/Zeitgeist are sparser
(expected), but absolute volume is ample. **GO.**

**2. The Zeitgeist signal is meaningful, not noise.** Unsupervised burst detection recovered that
week's real news: *Santa Clarita / Saugus High School* (the Nov-14 shooting), *Ukraine / Adam Schiff /
Erdoğan* (impeachment hearings + state visit), NFL teams on game-day, Veterans Day — strong
face-validity that the source definitions capture genuine intent.

**3. Baselines confirm the problem (the H1 motivation).** Flat-profile retrieval over the full corpus
— exactly what production does today — achieves **Recall@20 ≈ 0.02**. A flat query cannot find the
right content in an open-corpus discovery setting. This is the gap our method targets. *(A
sanity-check in-impression rerank confirms retriever + targets are wired correctly: dense > BM25,
Personalized > Exploratory, as expected.)*

**Bottom line: the data supports training — signal is present, clean, and the flat baseline is
demonstrably weak. Exactly the setup H1 needs.**

---

## Evaluation

**How we score a generated query (the protocol).** We never compare a query to a click directly — a
frozen retriever sits in between. The model's query is encoded by BGE and retrieves the top-20 *news*;
the ground truth is the per-source **target news** that Week-1-2 mined from the user's clicks. Both
sides are then **sets of news IDs**, so `Recall@20 = |retrieved ∩ target| / |target|`, `NDCG@20`
likewise. This is exactly the RL reward — objective, no human labels (Nogueira & Cho 2017's
reward=recall). *Caveat:* retrieval is over the full corpus while clicks only label the ~37 items the
user was shown, so a genuinely-good-but-never-shown news counts as a miss (exposure bias → absolute
recall is conservative; Exploratory gets unbiased validation on KuaiRand).

**H1 — does multi-source RL beat flat / templates?**  *(method ready)*
*Ours (SFT+GRPO)* vs. flat+BM25, flat+BGE, DMQR templates, multi-vector, SFT-only. Recall@K / NDCG@K,
aggregated **and per source**. Success = beats templates + flat, especially on Exploratory/Zeitgeist.

**H2 — does session conditioning handle mismatch?**  *(bucketed eval + ablation)*
Aggregate metrics hide H2 (~80% of sessions are continuation-type and dominate the average), so report
by bucket:

| Bucket | Expectation |
|---|---|
| Continuation (~80%) | roughly flat |
| Session-shift (history ≠ session category) | **H2 lifts here** |
| Cold-start (truncated history) | **H2 lifts here** |

**The key evidence is the −session ablation** (drop the `[SESSION]` field): it should fall *most* on
the shift/cold-start buckets, pinpointing session's causal contribution to exactly those scenarios.
Cold-start subsets are synthesized by truncating normal users' history (controlled, unlimited supply).

**H3 — diversity control.**
Sweep `<div>`; plot the (Recall, ILD) Pareto frontier; compare to retraining a fixed-diversity model
per point; check the follow-error shrinks with training.

**Honest success criteria.** Exploratory/Zeitgeist signal is inherently weaker/noisier (exposure bias:
logged data rarely shows users exploratory content). We do **not** expect their absolute numbers to
match Personalized. Success = improvement **relative to each source's own baseline** + **higher
retrieval novelty**, not absolute parity. Unbiased Exploratory validation uses KuaiRand random exposure.

---

## TODO (not yet built)

- **Cold-start / session-shift subset construction — serves H2.** Natural cold-start is only ~2% of
  users, so we'll *synthesize* it: truncate normal users' history (keep first 1–3 clicks, score on
  their later clicks), and filter session-shift cases (history category ≠ session category). Not done
  in Week 1-2 (not required there); only needed for the **H2 bucketed evaluation**, and depends on the
  still-open H2 session-data decision — build once that's settled.
