# SFT Data — Design Decisions & Measured Feasibility (2026-06-16)

Decisions taken in the 组会 discussion, with the data that grounds them. Supersedes the
earlier per-intent SFT-spec defaults where noted.

## Decision 0 — Data mechanism: timestamps, the next-5 target, and field splits

**What MIND actually gives us (two kinds of "click", different time granularity):**

| | what it is | timestamp granularity |
|---|---|---|
| `history` (col 4) | the user's **long-term** clicks (a static snapshot from before the log window) | **order only — NO per-click timestamp** (a user's history string is identical across all their impressions) |
| `impressions` (col 5) | what the user clicked **in this one exposure** | **one second-level timestamp per impression** (e.g. `2019-11-12 16:02:19`) |

So the correct statement is: *impressions are second-timestamped; the long-term history is
ordered but not per-click timestamped.* The next-5 target does **not** rely on history time — it
uses the **timestamped impression sequence**.

**The next-5 target spans MULTIPLE future impressions (by design).** Standing at a moment t
(= one impression), we walk the user's **later** impressions in timestamp order and collect
clicks until we have up to 5. Real example (user U79449, moment = impression #7 @ 16:02):

```
 #8  @16:18  pool 48   clicked: N19092
 #9  @17:10  pool 34   clicked: N24157, N42977, N33677
 #10 @17:41  pool 21   clicked: N49548
 → next-5 = [N19092, N24157, N42977, N33677, N49548]   (drawn from 3 different impressions)
```

This is intentional: a user's coexisting intents are **not** all clicked in one screen — the
sports one now, the news one two screens later. Merging the next few exposures' clicks is#/
exactly how we capture "the multiple intents the user holds over the near term."

**Per-moment field split (sliding window — every impression t is its own moment):**

| field | source | how it's cut at moment t |
|---|---|---|
| PROFILE | `history` (long-term) | all history minus the session tail → LLM-summarized NL paragraph |
| SESSION | tail ≤3 of `history` | last ≤3 history items (order-based "recent", since history has no per-click time) |
| CONTEXT | per-time, global | TRENDING(hour bucket) + ZEITGEIST(day bucket) at t |
| next-5 target | **later impressions** | next ≤5 real clicks after t, in impression-timestamp order |

**Why the next-5 spanning impressions forces the two eval protocols** (see Decision 2.5/3): the
5 targets live in different impressions with different candidate pools, so the retrieval pool
must contain all of them —
- **Protocol A (rerank):** sidesteps this — target = the CURRENT impression's clicks, pool =
  its own ~24 candidates (target always in-pool; the strict MIND reranking task).
- **Protocol B (retrieval):** target = next-5 (cross-impression), so pool = **union of those
  future impressions' candidate lists** (real example above merges to 69 items; targets are
  100% in-pool by construction). B is a *predict-the-near-future-intents* task, not same-screen
  rerank — one query at t is scored against clicks that happen across the next few exposures.

**Known limitation (open issue):** SESSION = "history tail ≤3" is an *order-based* proxy for
"recent" because history has no per-click timestamp. This inflates the session-shift rate (~23%)
— sometimes the tail is just the last-recorded items, not a genuine recent taste change. A
tighter cut (e.g. only history items sharing t's day) is a candidate fix.

## Measured data facts (MIND-small)

- **Reranking pool (the eval/retrieval unit):** each impression carries its own candidate
  list — median **24**, mean **37**, p95 **118** items. MIND protocol = **rerank within this
  pool**, not full-corpus. "retrieve → map back to target" = score the pool with the query, rank.
- **Future clicks per moment** (clicks in the user's *later* impressions): `≥1` = **68%**,
  `≥3` = **41%**, `≥5` = **27%**; **32% have 0** (last impression per user).
- **Near-future is multi-intent:** among moments with ≥5 future clicks, the next-5 span **3.47
  distinct categories** on average; **50.7%** span ≥4 categories; only **35%** are dominated
  (≥60%) by one category. → allocation genuinely varies by moment, but rarely "all one intent."

## Decision 1 — Profile: generate both, train on NL paragraph

`build_profiles.py` generates `interests` (tags) + `profile_summary` (one line) + `profile_nl`
(~80-word paragraph). **Training renders `profile_nl`** (`profile.render: nl`); tags/summary
stay in the parquet for a later ablation. (User override of the original "raw history" + this
finer choice of the paragraph over the one-liner.)

## Decision 2 — Target = next up-to-5 clicks; dynamic per-intent allocation

- **Target mode = `future_clicks`:** the supervision target is the user's **next up-to-5
  clicks** (across later impressions), not just the current impression's clicks. Capped at
  whatever exists (1–5); the 32% of moments with 0 future clicks fall back to floors.
- **Dynamic allocation (Option A, floored):** for each intent, the model emits
  `max(min_per_intent, #next-k clicks tagged that intent)` queries, capped at `max_per_intent`
  (config: min 1, max 3). So **every intent gets ≥1 query** (no collapse — preserves H1's
  "non-dominant intents not erased"), and the **count floats up** with how often that intent
  recurs in the near future. This is the verifiable form of "judge reliability → allocate
  effort": the allocation label is the empirical next-k category histogram, not a free-floating
  quota.
  - *Variable query count is allowed* — completions have 4–~8 query lines depending on the
    moment. Each query is still labeled by intent, so per-source recall eval stays clean.
- **Evaluation:** report Recall@K / NDCG@K for **K ∈ {1, 3, 5}** against the next-1 / next-3 /
  next-5 real clicks (not just next-1). Moments with fewer than K future clicks are scored on
  what they have; the 0-future bucket is reported separately.
- **Balance:** keep cold-start / session-shift floors AND oversample multi-category-future
  moments (the 50.7% with ≥4 next-5 categories), since those are where allocation matters.

## Decision 2.5 — Retriever is part of the method, NOT unified (2026-06-16)

Each method keeps its native retriever; we do **not** force a single one:
- **Ours / B1 / B3 / B4 → frozen BGE-base-en-v1.5** (dense semantic). Our queries are
  category-level and never copy target titles, so dense semantic matching is the right judge,
  and it **closes the BM25 title-copy reward-hack** (stuffing target words can't help a
  semantic retriever).
- **B2 = Rec-R1 → BM25** over a Rec-R1-style information-rich long query (history titles +
  abstracts concatenated). BM25 lexical matching is its native form; forcing it onto BGE would
  unfairly break it, just as forcing our category queries onto BM25 would unfairly penalize us.

Fairness is controlled by the **same final top-K and the same ground-truth**, not by the
retriever (per report §D.7: each method in its most natural form, only top-K held equal).
Measured aside: a Rec-R1-style query that copies target words scores R@20≈1.0 on BM25 — that's
lexical answer-copying (reward-hacking), exactly why our line uses dense retrieval + category
queries. We do **not** run "our queries over BM25" (meaningless given the no-title-copy rule).

## Decision 2.6 — Evaluation metrics, formal definition (2026-06-16)

**Symbols.** Moment $m$ (a moment = standing at one impression's time). next-K target set
$T(m)$; each target $i$ comes from its own source impression $\mathrm{imp}(i)$ with candidate
pool $P_{\mathrm{imp}(i)}$. Per intent: $T_s(m)$ = targets in $T(m)$ tagged intent
$s\in\{P,E,T,Z\}$ (a click may belong to several). Our system emits a query list $Q_s(m)$ per
intent (dynamic allocation, $|Q_s|\in[1,3]$); $Q(m)=\bigcup_s Q_s(m)$. $\mathrm{TopK}(q,P)$ =
the top-$K$ of pool $P$ ranked by query $q$. $\mathbb{1}[\cdot]$ = indicator.

Two principles fixed in discussion:
- **micro, not per-impression macro:** count *hit targets*, never average per-screen recalls
  (so a strong hit isn't diluted by other screens).
- **retrieve in the real source-screen pool, never a merged pool:** each target is judged in
  its own impression's full candidate pool (other intents present as distractors); only the
  *denominator* is restricted to the intent's targets.

### Metric 1 — per-source Recall@K (per intent; micro; union over that intent's queries)

$$
\mathrm{Recall}_s@K(m)=\frac{\displaystyle\sum_{i\in T_s(m)}\mathbb{1}\!\left[\,i\in\bigcup_{q\in Q_s(m)}\mathrm{TopK}\big(q,\;P_{\mathrm{imp}(i)}\big)\right]}{\bigl|T_s(m)\bigr|}
$$

Numerator = # hit targets (micro); denominator = that intent's target count; pool =
full source screen; multiple same-intent queries combine by **union** (coverage, not max).
Dataset-level: average over $M_s=\{m:|T_s(m)|>0\}$. NDCG: replace the indicator with
$1/\log_2(\mathrm{rank}+1)$ at each target's best rank in its source screen.

### Metric 2 — aggregate Recall@K (system total coverage vs single-objective)

**Protocol A (single screen — all of $T(m)$ in the current pool $P_m$): RRF-fuse, then one top-K.**
$$
\mathrm{Recall}^{A}@K(m)=\frac{\bigl|\,\mathrm{TopK}_{\mathrm{RRF}}\!\big(Q(m),\,P_m\big)\cap T(m)\,\bigr|}{\bigl|T(m)\bigr|},\quad
\mathrm{score}_{\mathrm{RRF}}(d)=\sum_{q\in Q(m)}\frac{1}{60+\mathrm{rank}_q(d)}
$$

**Protocol B (cross-screen next-K — RRF undefined across screens): union-over-queries, micro.**
$$
\mathrm{Recall}^{B}@K(m)=\frac{\displaystyle\sum_{i\in T(m)}\mathbb{1}\!\left[\,i\in\bigcup_{q\in Q(m)}\mathrm{TopK}\big(q,\;P_{\mathrm{imp}(i)}\big)\right]}{\bigl|T(m)\bigr|}
$$

Same shape as Metric 1 but denominator = the whole next-K set and queries = all of $Q(m)$.
Fairness vs Rec-R1: its $Q(m)$ is a single query, judged in the same per-target source pool at
the same $K$ — so "single objective vs multi-intent" is the only difference, top-K held equal.

| | per-source (M1) | aggregate (M2) |
|---|---|---|
| denominator | intent targets $T_s(m)$ | full next-K set $T(m)$ |
| queries | that intent's $Q_s$ | all $Q(m)$ |
| proves | each intent works (E/Z don't collapse) | total coverage > single-objective |
| protocol A | full pool, RRF top-K | RRF-fuse → one top-K |
| protocol B | micro: per-target source pool, union over queries | same, denom = full set |

## Decision 3 — Baselines under the formal metrics (`src/run_baselines_rerank.py`)

Implements Metric 1 (per-source micro) + Metric 2 (aggregate), both protocols. Retriever per
method (Decision 2.5): B1/B3/B4 = BGE, B2 = Rec-R1 long query on BM25. Numbers below are a
n=800 sample; rerun at higher n for the paper. (Earlier numbers in this doc's history used a
merged future pool / current-pool-with-future-targets — both superseded by the micro definition.)

### AGGREGATE Recall@K — multi-intent coverage vs single-objective (THE H1 number)

| | Protocol A R@1/3/5 | Protocol B R@1/3/5 |
|---|---|---|
| B1 flat (single query, BGE) | 0.178 / 0.357 / 0.473 | 0.139 / 0.294 / 0.388 |
| B2 Rec-R1 (single query, BM25) | 0.118 / 0.295 / 0.396 | 0.094 / 0.243 / 0.346 |
| **OURS-ceiling (union over intents, B4-sub)** | **0.336 / 0.558 / 0.660** | **0.278 / 0.495 / 0.606** |

→ The multi-intent union covers **~0.61 vs ~0.39** (Protocol B R@5) of the user's near-future
clicks vs the best single query. **A single objective, however well-written, cannot cover
coexisting intents** — this is the quantified H1 claim. (OURS here is the *ceiling*: queries
built from true target categories; a trained policy lands between B3 and this.)

### PER-SOURCE Recall@K (micro: each target judged in its own source screen)

**Protocol A** (R@5): B3 / B4-cat / **B4-sub**
| source | B3 | B4 cat | **B4 sub** |
|---|---|---|---|
| personalized | 0.381 | 0.432 | **0.574** |
| exploratory | 0.304 | 0.548 | **0.618** |
| trending | 0.415 | 0.549 | **0.641** |
| zeitgeist | 0.365 | 0.519 | **0.627** |

**Protocol B** (R@5): B3 / B4-cat / **B4-sub**
| source | B3 | B4 cat | **B4 sub** |
|---|---|---|---|
| personalized | 0.325 | 0.391 | **0.504** |
| exploratory | 0.298 | 0.531 | **0.634** |
| trending | 0.368 | 0.472 | **0.550** |
| zeitgeist | 0.357 | 0.498 | **0.642** |

**Findings (both protocols):**
1. **B4-sub > B4-cat > B3** everywhere — finer (`<div:0.2>`) queries raise the ceiling; the
   policy should be trained to exploit sub-category specificity.
2. **B3 → B4 gap = the headroom** SFT/RL must close; the trained policy should land between them.
3. Protocol A (single-screen rerank) reads higher and is field-comparable; Protocol B
   (predict next-5 across screens) is harder and carries the multi-intent story. Report both.

## Decision 4 — LLM-generated queries (Sonnet 4.6) beat the template, 3 div levels (2026-06-20)

We replaced the template pseudo-labels with **LLM-generated** queries (`src/gen_llm_queries.py`):
one Bedrock call per moment → 4 intents × 3 div levels (0.8 broad / 0.5 medium / 0.2 focused).
Entities allowed only from PROFILE / CONTEXT material, never from target or SESSION headlines
(div=0.2 can name a current event from CONTEXT — e.g. an impeachment hearing — but never copies
the answer). Generated 2,363 moments (5,000-profile users), 0 failures.

**Fairness fix:** the template baseline (B3) was re-done to use input-side categories
(Personalized←profile, Trending/Zeitgeist←CONTEXT, Exploratory←novel-beyond-profile) — it no
longer peeks at target categories. Full @1/3/5/10 table: `reports/eval_llm_table.md`.

Per-source micro Recall@5 (B3 fair / **LLM div0.2** / B4 oracle):

| source | Protocol A (B3 / LLM0.2 / B4) | Protocol B (B3 / LLM0.2 / B4) |
|---|---|---|
| personalized | 0.367 / **0.453** / 0.577 | 0.359 / **0.452** / 0.539 |
| exploratory | 0.345 / **0.367** / 0.652 | 0.487 / **0.655** / 0.648 |
| trending | 0.397 / **0.436** / 0.646 | 0.362 / **0.399** / 0.567 |
| zeitgeist | 0.415 / **0.509** / 0.718 | 0.375 / **0.485** / 0.644 |

**Findings:**
1. **LLM > fair template on all 4 sources, both protocols.** The earlier "Personalized LLM ≈
   template" was an artifact of the old B3 peeking at target categories; with a fair B3, LLM wins.
2. **div granularity helps** — 0.8→0.5→0.2 generally increases recall; clearest on Zeitgeist
   (0.45→0.46→0.51 Protocol A). Confirms the `<div>` design is worth training.
3. **Exploratory LLM ≈ matches the oracle** (Protocol B R@5 0.655 vs ceiling 0.648; R@10 0.78 vs
   0.78) — LLM writes excellent "step-outside" queries.
4. **Trending is furthest below its ceiling** at every K — the source most in need of RL lift.
5. These are *pre-training* pseudo-label numbers; a trained policy must approach LLM/B4 without
   seeing the target. This is the warm-start data SFT will use.
