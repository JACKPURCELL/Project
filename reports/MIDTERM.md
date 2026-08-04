# Intent-Q: Reinforced Query Generation for Decomposed Multi-Intent Recommendation


## Abstract

Personalized recommendation is typically served by a single retrieval-and-ranking pass: one representation of
the user is used to retrieve and rank a single list from the item pool. Yet a user's demand at any moment is not
singular; they typically hold **several competing intents at once**, each pulling toward a different region of
the item space. When these coexisting intents are folded into one query and one retrieval, similarity is
dominated by the strongest intent and the rest are structurally diluted; the intent meant to explore can only
retrieve near-neighbors of established preference. We propose **Intent-Q**, which decomposes recommendation into
a set of explicit, coexisting intents and generates a *separate* natural-language retrieval query per intent, so
that each query drives its own retrieval into a different region of the item space. A single ≤4B language-model
policy produces all queries and is trained end-to-end with reinforcement learning (GRPO) against retrieval
quality over a *frozen* dense retriever, where each query is scored by its own retrieval and rewarded
independently. In large-catalog cold-start, the target usually falls outside the top-k cutoff, where truncated NDCG@k is zero and
gives no gradient. We therefore introduce a continuous **global-rank reward**: the target's normalized rank across
the entire candidate pool, which stays informative everywhere and keeps pushing the target upward. We instantiate
Intent-Q on **three tasks**, each with its own intent set: personalized news recommendation (MIND), full-catalog
sequential product recommendation (Amazon Beauty), and full-catalog product search (Amazon ESCI). Intent
decomposition delivers a consistent gain on all three. On MIND news, decomposition surpasses single-query and
concatenation baselines under a controlled candidate-pool protocol, and the intents that benefit most are the
*non-dominant* ones a single retrieval structurally dilutes, such as exploring new directions and tracking breaking
events. More importantly, reinforcement learning reaches an intent behavior that prompting alone does not: on the
complementary intent (a cross-category, sequential follow-on), the trained policy improves roughly 6× over its
zero-shot base and surpasses a much larger zero-shot model. The third task changes what the intents are rather than
only the domain: they are not mined by our rules but taken from human annotations of the relation between a search
query and a product (Exact, Substitute, Complement), and they attach to a query rather than to a user, so the
decomposition is tested on a third party's definition of intent and without any user modeling at all. There the
trained policy raises Complement NDCG@10 by 38% over the shopper's own search query at no cost on Exact or
Substitute, and it learns per intent whether to rewrite the query at all, contracting to near verbatim copies where
rewriting hurts and expanding only where a companion product must be described.

> **Where the work stands at mid-term.** The full system is trained and evaluated end-to-end on all **three
> tasks**, and the *trained* single-query ablation now exists on all three as well, so the decomposition claim
> rests on matched-training comparisons rather than on a fixed untrained base. Every number below is measured. What
> is not yet in: the reward ablation in §6.3 rests on run history rather than a matched controlled comparison, and
> the trained single-query policy collapsed late on Amazon Beauty (§6.1), so that arm is read at its best
> validation step rather than at step 400. One result cuts against us and drives the second half: on
> refined-setting MIND a much larger zero-shot model (Sonnet) edges our 4B policy (0.460 vs 0.438).

* * *

## 1. Introduction

Modern personalized retrieval, however elaborate its user modeling, almost always resolves to **a single
retrieval pass**: the user is compressed into one representation (a query, or a profile vector), matched once
against the item pool, and returned as one ranked list. The mature "generate-a-query-then-retrieve" line
(GPT4Rec, GLoSS, Rec-R1) is exactly this: **one query, one retrieval**.

The issue is *not* whether that query aims at a single target or many: a single query can perfectly well try
to express several intents at once. The issue is that **a single retrieval offers only one similarity space.**
When a user's several present intents are folded into the same query and matched once, the similarity is
**dominated by the strongest intent** (almost always continuing established preference), and the rest are
**structurally diluted**. The intent meant to explore can only retrieve near-neighbors of known preference;
**intent identity is lost in that one collapsed retrieval.** A second cost follows from the same collapse: when
the long-term profile *conflicts* with the current context (a taste shift, a returning lapsed user) or is
*missing* (cold start), a single representation has no way to express the decision of whether to trust it.

Crucially, a user's demand at a given moment is not a single point but a *set of concurrent intents* that draw
on different signals: continuation of an established preference (long-term history), exploration beyond it (the
current session's new direction), and reaction to time-varying external context (what is broadly popular, or
what is breaking now). These intents **coexist and compete**, and they are not reducible to one another:
exploration is not continuation with noise, and a breaking-event intent cannot be inferred from history at all.
The composition of the set is domain-dependent (news exposes timeliness- and burst-driven intents that
e-commerce lacks; e-commerce exposes complementary and brand-loyal intents that news lacks), but the structural
fact is constant: **a single collapsed retrieval, sharing one similarity space, cannot serve concurrent intents
that pull toward different regions of the item space.**

**Intent-Q.** We therefore decompose the single retrieval into **one natural-language query per intent, each
retrieved and rewarded independently**, produced by a single small policy over a frozen dense retriever. Our
contributions:

1. **Intent decomposition as a retrieval architecture.** One query per intent, each with its own retrieval and
   its own reward, so non-dominant intents are no longer diluted by the dominant one. A single ≤4B policy serves
   every intent through one prompt interface (§3.2).
2. **End-to-end RL over a frozen retriever.** GRPO optimizes retrieval quality directly, with no reward model
   and no human labels, and assigns credit to the generated query across a retriever that is never updated
   (§3.3).
3. **The global-rank reward.** A continuous term, the target's normalized rank across the whole pool, that keeps
   supplying gradient exactly where truncated NDCG@k is identically zero. This is what makes full-catalog
   training work at 44k and at 205k items (§3.4).
4. **One method, three tasks, three intent sets**, including one task where the intents are human annotations we
   did not design and there is no user to model at all (§3.5).
5. **Two findings about what the trained policy actually learns:** the gains concentrate on the intents a single
   retrieval structurally dilutes (§6.1), and RL acquires behavior prompting does not reach, including the
   decision *not* to rewrite where rewriting hurts (§6.2, §6.4).

**Why three tasks and not three datasets.** The three differ in what an intent *is* and in what the policy is given,
not merely in which catalog is retrieved from:

| | **Task 1: news recommendation** | **Task 2: sequential product recommendation** | **Task 3: product search** |
|---|---|---|---|
| Dataset | MIND | Amazon Beauty | Amazon ESCI |
| Intent attaches to | a user at a moment | a user at a moment | **a query** |
| Where intents come from | mined by our rules | mined by our rules | **human annotations** |
| Policy input | history + session + context | history + session + context | **the search query alone** |
| Retrieval | ~23-candidate pool | full catalog, 44k | full catalog, 205k |
| Target | one clicked article | one next purchase | **many labelled products per intent** |

Tasks 1 and 2 test whether decomposition serves the coexisting intents of a *user*. Task 3 removes the user
entirely and tests whether decomposition serves the coexisting intents latent in a *query*, under intents someone
else defined. That last point answers the sharpest objection to the first two tasks: on MIND and Amazon Beauty we
*mine* the intents with our own rules, so decomposition could conceivably work only because we invented the
partition, whereas on ESCI the three intents are Amazon's own human annotations of the relation between a search
query and a product (Exact, Substitute, Complement).

* * *

## 2. Related Work

The closest existing line, **generating retrieval queries from user history**, has matured rapidly, but
remains locked to one query and one retrieval. Work on serving user interests through generated text (or learned
vectors) for recommendation splits into four lines:

* **Line 1, Prompting (no training):** prompt an LLM to generate a profile/query, e.g.
  [LLM-REC](https://arxiv.org/abs/2307.15780) (2023, expand item descriptions),
  [ONCE](https://arxiv.org/abs/2305.06566) (2023, summarize history into a profile).
    * *Gap*: the model never learns; it just follows a prompt, so quality is hit-or-miss and is never tuned
      toward "does this actually recommend well." **We measure this line directly** via a strong zero-shot
      baseline (Claude Sonnet-4.6) and find it is competitive on news but beaten on e-commerce (§5).
* **Line 2, SFT (supervised fine-tuning):** e.g. [GenUP](https://arxiv.org/abs/2410.20643) (2024, generate an
  NL profile, then fine-tune for POI recommendation).
    * *Gap*: SFT learns only by imitating its labels; it gets no signal on whether the result actually
      retrieves well, so it cannot improve beyond those labels.
* **Line 3, RL / preference alignment (train using "did it recommend well" as feedback), where we sit:**
    * [GPT4Rec](https://arxiv.org/abs/2304.03879) (2023) founded "generate query then retrieve";
      [GLoSS](https://arxiv.org/abs/2506.01910) (2025) upgrades the retriever to dense semantic retrieval.
    * [Rec-R1](https://arxiv.org/abs/2503.24289) (2025) trains the generator with retrieval hit-rate as the
      reward, in an RL loop. It generates a **single** query aimed at predicting the next item. We compare
      to its reported numbers directly on both tasks it shares with us: Amazon Beauty NDCG@10 (§5.2) and
      ESCI NDCG@100 (§5.3).
    * [LangPTune](https://arxiv.org/abs/2410.18870) (2024) / [LettinGo](https://arxiv.org/abs/2506.18309)
      (2025) also train with RL/DPO but generate a user **profile**, scored by recommendation quality.
    * *Gap*: whether it outputs a query or a profile, it produces just **one**, aimed at just **one** target.
* **Line 4, Multi-interest (learned vectors, not generated text):** e.g.
  [kNN-Embed](https://arxiv.org/abs/2205.06205) (2022) or [GPR4DUR](https://arxiv.org/abs/2310.20091)
  (NeurIPS 2024).
    * *Gap*: the representation is latent and uninterpretable, and it only captures tastes the user already
      showed. Even uncertainty-driven "exploration" probes within **known** interests, not something genuinely
      beyond history.

**Shared blind spot:** across all four lines, every work produces a single query/profile (or vectors clustered
from history) matched in a single retrieval. Even those that produce several, or chase "diversity," only
describe that one retrieval's representation more fully; **none serves the user's coexisting intents through
parallel, independent retrievals.**

**Positioning against the closest reported numbers.** Two external results appear in our tables as reference
points: **Rec-R1** (single-objective RL, Amazon Beauty NDCG@10 ≈ 0.034, ESCI NDCG@100 ≈ 0.316) and **PNR-LLM** (Hierarchical
LLM Prompting for news, MIND NDCG@10 = 0.4349). Neither decomposes intent; both operate in the same
generate-then-retrieve regime, so they frame our contribution without subsuming it.

* * *

## 3. Intent-Q

### 3.1 Setup and notation

A request carries a **context** `c`. On the two recommendation tasks `c` is a user at a moment (long-term
history, current session, and time-varying external signals); on the search task `c` is a single search query.
The task also fixes an **intent set** `I = {i_1, ..., i_m}` and a catalog `X` of `N` items. A frozen text encoder
`E` embeds both queries and items.

The conventional formulation produces one query `q = π(c)`, ranks `X` once by `sim(E(q), E(x))`, and returns the
top-K. **Intent-Q instead produces `m` queries**, `q_j = π(c, i_j)`, one per intent, ranks `X` separately for
each, and evaluates intent `i_j` against **its own** target set `Y_j ⊆ X`. Both formulations use the same
frozen `E`, and both return the same total result budget, so the comparison is at equal cost to the serving
system.

Two structural properties of this setup matter later. First, intents differ in *volume*: on every task, one
intent (continuation of established preference, or Exact match) accounts for far more of the labelled targets
than the others, which is precisely why a single collapsed similarity is pulled toward it. Second, `Y_j` for one
intent contains items that are **negatives** for the others, so the per-intent objectives genuinely compete
rather than reinforce.

### 3.2 Intent decomposition

One prompt interface, one ≤4B policy, generating a separate retrieval query per intent, so a single policy
produces the queries for all intents. The same interface carries the context as input fields:

```
[PROFILE]    long-term history (up to 100 items)   ← per user
[SESSION]    recent activity this session          ← per user (disambiguation reads this)
[CONTEXT]    external, time-varying signals         ← per time (precomputed, shared: trending / burst)
[INTENT]     the intent to serve                    ← a separate query per intent
   ↓  one policy → one natural-language retrieval query, per intent
   ↓  frozen dense retriever ranks candidates by the query
```

The set of intents is a **parameter of the task, not of the method**: four for news recommendation, four (a
different four) for product recommendation, three (human-labelled) for product search; the architecture is
unchanged. Which input fields are populated is likewise per-task: product search has no users, sessions or history,
so only `[INTENT]` and the search query itself are filled, and the method degrades gracefully to that case. That
one interface covers all three tasks is itself part of the design claim.

We use **per-intent generation**: one forward pass per intent, independently sampled and independently rewarded.
Joint autoregressive generation of all `m` queries in one pass is the natural alternative, and it is the one
design choice we have not yet ablated (§8).

### 3.3 Policy and training

* **Models.** Policy: **Qwen3-4B-Instruct**. Retriever: **Qwen3-Embedding-4B**, **frozen** throughout. A large
  frozen embedder gives a strong, fixed ranking substrate, and freezing it keeps credit assignment clean: only
  the query is trained, so any gain is attributable to the generated text rather than to a co-adapted encoder.
* **Objective.** GRPO directly optimizing retrieval quality (following Rec-R1), with **no reward model and no
  human preference labels**, only the rule-based reward of §3.4.
* **Why RL rather than SFT.** Supervision here is indirect. We want to optimize the generated query, but the only
  observable signal is user behavior over *items*, with a retriever in between, so no target query exists to
  imitate. RL uses the retrieval result as the reward and performs exactly this credit assignment across the
  frozen retriever.
* **Rollout structure.** Each training row is one `(context, intent)` pair, so a batch of contexts expands into
  `m` independently rewarded rollout groups. This is what lets one policy serve heterogeneous intents without a
  per-intent head.

### 3.4 The global-rank reward

For a single target at rank `r` in a pool of `N` scored items:

```
global_rank = 1 − (r − 1) / (N − 1)
```

This is the fraction of the pool the target outranks: 1.0 when the target is #1, 0.0 when it is last, and
**continuous everywhere in between**. Unlike NDCG@k (which is 0 for any `r > k`), the global-rank term keeps pushing the target
upward even when it is far outside the cutoff. That "move-it-up" gradient is what makes 44k-item cold-start
learnable, and it replaces the noisy pairwise-semantic reward term of earlier versions. The full reward is:

* **MIND** (≈23-candidate pool): `reward = 0.6·NDCG@10 + 0.4·global_rank + 0.01·format`
* **Amazon Beauty** (44k full catalog): `reward = 0.6·NDCG@500 + 0.4·global_rank + 0.02·format`
* **ESCI** (205,594 full catalog): `reward = 0.6·NDCG@500 + 0.4·global_rank + 0.02·format`

![Reward as a function of the target's rank, ESCI](figures/reward_vs_rank.png)

*Reward against the target's rank on ESCI's 205,594-product catalog (single positive; the format term omitted).
Past the cutoff, pure NDCG@500 is identically zero, so a rollout at rank 501 is scored exactly like one at rank
38,114 and the gradient vanishes over 99.8% of the catalog. Our reward drops by only `0.067` at the cutoff and
then keeps falling continuously (`0.399` at rank 501 → `0.205` at rank 100,000). Rendered by
`scripts/plot_reward_vs_rank.py --all`, which also emits the Beauty variant and a CSV table view; the numbers
below are read off that table.*

Concretely, on ESCI: rank 1 → `1.000`, rank 10 → `0.573`, rank 100 → `0.490`, rank 500 → `0.466`, rank 501 →
`0.399`, rank 10,000 → `0.381`, rank 100,000 → `0.205`. The same coefficients on Beauty's 44k catalog give the
same `0.067` cliff but a tail that decays sooner (`0.218` at rank 20,000, where ESCI is still at `0.361`), which
is the sense in which the term is scale-robust rather than tuned per catalog. Note that this curve is the
single-positive idealization; ESCI rows are multi-positive, so `1.000` is not attainable there.

Two details differ on ESCI. First, MIND and Beauty have a **single** leave-one-out target per row, whereas an ESCI
row carries **many** human-labelled positives for its intent (≈11.4 Exact, ≈2.9 Complement per query), so NDCG is
computed multi-positive, normalized by the ideal DCG for that row's positive count, and the global-rank term is
averaged over the positives. Second, and load-bearing: the positives for intent *i* are **only** the products a
human labelled with relation *i*, and the *same query's* products under the other two relations stay in the catalog
as **hard negatives**. Without that, a Complement description that drifts into describing the exact match would
still rank well and all three intents would collapse onto "retrieve the Exact items."

### 3.5 Instantiating the intent set on three tasks

On the two recommendation tasks, intents are constructed from behavioral logs **by rule**, so the same method
instantiates a task-appropriate intent set on each; on the search task they are read off **human labels** instead.
For the two mined sets the unifying principle is: an **external/internal signal** (global
trending, entity burst, category transition, new session direction) proposes a *set* of candidates, and the
**user signal** (history + current session) disambiguates *which one* this specific reader/shopper acts on.

The mined intents are not rare corner cases. Mining real clicks under strict no-future-leakage, each intent is
abundantly present, far above what training needs:

|Real target instances	|Personalized	|Exploratory	|Trending	|Zeitgeist	|
|---	|---	|---	|---	|---	|
|**MIND** (news)	|130,962	|73,734	|118,903	|42,415	|
|**Amazon Beauty** (e-commerce)	|117,083	|n/a	|112,411	|n/a (no counterpart)	|

The kinds of intent vary by domain: news has a Zeitgeist intent that e-commerce has no counterpart for, and on
Amazon the generic *Exploratory* intent proved weak and semantically ill-posed for products, so it is replaced by
two e-commerce-native intents that are data-verified to carry independent signal, **Complementary**
(recent-purchase category-transition lift ≈ 5×) and **Brand-loyalty** (brand recurrence ≈ 10%). Folding any of
these into a single retrieval discards real, independently-present demand.

#### Task 1: news recommendation (MIND), 4 intents

| Intent | Definition (labeling rule) | Retrieval target |
|---|---|---|
| **Personalized** | target **sub-category** ∈ user's high-freq history sub-categories (≥3×) | continue a fine-grained sub-topic the reader repeatedly consumes |
| **Exploratory** | target category ∉ history top-5, and ∈ current-session categories | the **new direction** the session turned to |
| **Trending** | target in the top-5% globally-clicked pool in the last hour | the trending story **this reader** would click |
| **Zeitgeist** | target is <24h-old news whose entity burst ≥3× in the prior 6h | the breaking story **this reader** would click |

*Design note:* Personalized is defined at **sub-category** rather than category granularity. That change cut
same-class candidate competition from **8.9 → 2.8** candidates per pool, which is what makes the intent a
well-posed retrieval target rather than a coin-flip among same-category items. History context is 100 items.

#### Task 2: sequential product recommendation (Amazon Beauty), 4 intents

| Intent | Definition | Retrieval target |
|---|---|---|
| **Personalized** | target fine-category ∈ user's high-freq history categories | continue a durable repeated interest |
| **Complementary** | target fine-category strongly predicted from recent purchases by the transition matrix (≥2× lift) | the **complementary / sequential follow-on** the recent purchase sets up (often cross-category) |
| **Trending** | target fine-category among the last-7-day top sellers | a recent hot product this user would buy |
| **Brand-loyalty** | target brand ∈ user's history brands | the next item from a trusted brand (often a new category under that brand) |

*Design note:* **Complementary** and **Brand-loyalty** replace a generic Exploratory intent here, both
e-commerce-native and both data-verified (category-transition ≈ 5× lift; brand recurrence ≈ 10%). This is the
clearest sign the framework *surfaces domain-specific intents* rather than imposing a fixed taxonomy.

#### Task 3: product search (Amazon ESCI), 3 intents, and they are not ours

**Why this is a third task, not a third catalog.** The two tasks above serve the intents of a *user*, mined by
*our* rules. Both facts invite objections: that decomposition works only because we invented the partition, and
that the whole approach presupposes a user history to read. Task 3 removes both. ESCI (Amazon Shopping Queries,
US split) ships **human annotations of the relation between a shopper's search query and a product**, and we take
those labels verbatim as the intent set; and it has no users at all, so the intents attach to a **query**. The
flagship Beauty finding (a cross-category follow-on) reappears here as `Complement`, now under a human-defined
ground truth and without any user modeling.

| Intent | Definition (**human annotation**, not our rule) | Retrieval target |
|---|---|---|
| **Exact** | product satisfies every specification in the query | the fully-specified direct match |
| **Substitute** | does not satisfy all specifications, but is a functional alternative | a different brand / size / model serving the same purpose |
| **Complement** | does not satisfy the query, but is used together with an exact item | the accessory, refill, part or companion product |

`Irrelevant`, ESCI's fourth label, is **not** an intent; those products stay in the catalog as negatives.

Three properties make this a genuine multi-intent setting rather than three separate tasks:

1. **The relations coexist for one and the same query.** We keep only queries carrying **all three** relations
   (10,201 queries: 7,479 train / 2,723 test), so the three intents are trained and evaluated on **identical
   queries**. A per-intent comparison is therefore not confounded by which queries each intent happens to appear on.
2. **They are severely imbalanced in volume** (≈11.4 Exact vs ≈2.9 Complement judgements per query). A single
   blended retrieval is structurally pulled toward the Exact region of the embedding space and dilutes Complement.
   That is exactly our thesis, and here it is testable against human labels.
3. **The input is radically underspecified, and that is the point.** ESCI has no users, no sessions and no history;
   the only context is the query string itself, averaging **3.5 words**. That underspecification *is* the reason
   several intents coexist: a three-word query genuinely admits an exact match, an alternative, and a companion
   item at once.

*Input.* The **search query alone**. We deliberately do not show the judged candidate pool: on MIND we are
candidate-aware because MIND impressions genuinely arrive with a candidate list, but on ESCI the judged pool *is*
the annotated label set, so showing it would hand the model the positives. ESCI therefore runs in the
Amazon-Beauty style, as full-catalog generative retrieval over 205,594 products. Each intent's system prompt
defines its relation and explicitly forbids collapsing into the neighbouring ones: the Complement prompt bans
describing the queried product or a substitute for it, and the Substitute prompt bans describing an accessory
(`src/esci_multi_intent_prompt.py`).

* * *

## 4. Experimental Setup

Each task keeps the retrieval protocol standard for its own literature, so results stay comparable to prior work
in that setting rather than to a protocol of our own choosing.

* **Task 1: news recommendation (MIND), primary.** Standard news-recommendation benchmark. **Candidate-pool** retrieval (~23
  candidates per impression), because on news logs full-corpus recall is dominated by exposure bias (items
  never shown count as misses, collapsing absolute recall). Two evaluation protocols are reported:
  **per-intent** (each (impression, intent) row scored against that intent's own target) and
  **official/A2** (union of all clicks as target over the full impression pool, 4-query max-pool); the latter
  is the apples-to-apples protocol for the single-vs-multi comparison.
* **Task 2: sequential product recommendation (Amazon Beauty), secondary.** The standard benchmark for this line
  (GPT4Rec/GLoSS/Rec-R1), enabling direct comparison. **Full-catalog** retrieval over ~44k products,
  leave-one-out, matching the field standard, so results are directly comparable to Rec-R1.
* **Task 3: product search (Amazon ESCI), human-labelled intents.** **Full-catalog** retrieval over
  **205,594** products, scored against that intent's human-labelled positives with the other relations' products
  as negatives. Unlike Tasks 1 and 2 this row has **many** positives per intent rather than one held-out target,
  and there is no user to condition on. Evaluation is 400 test queries × 3 intents, greedy decoding,
  NDCG@{10,50,100,500} and Recall@k. Because the intents are third-party labels, this is the task that tests
  intent *construction* rather than our intent construction.

Training scale is matched across the two full-catalog tasks: ESCI runs **400 GRPO steps × 48 rollouts** (16
queries × 3 intents) on 8×A100, 5 h 09 m at 51.6 s/step.

**Baselines** (all use the *same frozen retriever*, and all return the same final top-K, so comparison is at
equal result budget):

* **Concat-ctx**: no LLM; embed the raw input context directly as the query. The no-generation floor.
* **Raw search query** *(Task 3 only)*: no LLM; embed the shopper's own search string. Product search is the one
  task where the input is itself already a plausible query, so this is a **much stronger** floor than Concat-ctx is
  elsewhere, and on Exact it is close to the ceiling of what we achieve. It is listed separately for that reason.
* **Base (zero-shot)**: base Qwen3-4B, no training. Isolates the value of *training* from *decomposition*.
* **Base single-query**: base Qwen3-4B, one query folding all intents together (no decomposition).
* **Trained single-query**: the same GRPO recipe as ours but generating one query for all intents; this,
  against the multi-intent policy, is the comparison that isolates *decomposition* from *training* (§6.1).
  Matched to ours on batch size, optimizer steps **and query set**: where the multi-intent run spends its three
  slots per query on three per-intent descriptions, the ablation spends them on three rollouts of one blended
  description.
* **Sonnet (zero-shot)**: Claude Sonnet-4.6, the strong-prompting (Line-1) reference.
* **External**: Rec-R1 (Amazon Beauty NDCG@10, ESCI NDCG@100) and PNR-LLM (MIND), reported numbers. The ESCI
  comparison is the only place we quote @100; we report it because that is the cutoff Rec-R1 publishes, and we
  do not re-run our other ESCI baselines at @100.
* **Ours**: the RL-trained multi-intent policy (MIND main model = v7).

*Status of the trained single-query ablation.* It is now complete on all three tasks; the two product runs were
serialized onto the same 8 GPUs and finished after the first draft of this report. One caveat carries into §6.1:
on Amazon Beauty that policy **collapsed late in training**. Its validation score peaked at step 230 to 240
(`0.2825`) and then degraded to `0.0252` by step 400 as gradient norms rose from ~70 to 528, responses saturated
the 384-token budget, and the format reward fell from `0.977` to `0.109`; the step-400 policy emits degenerate
repetition and scores `0.0000`. We therefore read that arm at its **best validation step (240)**, which is the
comparison favorable to the baseline, and report the collapse rather than the terminal checkpoint. ESCI and MIND
both trained stably to step 400.

* * *

## 5. Main Results

### 5.1 Task 1: news recommendation, MIND (per-intent eval, NDCG@10)

| Model | Personalized | Exploratory | Trending | Zeitgeist | **MACRO** | nat-freq wtd |
|---|---|---|---|---|---|---|
| Concat-ctx (no generation) | 0.360 | 0.295 | 0.412 | 0.333 | 0.350 | n/a |
| Base single-query † | 0.379 | 0.319 | 0.434 | 0.396 | 0.382 | 0.406 |
| Trained single-query (GRPO, same recipe, step 400) † | 0.433 | 0.317 | 0.462 | 0.425 | 0.409 | 0.438 |
| Base (per-intent, zero-shot) | 0.422 | 0.347 | 0.459 | 0.378 | 0.401 | 0.430 |
| **Ours (v7)** | 0.404 | 0.417 | 0.486 | 0.443 | **0.438** | **0.455** |
| Sonnet (zero-shot) | 0.409 | 0.467 | 0.490 | 0.476 | **0.460** | 0.467 |
| PNR-LLM (external, Hierarchical LLM Prompting) | n/a | n/a | n/a | n/a | n/a | 0.4349 |

† Every row in this table is now scored under **one** protocol — the same 512-per-intent balanced sample (seed 42),
the same per-intent ground truth, the same `strict` parser — so all six columns are directly subtractable. The
single-query arms emit **one** query per impression; it is scored against **each** intent's own targets and
candidate pool, joined on `impression_id` (coverage 1.000 on all four intents, 1,951 unique impressions behind the
2,048 sampled rows). This replaces the earlier 2000-impression / union-target numbers (`0.387`, `0.397`), which
were not comparable to this table. Sources: `mind_single_query_perintent_base.md`,
`mind_single_query_perintent_trained.md`, via `scripts/eval_mind_single_query_per_intent.py`.

* **Ladder:** concat `0.350` < base `0.401` < ours `0.438` < Sonnet `0.460`. Query generation far exceeds the
  no-generation floor (+0.09); training beats the same-model base (+0.037).
* **Decomposition is worth `+0.029` MACRO on top of a fully-trained blended policy** (`0.409 → 0.438`), now
  readable directly off this table: trained-single vs trained-multi, same recipe, same reward, same protocol.
  §6.1's independent matched comparison gives `+0.034` on its own 600-impression sample, so the two agree.
* **The single-query arm trains fine — it just cannot cover more than one intent at a time.** GRPO lifts it
  `0.382 → 0.409` (+0.027), and on the *dominant* intent it ends up **ahead** of the decomposed policy
  (Personalized `0.433 vs 0.404`). Its blended query is essentially a good Personalized query. What it cannot do
  is Exploratory, where training moves it not at all (`0.319 → 0.317`) while decomposition reaches `0.417`. One
  query has to pick a lane; four queries do not.
* **Where the gain lands.** Against the per-intent base, training helps the *non-dominant* intents most
  (Exploratory `0.347 → 0.417`, Zeitgeist `0.378 → 0.443`) and slightly *hurts* the dominant one
  (Personalized `0.422 → 0.404`). That is the predicted signature of removing dilution rather than of a general
  quality lift — and the mirror image of what the blended policy does.
* **Version progression:** v5 `0.429` → v6 (global-rank reward) `0.433` → **v7 (sub-category + hist100) `0.438`**, the
  first to break `0.455` natural-weighted.
* **Open result:** Sonnet zero-shot **overtakes** us in this refined setting (`0.460 vs 0.438`). Finer targets
  + longer history favor the larger model; our 4B queries are verbose (56–73 words vs 33) and likely
  over-generate. (Under the earlier category + hist50 setting we were ≈ Sonnet.)

### 5.2 Task 2: sequential product recommendation, Amazon Beauty (full-catalog eval, NDCG@10 / @100)

| Model | Personalized | Complementary | Trending | Brand-loyalty | **MACRO N@10** | MACRO N@100 |
|---|---|---|---|---|---|---|
| Concat-ctx (no generation) | 0.017 | 0.002 | 0.004 | 0.027 | 0.012 | 0.026 |
| Base single-query | n/a | n/a | n/a | n/a | 0.011 | 0.020 |
| Trained single-query (GRPO, same recipe, best val step 240) | n/a | n/a | n/a | n/a | 0.012 | 0.019 |
| Base (per-intent) | 0.025 | 0.005 | 0.009 | 0.049 | 0.022 | 0.038 |
| Sonnet (zero-shot) | 0.033 | 0.020 | 0.008 | 0.069 | 0.032 | 0.056 |
| _Rec-R1 (external paper)_ | n/a | n/a | n/a | n/a | _0.0338_ | n/a |
| **Ours (trained)** | 0.032 | 0.030 | 0.015 | 0.079 | **0.039** | **0.060** |

* Low absolute values reflect task difficulty (locating a single target among 44k); read the relative gaps.
* **Ours `0.039` ≥ Sonnet `0.032`** and above Rec-R1's reported `0.0338`, so on this task the small trained
  policy is ahead of both the strong-prompting reference and the closest single-query RL system.
* **Complementary is where the margin comes from:** base `0.005 → ours 0.030` (6×), and it is the one intent
  where we beat Sonnet outright (`0.020`). Analysis in §6.2.
* **Brand-loyalty is the strongest intent in absolute terms (`0.079`)**: the framework surfaces a
  domain-specific intent that carries the most signal on this dataset.

### 5.3 Task 3: product search, Amazon ESCI (full-catalog eval on human-labelled intents, NDCG@10)

400 test queries × 3 intents, full 205,594-product catalog, greedy decoding. Per-intent NDCG is binary relevance
over **that intent's human-labelled positives**, with the other relations' products as negatives.

| Model | Exact | Substitute | Complement | **MACRO** |
|---|---|---|---|---|
| Raw search query (no generation) | 0.5272 | 0.1463 | 0.0859 | 0.2531 |
| Base, one query per intent (zero-shot) | 0.3978 | 0.1224 | 0.0965 | 0.2056 |
| Base, one blended query (zero-shot) | 0.3799 | 0.1279 | 0.0520 | 0.1866 |
| Trained single-query (GRPO, same recipe) | 0.4757 | 0.1333 | 0.0781 | 0.2290 |
| **Ours (trained, per-intent)** | **0.5287** | **0.1455** | **0.1188** | **0.2644** |

The trained policy is the best run on macro and on Complement, but the *shape* of the result matters more than the
macro number, and it is not the shape we expected:

| Intent | Raw query | Ours | Δ |
|---|---|---|---|
| Exact | 0.5272 | 0.5287 | +0.0015 (tie) |
| Substitute | 0.1463 | 0.1455 | −0.0008 (tie) |
| Complement | 0.0859 | **0.1188** | **+0.0329 (+38%)** |

* **All of the gain is Complement; Exact and Substitute are ties.** We state this plainly because the macro margin
  (+0.011 over the raw query) rides entirely on one intent, and a reviewer is entitled to read the other two
  columns as a draw. ESCI is *not* a clean sweep.
* **The strong floor is the raw query, and it is strong for a reason.** On Exact the shopper's own three words are
  already near-optimal (median best rank 1), so there is almost no headroom; zero-shot per-intent rewriting
  actively *destroys* 0.13 NDCG there (`0.5272 → 0.3978`). The trained policy recovers all of it. How it does so
  is the analysis in §6.2 and §6.4.
* **Substitute is a wash for a different reason than Exact, and it is a ceiling we cannot reach with one query
  string.** Exact ties because its ceiling is *high* and already met. Substitute ties at a *low* value because the
  metric asks for something a single bi-encoder query cannot express: rank the Substitutes above the Exacts. A
  diagnostic over the retriever itself (`esci_substitute_ceiling.md`, no generation involved) measures how the
  embedding space is arranged for these queries:

  | Measurement over the retriever's own ranking | Value |
  |---|---|
  | Median rank of Exact positives / Substitute positives | 17 / 46 |
  | Queries where the best Exact outranks the best Substitute | 0.84 |
  | Exact positives sitting above the *first* Substitute (mean) | 5.3 |
  | Share of judged top-10 items that are Exact | 0.77 |
  | Positives per query: Exact / Substitute / Complement | 11.9 / 7.0 / 2.8 |

  "Like X but not X" is a **set-level** constraint — it is defined by exclusion from another result set — and a
  single query vector has no way to state it. Any string close enough to retrieve good substitutes is closer still
  to the ~12 exact matches, which are more numerous and sit nearer the query. So the Substitute score is bounded
  from above by the retriever's geometry, not by the policy's query-writing: the trained policy, the zero-shot
  policy and the raw query all land within `0.024` of each other (`0.1455` / `0.1224` / `0.1463`). Lifting this
  column needs a mechanism outside a single query string — set-aware or diversified retrieval, or explicitly
  down-weighting the query's own exact matches — which we list as second-half work rather than a tuning issue.
  This limit is visible only because this task's intents are externally defined.
* **Identical RL on one blended query lands at `0.2290`, below the raw query.** That policy gets the same reward,
  the same 400 steps and the same query set; it improves over its zero-shot blended base (`0.1866 → 0.2290`) but
  still falls `0.035` short of the per-intent policy, and short of writing nothing at all. It also keeps writing
  70-word queries where the per-intent policy converged to 4 / 5 / 34 (§6.4), so with one retrieval to serve
  three relations it cannot afford the copying behavior that recovers Exact.

**Comparison against Rec-R1 at NDCG@100.** Rec-R1 reports ESCI product search at **NDCG@100 ≈ 0.3158**, so we
report our own @100 at the same cutoff. Our evaluation already computes NDCG@{10,50,100,500}, so this is a
read-off of the same run, not a second experiment:

| Model | Exact | Substitute | Complement | **MACRO** |
|---|---|---|---|---|
| _Rec-R1 (external paper, single query, not intent-decomposed)_ | n/a | n/a | n/a | _≈0.3158_ |
| **Ours (trained, per-intent)** | **0.6427** | **0.3038** | **0.2156** | **0.3874** |

Our macro over the three human-labelled relations is **0.3874**, about **+0.072** above Rec-R1's reported
number, and our Exact column alone is `0.6427`. Two caveats keep this honest: Rec-R1 optimizes and scores **one**
query against relevance in general rather than per relation, and its query subset and candidate pool are its own,
so this is an indicative reference point rather than a protocol-identical head-to-head. We report @100 only for
this external comparison; **@10 remains the primary cutoff** for every baseline inside our own tables.

**What Task 3 supports, stated conservatively:** *on human-annotated intents we did not design, intent
decomposition plus RL buys a large Complement gain at no cost on Exact or Substitute, and the policy learns per
intent whether to rewrite the query at all.*

* * *

## 6. Ablations and Analysis

### 6.1 Is decomposition necessary?

The question this ablation must answer is not "does the trained system beat a floor" but "does *splitting the
retrieval* do anything a single query cannot." That requires holding the base model, the reward, and the training
budget fixed and varying only the number of queries.

All three tasks now have this comparison under matched training. Every row below trains both arms with the same
reward, the same step count and the same query set, varying only the number of retrievals:

| Task | Trained single query | Trained per-intent (ours) | Δ | Also: untrained base pair |
|---|---|---|---|---|
| **1. MIND** (NDCG@10, 600 shared impressions, union target) | 0.388 | **0.422** | **+0.034** | n/a |
| **1. MIND** (MACRO NDCG@10, 512/intent per-intent protocol) | 0.409 | **0.438** | **+0.029** | 0.382 vs 0.401 |
| **2. Amazon Beauty** (MACRO NDCG@10) | 0.012 | **0.039** | **+0.027 (3.3×)** | 0.011 vs 0.022 |
| **3. ESCI** (MACRO NDCG@10) | 0.229 | **0.264** | **+0.035** | 0.187 vs 0.206 |

* **On MIND** both policies get identical RL under identical reward on identical impressions, and the multi-intent
  policy is `+0.034` NDCG@10 and `+0.037` AUC ahead (`mind_h1_trained_single_vs_v7.md`); re-scored under §5.1's
  per-intent protocol the same gap is `+0.029` MACRO, so it is not an artifact of either口径. The gap is not
  something more training would close, but the reason is sharper than "the single-query policy stays flat" — it
  does train (`0.382 → 0.409` MACRO, +0.027) and on the dominant intent it even **passes** the decomposed policy
  (Personalized `0.433 vs 0.404`). What it cannot do is serve a second intent: Exploratory is `0.319 → 0.317`,
  unmoved by training, against `0.417` for four queries. Extra gradient makes the blended query a better
  *Personalized* query, not a broader one.
* **On Amazon Beauty decomposition matters more, not less.** Single-query generation lands at `0.012` (best
  validation step; `0.011` untrained), which is level with the no-generation concat floor, so on this task writing
  one blended query is worth nothing at all, trained or not. Per-intent generation doubles the untrained base to
  `0.022` and reaches `0.039` trained. This is the sharpest form of the result: the entire value of generation here
  is contingent on decomposing it. The blended arm also **collapsed** after step 240 (§4), which is itself
  informative: one retrieval scored against four heterogeneous intents gives a reward signal that the policy could
  not stay on.
* **On ESCI the same pattern appears under human-defined intents,** and it concentrates exactly where the theory
  says it should. Trained, macro is `0.264` vs `0.229`; on the untrained base pair, Complement is `0.0965` vs
  `0.0520`, a factor of 1.9, because a blended query is pulled toward the volume-dominant Exact region of the
  embedding space. Dilution is measurable on labels we did not create. Note also that the blended trained policy
  (`0.229`) does not reach the no-generation raw query (`0.253`), while the per-intent one does.
* **Where the gains land, across tasks.** In all three cases the non-dominant intent gains most and the dominant
  intent gains least or slightly regresses (MIND Personalized `0.422 → 0.404` with training; ESCI Exact a tie).
  Decomposition is not a general quality boost; it is specifically the removal of dilution. MIND's per-intent
  single-vs-multi columns make the trade explicit: the blended policy wins Personalized (`0.433 vs 0.404`) and
  loses Exploratory by `0.100`. Decomposition trades a little of the dominant intent for the rest of them.
* **Honest gap.** The Beauty single-query arm is read at its best validation step rather than at step 400, because
  the step-400 policy is degenerate. That choice favors the baseline, so the reported `+0.027` is a lower bound on
  that task, but it does mean the two Beauty arms are not compared at equal optimizer steps.

### 6.2 What RL buys over prompting

Comparing our trained policy against the *same* base model zero-shot, and against a much larger zero-shot model,
separates "the prompt scaffolding is good" from "the policy learned something." The answer differs by intent, and
in two distinguishable ways.

**(a) A behavioral transition the base model cannot infer (Task 2).** Complementary goes base `0.005 → ours
0.030`, a 6× lift, and **beats Sonnet zero-shot** (`0.020`) despite roughly two orders of magnitude fewer
parameters. Complementary is cross-category by construction: nothing in the surface semantics of "liquid
foundation" says "setting powder." A zero-shot model, lacking the learned transition structure, defaults to more
of the same category. This is the clearest case where the trained capability is not reachable by prompting.

**(b) Knowing when *not* to act (Task 3).** On ESCI the learned behavior is the opposite of expansion. Mean
generated length collapses from 47 words zero-shot to **4 / 5 / 34** words (Exact / Substitute / Complement) at
convergence. On Exact and Substitute the policy reproduces the shopper's query nearly verbatim, recovering the
full 0.13 NDCG that zero-shot paraphrasing threw away; on Complement it expands into a description of a genuinely
different product, which is the one intent where it beats the raw query (+38%). **Nothing in the reward mentions
length**, so the restraint is learned rather than designed.

Taken together, what RL buys is not "better queries" in a generic sense but **per-intent policy selection over
the rewrite action, including the null action**.

**(c) Where prompting still wins (Task 1).** On refined-setting MIND, Sonnet zero-shot `0.460` edges ours
`0.438`. The learned-capability advantage is therefore domain-dependent, strongest exactly where the intent is
least inferable from surface text (complementary purchase) and weakest where the task reduces to fine-grained
semantic discrimination among near-identical candidates, which rewards raw model capacity. §6.4 argues the
mechanism is our own verbosity rather than capacity alone.

### 6.3 The reward: global-rank versus truncated NDCG

The reward design is what made full-catalog training run at all, and the evidence is of two kinds, one strong and
one weak. We separate them.

**Strong: the two terms separate cleanly at convergence, exactly as predicted.** On ESCI, final validation reward
is `0.666`, decomposing into a retrieval (NDCG) term of `0.415` and a global-rank term of `0.992`. A saturated
global-rank term with an unsaturated retrieval term is the signature of positives being lifted high in a 205k
catalog *without* reaching the top-10, and it matches the test recall curve directly (Complement R@500 `0.771`
vs R@10 `0.181`). In that regime truncated NDCG@10 is identically zero for most rollouts and supplies no
gradient at all, while global-rank still distinguishes rank 300 from rank 30,000. Training reward rose
`0.656 → 0.700` (steps 41 → 361) and parse rate reached `1.00` on all three intents.

**Weak: the "pure NDCG does not train" claim is a run-history observation, not a matched ablation.** Early
Amazon Beauty runs under a truncated-NDCG-only reward were flat, and adding the global-rank term is what took
per-intent Beauty from base `0.022` to `0.039`, but those runs differ in more than the reward term and we have
not yet run a controlled A/B with everything else held fixed. We report the term as **adopted and load-bearing on
this evidence**, and list the controlled reward ablation as second-half work (§8, item 7) rather than claiming it
now.

Scale check: the term is in use on two catalogs of very different size, 44k (Beauty) and 205,594 (ESCI), with the
same coefficients.

### 6.4 Query behavior: length, copying, and expansion

Query length turns out to be the most informative side-channel we have, and it points at a reward-design problem
rather than a capacity problem.

| Policy | Length behavior under training | Outcome |
|---|---|---|
| MIND single-query | 71 → 98 words; some generations exceed the 384-token budget | run-on, less discriminative |
| MIND multi-intent (ours) | 56–73 words vs Sonnet's 33 | verbose, and Sonnet leads on macro |
| ESCI single-query | stays at 70 words | cannot copy; `0.476` on Exact vs the raw query's `0.527` |
| ESCI per-intent (ours) | 47 → **4 / 5 / 34** words | Exact/Substitute recovered to the raw-query ceiling |
| Beauty single-query | 13 → 384 tokens (budget saturated) after step 240 | collapse; format reward `0.98 → 0.11` |

The difference is what the reward can distinguish. On ESCI the raw query is already near-optimal for Exact and
Substitute, so every added token is measurably punished and the policy learns to stop. That lever only exists when
the retrievals are separate: the ESCI blended policy faces one reward averaged over three relations, cannot copy
and expand at the same time, and so stays at 70 words and never recovers Exact. On MIND nothing in the reward
separates "wrote more" from "wrote the right thing," because a longer description keeps accumulating
weak-but-nonzero similarity to the target in a ~23-item pool, so content pile-up is free. **Length discipline is
learnable when the metric can see it**, which reframes the news verbosity limitation as a reward-design problem
and directly motivates §8 item 1. The Beauty blended collapse is the same failure taken to its end state: with a
reward it cannot satisfy, that policy walked into the token budget and stopped producing parseable output at all.

One measurement caveat this analysis produced: the MIND trained single-query policy first evaluated at `0.113`,
which was a parser artifact rather than a model failure. Its ~100-word queries sometimes run past the 384-token
budget, the JSON never closes, and the parser returns an empty string scored as zero. The eval now reports
`strict` (training's own parser) and `salvaged` side by side; every number in this document is the conservative
`strict` one.

### 6.5 Qualitative behavior

**MIND (v7, each a rank-1 hit):**
* **[personalized]** target *[lifestyle/royals] Stella McCartney Deleted a Meghan Markle Post* →
  `"Meghan Markle earns support from Camilla ... challenges in the royal family ..."` (locks onto the high-freq "royal family" sub-topic)
* **[exploratory]** target *[news/elections-2020] Rep. Tim Ryan endorses Biden* →
  `"political confrontation between Meghan McCain and Donald Trump Jr ... a shift toward political discourse ..."` (captures the session's turn to politics)
* **[trending]** target *[news/crime] Husband arrested 37 years after wife found dead with an ax* →
  `"A man is arrested 37 years after his wife was found dead ... gone viral with 508 clicks ..."` (trending × the reader's crime interest)
* **[zeitgeist]** target *[music/celebrity] John Legend Is PEOPLE's Sexiest Man Alive 2019* →
  `"John Legend named PEOPLE's Sexiest Man Alive 2019 ... amid a surge of high-profile celebrity news ..."` (burst event × interest)

**Amazon (trained, per intent):**
* **[personalized]** `"Foundation Palette with high-definition formula, stainless steel spatula, professional makeup brush set, brand Graftobian or Real Techniques"`
* **[complementary]** `"Shampoos | African Pride | Moisture Miracle Aloe & Coconut Water Pre-Shampoo"` (haircare sequential follow-on)
* **[trending]** `"Shampoos | Biolage | SmoothProof Leave-In Cream, Frizz-Controlling ..."`
* **[brand_loyalty]** `"Lotion with alpha-hydroxy acids and ceramides, for dry skin, brand AmLactin"` (locks onto the trusted brand)

**ESCI (trained, all three intents for the same query).** These show the learned rewrite/no-rewrite decision of
§6.2(b) directly: the policy is verbatim on two intents and inventive on the third:

```
search query: "table top bandsaw for metal"
  exact:      "Table top bandsaw for metal"                  <- copies the query
  substitute: "Table top bandsaw for metal"                  <- copies the query
  complement: "Table Top Bandsaw for Metal - Compatible with metal cutting tasks, this
               precision-cutting blade is ... Made of high-carbon steel with a 3/8-inch
               thickness and 100-tooth cutting edge ... Fits standard 1/4-inch to 3/8-inch
               bandsaw wheels ... Brand: MetalCut Pro."      <- writes a companion product

search query: "aqua vac 650"
  exact:      "Aqua Vac 650"
  substitute: "Aqua Vac 650"
  complement: "Aqua Vac 650 Compatible Replacement Filter Cartridge"

search query: "takagi propane tankless water heater"
  complement: "Takagi Propane Tankless Water Heater Companion Kit"
```

Full dumps in `reports/esci_step400_examples.md`.

#### Two worked contrasts against a single query

**Contrast 1: MIND, whom to trust on conflict.** A long-time sports reader who, that week (Nov 2019), also
clicked shooting coverage and impeachment hearings.

```
[PROFILE]  long-term: NFL, NBA, soccer (sports fan)
[SESSION]  this week: high-school shooting · impeachment hearing live · Veterans Day
[real target] a follow-up on the shooting (category: news, absent from history)
```

|	|Generated query (illustrative)	|Effect	|
|---	|---	|---	|
|**Single query** (Rec-R1-style)	|`"NFL highlights and NBA trade rumors"`	|Locked to historical taste; misses the breaking-news target.	|
|**Ours** (multi-intent)	|Personalized: `"NFL week 10 recap"` · Exploratory: `"in-depth political investigations"` · Trending: `"most-read stories today"` · **Zeitgeist: `"school shooting updates"`**	|The Zeitgeist query uses the burst signal + session to override the sports profile and hit the target.	|

**Contrast 2: Amazon Beauty, a learned cross-category follow-on.** A shopper who just bought a foundation and a
setting brush.

```
[PROFILE]  history: matte lipstick, liquid foundation, concealer (face makeup)
[SESSION]  recent: liquid foundation, setting brush
[real target] next purchase: a setting powder (complementary, completes the base-makeup routine)
```

|	|Generated query (illustrative)	|Effect	|
|---	|---	|---	|
|**Single query**	|`"matte lipstick and liquid foundation"`	|Repeats bought categories; cannot infer the routine's next step.	|
|**Ours** (multi-intent)	|Personalized: `"long-wear matte lipstick"` · **Complementary: `"loose setting powder for a long-wear foundation base"`** · Trending / Brand-loyalty: ...	|The Complementary query, a *learned* transition rather than a semantic near-neighbor, catches the follow-on. This is the intent zero-shot cannot produce (§6.2a, 6×).	|

* * *

## 7. Discussion and Limitations

**What the results support.** (1) Splitting one retrieval into one query per intent is worth more than any
prompting or scaling change we tried on the same base, and this now holds under matched training on all three
tasks (`+0.034` on MIND, `+0.027` on Beauty, `+0.035` on ESCI). On Amazon Beauty it is the difference between
generation being worthless and generation working at all.
(2) The gains are not diffuse; they land on the intents a single collapsed similarity structurally dilutes, and
the dominant intent sometimes regresses slightly. (3) At least one intent, complementary purchasing, is a
genuinely *learned* capability that a much larger zero-shot model does not reach. (4) The decomposition depends
neither on our own intent mining nor on having a user to model: with human relation labels attached to a bare
three-word query, dilution is still measurable and RL still adds a large Complement gain. (5) A dense global-rank
reward is what makes full-catalog RL run, on 44k and on 205k items with the same coefficients.

**Limitations.**
* **News, refined setting:** a much larger zero-shot model (Sonnet) edges our 4B policy (`0.460 vs 0.438`).
  Our trained queries are ~2× longer and less precise, and training appears to teach content pile-up rather than
  the crisp discriminative phrasing fine-grained news needs.
* **On ESCI the win is one intent wide.** Macro `0.2644` vs the raw query's `0.2531` is a +0.011 margin carried
  entirely by Complement; Exact (+0.0015) and Substitute (−0.0008) are ties, and for two different reasons.
  On Exact the shopper's own words are already near-optimal, so decomposition has nothing to add. On Substitute
  the tie is a **retriever** ceiling rather than a policy one (§5.3): ranking substitutes above exact matches is a
  set-level constraint no single query vector can express, so all three systems land within `0.024` of each other
  and no amount of query-writing skill would separate them. Either way the honest form of the Task 3 claim is the
  narrow one in §5.3, not a sweep. Absolute Complement NDCG@10 also remains low (`0.119`): a 205k catalog with
  ≈2.9 positives per query is hard, and R@500 `0.771` says the ranking is far better than the top-10 cut suggests.
* **The single-query baselines are *fair* but not *maximally tuned*, and one of them collapsed.** MIND's writes
  run-on queries (66 → 96 words between steps 200 and 400); Beauty's degenerated after step 240 and is therefore
  read at its best validation step, so those two arms are not compared at equal optimizer steps. A length or
  repetition penalty is the obvious fix and should be applied before either is presented as tuned. We report the
  collapse rather than the terminal `0.0000`, but a reviewer could fairly ask for a re-run with that penalty in
  place.
* **The reward ablation is not controlled** (§6.3). We can show the two terms behave as designed at convergence;
  we cannot yet show a matched A/B against truncated NDCG alone.
* **Personalized is an information bottleneck.** Which of a reader's several stable sub-topics activates *this*
  turn is under-determined by the input; the sub-category refinement helped (competition 8.9→2.8) but the
  intent still trails.
* **Profile-versus-session trust is not yet isolated.** The mechanism is present in every intent's prompt, but
  the clean bucketed ablation that would attribute causal credit to it has not been run.
* **Absolute recall is low on full-catalog Amazon Beauty**: inherent to 44k single-target retrieval; we report
  relative gaps, consistent with the field.
* **Joint generation is unablated.** Per-intent generation is a design choice, and redundancy between the
  generated queries is currently unmeasured.

* * *

## 8. Second-Half Plan

1. **Query concision**: length penalty or a distilled concise-style warm start, targeting the news gap
   (working assumption: verbosity, not capacity, is the main cause of Sonnet's edge). The ESCI length contrast in
   §6.4 says to attack this through the reward first.
2. **Personalized disambiguation**: retrieval-style history *selection* (feed the k history items most
   relevant to the current session, not all 100), inspired by memory-bank retrieval, to resolve "which stable
   interest is active now."
3. **The −session bucketed ablation** (continuation / session-shift / cold-start) to give the profile-versus-session
   trust mechanism causal evidence.
4. **Joint vs per-intent generation** ablation, which also measures redundancy between the generated queries.
5. **Re-run the Amazon Beauty single-query arm with a length or repetition penalty**, so that the one collapsed
   baseline can be compared at step 400 like the other two rather than at its best validation step (§6.1). The
   trained-vs-trained ablation itself is now closed on all three tasks.
6. **Push the search task's Complement further, and explain it.** Complement is the one intent where decomposition
   demonstrably pays on human labels, and it is far from saturated (`0.119` at k=10 vs R@500 `0.771`). Two
   concrete steps: a per-query breakdown of *which* complement queries win, to say something sharper than "it
   writes a companion product," and attacking the Substitute ceiling diagnosed in §5.3. That ceiling is a property
   of the retriever, not of the policy — 84% of the time the best Exact outranks the best Substitute — so a better
   query string cannot fix it. The candidate mechanisms are all outside a single query: score Substitute
   *relative* to the Exact ranking rather than in isolation, down-weight the query's own exact matches at retrieval
   time, or let the intent emit a set-aware/diversified retrieval instead of one vector.
7. **Controlled reward ablation**: same data, same steps, same policy, reward `0.6·NDCG@k + 0.4·global_rank`
   versus `NDCG@k` alone, on Amazon Beauty, to replace the run-history evidence in §6.3 with a matched
   comparison.

* * *

## Appendix: Full System Prompts

The intent set is task-specific, so the prompts are grouped by task: Task 1's 4 news intents, Task 2's 4
e-commerce intents, and Task 3's 3 human-labelled relations. Each prompt is `[system] + [user]`; the user side fills
in the intent objective + history / session / context / candidates (for Task 3, only the search query). Sources:
`src/mind_candidate_aware_intent_prompt.py`, `src/amazon_multi_intent_prompt.py`,
`src/esci_multi_intent_prompt.py`.

### Task 1: news recommendation (MIND), 4 intents

**Personalized** (sub-category version):
```
You generate an internal retrieval description for personalized news recommendation.

The reader has several stable, long-standing interests shown by their LONG-TERM CLICK HISTORY. Each interest is a
SPECIFIC fine-grained sub-topic they return to again and again — for example not just "sports" but "NFL football",
not just "lifestyle" but "royal family news". They act on only one of those recurring sub-topics this turn — the one
their CURRENT SESSION (most recent clicks) is currently on. Identify that single active fine-grained sub-topic, then
find the one candidate story that continues exactly that sub-topic. Read the long-term history for the precise
sub-topics the reader repeatedly consumes, and use the current session to decide which of them is active now — not a
broad category, not what is merely popular or new right now.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Exploratory**:
```
You generate an internal retrieval description for exploratory news recommendation.

The reader is starting a NEW interest in this session that is NOT one of their long-term staples. Look at the
CURRENT SESSION (their most recent clicks) to see the fresh direction they have just turned toward, and find the one
candidate story that continues that emerging direction. Follow the session, not the long-term history — the target
lies outside their stable interests, so do not fall back on their usual topics.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Trending**:
```
You generate an internal retrieval description for trending news recommendation.

The reader is likely to click a story that is broadly popular right now — but only the popular story that fits
their own interests. Use the TRENDING CONTEXT (the widely-read topics of the moment) to find which stories are
popular, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick the one popular story this reader
would click. Popularity narrows the field; the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Zeitgeist**:
```
You generate an internal retrieval description for zeitgeist news recommendation.

The reader is likely to click a story about an event or entity that is rapidly breaking right now — the breaking
story that fits their own interests. Use the ZEITGEIST CONTEXT (the entities and events surging in the last few
hours) to find which developments are breaking, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick
the one breaking story this reader would click. This is about newness and momentum (not mere broad popularity, that
is trending); the burst signal narrows the field and the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

### Task 2: sequential product recommendation (Amazon Beauty), 4 intents

**Personalized**:
```
You generate an internal product-retrieval description for personalized sequential recommendation.

The shopper has one or more durable, repeatedly-purchased interests visible in their PURCHASE HISTORY (the fine
product categories they return to). Identify the strongest recurring category interest and describe the specific
next product that continues it — the kind of item this shopper reliably buys again in that category. Ground it in
the brands, attributes, and product types already present in their history.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Complementary**:
```
You generate an internal product-retrieval description for complementary next-purchase recommendation.

The shopper's MOST RECENT purchases lead naturally to a follow-on product — often in a DIFFERENT category that
completes a routine or use case (e.g. after a hair dryer, a heat-protectant or styling product; after a foundation,
a setting powder or brush). Look at the RECENT PURCHASES and describe the single most likely complementary next
product they set up. Favor the cross-category follow-on the recent items imply, not a repeat of a long-standing habit.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Trending**:
```
You generate an internal product-retrieval description for trending-product recommendation.

The shopper is likely to buy a product that is broadly popular right now — but the popular product that fits their
own interests. Use the TRENDING CONTEXT (product types selling heavily in the recent window) to see what is hot,
then use the PURCHASE HISTORY to pick the trending product this shopper would actually buy. Popularity narrows the
field; the shopper's tastes choose within it.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Brand-loyalty**:
```
You generate an internal product-retrieval description for brand-loyal recommendation.

The shopper trusts specific brands they have bought before (see PURCHASE HISTORY). They are likely to buy again from
one of those trusted brands — sometimes the same category, often a NEW category under that same brand. Identify the
brand the shopper is most committed to and describe the specific product from that brand they would buy next, naming
the brand and the product type concretely.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

### Task 3: product search (Amazon ESCI), 3 human-labelled intents

Unlike the two tasks above, these three prompts must keep *adjacent* relations apart rather than pick out a
behavioral signal, so each one explicitly forbids collapsing into its neighbours. All three share the retriever
tail below. The only input is the search query.

**Exact**:
```
You generate an internal product-retrieval description for the EXACT intent of a shopping search query.

An exact product satisfies EVERY specification stated or clearly implied by the query: the product type, and each
qualifier the shopper attached to it (brand, model or compatibility, size or quantity, color, material, flavor,
capacity, intended user, form factor). Describe the listing that a shopper would consider a direct, fully-specified
match. Keep every constraint in the query and do not relax any of them, do not broaden to a related product type,
and do not add specifications the query does not support.

[shared retriever tail]
```

**Substitute**:
```
You generate an internal product-retrieval description for the SUBSTITUTE intent of a shopping search query.

A substitute product does NOT satisfy every specification of the query, yet the shopper could still use it for the
same purpose — it is a functional alternative. Typical substitutions relax exactly one or two of the query's
qualifiers while preserving the underlying need: a different brand of the same item, a different size, count,
capacity, color, flavor, or material, a different model or generation, or an adjacent product type that serves the
same function. Describe one concrete alternative listing of this kind. Keep the shopper's purpose intact and state
which specification is different, but do not describe an accessory or add-on product, and do not describe the exact
match itself.

[shared retriever tail]
```

**Complement**:
```
You generate an internal product-retrieval description for the COMPLEMENT intent of a shopping search query.

A complement product does NOT fulfill the query at all, but is used TOGETHER WITH the product the query asks for:
an accessory, refill, consumable, replacement part, protective case, mount or bracket, cable or adapter, cleaning or
maintenance item, or a companion product the same task requires (for example, for a printer: ink cartridges and
paper; for a bicycle: a helmet, pump, or lock; for a hair dryer: a heat-protectant spray or diffuser attachment).
Decide the single most likely companion item for this query and describe that listing, keeping it compatible with
the product and brand the query implies. Do not describe the queried product itself and do not describe a
substitute for it — the item you describe must be a different product that is bought alongside it.

[shared retriever tail]
```

**Shared retriever tail** (appended to all three):
```
A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product listing itself — its category, product type, attributes, materials/ingredients,
size/quantity, compatibility, and brand where the query implies one. Write it the way a product listing reads, not
as a comment about the query or the shopper. Do not output product ids, rankings, or reasoning. Return only one
valid JSON object inside <answer> tags.
```

* * *
Source reports: `ESCI_DESIGN.md`, `ESCI_FIRST_RESULTS.md`, `esci_baseline_raw.md`,
`esci_baseline_base_per_intent.md`, `esci_baseline_base_single.md`, `esci_ours_step400.md`,
`esci_step400_examples.md`, `MIND_H1_SINGLE_QUERY.md`, `mind_h1_trained_single_vs_v7.md`,
`WEEKLY_REPORT_en.md`, `RESULTS_multi_intent.md`, `testset_v7_step400.md`,
`testset_sonnet_v7.md`, `mind_base_perintent_v7.md`, `mind_base_singlequery.md`,
`amazon_multi_intent_step400.md`, `amazon_base_qwen.md`, `amazon_base_singlequery.md`, `amazon_sonnet.md`,
`*_concat_baseline.md`, `mind_v5_main_model_spec.md`.
