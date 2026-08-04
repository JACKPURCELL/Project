# Intent-Q: Reinforced Query Generation for Decomposed Multi-Intent Recommendation

**Author:** JC Liang  
**Manager:** Pritom Akash  
**Mentors:** Phanideep Gampa, Xiaoyu Lu  
**Project collaborators:** Preetam Dammu, Sheikh Sarwar, Duanshun Li

## Abstract

Retrieval-based recommendation increasingly uses a language model to turn user context—interaction history,
the current session, and external signals—into a natural-language query. A frozen retriever then uses that query
to rank the item catalog. Existing prompting, supervised fine-tuning, reinforcement-learning, and multi-interest
methods improve the representation, but they usually still resolve the request through a single retrieval path.
When several valid needs coexist, one query creates **structural dilution**: dominant history terms pull the
ranking toward familiar near-neighbors, while exploratory, complementary, or fast-moving intents disappear in
the same similarity space.

We propose **Intent-Q**, which generates **one query per intent and retrieves each query independently**. A
single Qwen3-4B policy shares parameters across intents, but each intent receives a separate forward pass, a
separate catalog ranking, and its own retrieval reward. The retriever, Qwen3-Embedding-4B, is frozen throughout;
only the query policy is updated with GRPO. Because no target query exists to imitate, training uses the ranking
of observed target items directly, without a reward model or human preference labels. For full-catalog training,
we combine truncated NDCG with a continuous **global-rank** term. Global rank supplies signal when the target is
beyond the NDCG cutoff, while NDCG continues to refine the head of the list after global rank has nearly
saturated.

We instantiate the same framework on three tasks with domain-specific intent sets: Amazon Beauty next-purchase
recommendation, MIND impression-based news recommendation, and Amazon ESCI product search. The first two intent
sets are constructed offline from behavioral logs; ESCI uses Amazon's human relevance labels directly. No
behavior-intent annotation is needed at inference. Against a trained single-query policy with the same base model
and GRPO recipe, per-intent retrieval improves MACRO NDCG@10 by **+0.027 on Beauty**, **+0.029 on MIND**, and
**+0.035 on ESCI**. The gains concentrate on the intents most likely to be diluted: Complementary in Beauty,
Exploratory in MIND, and Complement in ESCI. RL learns different query actions for different intents: follow the
current session, infer a cross-category next step, anchor to a trusted brand, preserve an already optimal search
query, or expand it only when a companion product must be described.

> **Mid-term status.** The complete system and matched trained single-query ablation have been run on all three
> tasks. The reward comparison against pure NDCG is not yet a controlled A/B experiment; current evidence comes
> from reward behavior and prior run history. The Amazon Beauty single-query run also collapses after its best
> validation checkpoint, so that baseline is reported at step 240 rather than at step 400.

---

## 1. Problem Definition

The project studies **query generation for retrieval-based recommendation**. The input is a context `c`:

- on recommendation tasks, `c` contains observed interaction history, the current session, and task-specific
  signals such as recent global popularity;
- on product search, `c` is the shopper's search query alone.

The model produces natural-language retrieval text rather than an item ID or a final ranked list. A frozen dense
retriever embeds that text, scores a candidate pool or full catalog, and returns a ranking. Training treats the
recorded click, purchase, or human-labelled relevant product as ground truth. The objective is therefore direct:
**generate a query that moves the relevant item higher in the retriever's ranking.**

The conventional formulation generates one query:

```text
q = π(c)
```

and ranks the catalog once. This formulation assumes that one similarity representation can serve every valid
need active in the context. Our central claim is that this assumption fails when the needs point toward different
regions of the catalog.

---

## 2. Related Work and the Missing Retrieval Architecture

Work on language-based user representation and recommendation falls into four nearby lines.

1. **Prompting without training.** [LLM-REC](https://arxiv.org/abs/2307.15780) and
   [ONCE](https://arxiv.org/abs/2305.06566) use language models to expand item descriptions or summarize user
   history into a profile. They can generate richer text, but the output is not optimized for whether it
   actually retrieves the desired item.
2. **Supervised fine-tuning.** [GenUP](https://arxiv.org/abs/2410.20643) learns to imitate target profiles or
   descriptions. SFT improves output consistency, but it requires target text and does not directly optimize the
   downstream ranking. In our setting, the supervision is behavior over items; there is no gold query to imitate.
3. **Retrieval-grounded RL or preference alignment.** [GPT4Rec](https://arxiv.org/abs/2304.03879),
   [GLoSS](https://arxiv.org/abs/2506.01910), [Rec-R1](https://arxiv.org/abs/2503.24289),
   [LangPTune](https://arxiv.org/abs/2410.18870), and [LettinGo](https://arxiv.org/abs/2506.18309) use
   recommendation or retrieval quality as feedback. This line is closest to Intent-Q, but it still usually
   generates one query or profile for one retrieval.
4. **Multi-interest representation.** [kNN-Embed](https://arxiv.org/abs/2205.06205) and
   [GPR4DUR](https://arxiv.org/abs/2310.20091) represent several interests through latent vectors. These vectors
   are useful for modeling recurring tastes, but they are typically not **explicit, interpretable retrieval
   intents tailored to the user's current needs**, and they remain largely bounded by what appears in history.

The shared blind spot is architectural: these approaches improve prompting, supervision, feedback, or
representation, but ultimately compress demand into one retrieval path. Intent-Q changes that final step.

Two external results provide reference points in our experiments. Rec-R1 reports approximately `0.0338`
NDCG@10 on Amazon Beauty and `0.3158` NDCG@100 on ESCI; PNR-LLM reports `0.4349` on its MIND protocol. These are
informative comparisons, but they are not protocol-identical head-to-head evaluations.

---

## 3. Motivation: Why One Query Is Not Enough

### 3.1 Structural dilution

A single query may mention several needs, but the retriever still embeds it into one point and produces one
ranking. Three failures follow.

1. **Dilution.** Dominant history terms pull retrieval toward familiar near-neighbors. Weaker needs disappear in
   the collapsed query.
2. **No trust decision.** When long-term preference conflicts with the current session—or when history is
   missing—one representation cannot explicitly express which signal should control this request.
3. **Intents are not reducible.** A new direction is not merely continuation plus noise, and a breaking event
   may not be inferable from history at all. Different intents require different evidence and can point to
   different catalog regions.

Amazon Beauty provides a concrete example. The same shopper context can support four valid next-purchase needs:

- **Personalized:** continue a durable category interest from purchase history;
- **Complementary:** follow recent purchases with a cross-category companion;
- **Trending:** select a recently popular product that fits the shopper;
- **Brand-loyalty:** stay with a trusted brand, potentially in a new category.

These are not four phrasings of the same request. A query about familiar foundations and lipsticks will retrieve
semantic neighbors of those products, but it may not reach a setting powder implied by the current routine, a hot
new product type, or a different product from a trusted brand.

**Our solution is to generate one query per intent, then retrieve each query independently—separating the
retrievals, not just the wording.**

### 3.2 Three challenges created by decomposition

Decomposition solves dilution but introduces three training problems that determine our architecture, data
construction, and reward.

1. **Preserve intent independence.** One policy must produce distinct queries without collapsing them back into
   one shared inference. We use separate forward passes and separate catalog rankings for each intent while
   sharing policy weights.
2. **Learn from partial feedback.** One observed click or purchase can activate only one intent reward. The other
   intent lanes have no target for that row. We therefore construct balanced intent-specific training rows.
3. **Bootstrap full-catalog learning.** In a catalog with tens or hundreds of thousands of items, the target is
   often outside the top-k cutoff. Truncated NDCG then returns zero for many qualitatively different rankings. We
   add a dense global-rank signal that remains informative across the full catalog.

---

## 4. Intent-Q

### 4.1 Setup and independent retrieval

Let `I = {i₁, …, iₘ}` be the task's intent set, `X` a catalog of `N` items, and `E` a frozen text encoder.
Intent-Q generates

```text
qⱼ = π(c, iⱼ),    j = 1, …, m
```

and independently ranks the catalog for each intent:

```text
rankⱼ(X) = sortₓ sim(E(qⱼ), E(x)).
```

The policy parameters are shared, but **shared weights do not mean shared inference**. Each intent receives:

```text
one forward pass → one generated query → one retrieval → one ranked list → one reward
```

The task-specific intent set is a parameter of the method rather than a fixed universal taxonomy. Beauty and
MIND each use four behavioral intents; ESCI uses three human-defined query-product relations. The same policy
interface supports all three.

### 4.2 Offline intent construction and online inference

For Amazon Beauty and MIND, intent labels are constructed **offline** from observed behavior. The procedure is:

1. use a task signal—global popularity, entity burst, category transition, or session shift—to propose a group
   of candidate behaviors;
2. use user history and the current session to classify the actual click or purchase;
3. check whether the candidate intent has adequate support, a meaningful independent signal, and a clear
   interpretation; revise or replace weak categories;
4. construct a training row `(context, intent label, target item)` under strict no-future-leakage.

At online inference, the future click or purchase is unknown and **no behavior-intent annotation is required**.
The system simply executes all intent-specific retrievals. The offline label exists only to route the correct
reward during training.

The final intent distributions are:

| MIND intent | Share |
|---|---:|
| Personalized | 35.8% |
| Exploratory | 20.1% |
| Trending | 32.5% |
| Zeitgeist | 11.6% |

| Amazon Beauty intent | Share |
|---|---:|
| Personalized | 18.9% |
| Complementary | 29.6% |
| Trending | 36.7% |
| Brand-loyalty | 14.8% |

| Amazon ESCI relation | Share of human judgements |
|---|---:|
| Exact | 76.1% |
| Substitute | 21.6% |
| Complement | 2.3% |

The distributions show why balancing matters: one behavioral event contributes one active intent reward, and
frequent intents would otherwise dominate policy updates. They also show why the taxonomy must be
domain-specific. News has a Zeitgeist intent with no direct e-commerce counterpart. Generic product exploration
was weak and semantically unclear on Beauty, so it was replaced by Complementary and Brand-loyalty, two
e-commerce-native intents supported by independent signals. ESCI skips behavioral mining entirely and uses the
annotated relation type.

### 4.3 Policy and GRPO training

- **Query policy:** Qwen3-4B-Instruct.
- **Retriever:** Qwen3-Embedding-4B, frozen throughout training and evaluation.
- **Optimization:** GRPO using scalar retrieval rewards.
- **Supervision:** observed clicked, purchased, or human-labelled relevant items; no target query, reward model,
  or human preference labels.

RL is necessary because the desired output text is latent. We know which item should rank highly, but not which
query wording should produce that ranking. SFT could imitate a written query if one existed; GRPO instead assigns
credit through the fixed retriever from the ranking back to the generated text. Freezing the encoder is also
important for interpretation: improvements are attributable to the query policy rather than to a co-adapted
retriever.

For a training row assigned to intent `iⱼ`, the ranking for that intent is scored and its reward is retained. The
other intent rewards are unused for that row because the behavior provides no ground-truth target for them. Thus,
one observed behavior produces one policy update, and the dataset must balance intent-specific rows.

### 4.4 Dense retrieval reward

For a single target at rank `r` among `N` items, we define

```text
global_rank = 1 − (r − 1) / (N − 1).
```

This is the fraction of the catalog ranked below the target: `1` at rank 1 and `0` at the last position. The full
rewards are:

```text
MIND:   R = 0.6·NDCG@10  + 0.4·global_rank + 0.01·format
Beauty: R = 0.6·NDCG@500 + 0.4·global_rank + 0.02·format
ESCI:   R = 0.6·NDCG@500 + 0.4·global_rank + 0.02·format
```

The two ranking terms serve different regimes:

- **Target beyond the cutoff.** Pure NDCG@500 gives the same zero reward at rank 501 and rank 30,000. Global
  rank still distinguishes the two, so the policy receives an initial direction over the full catalog.
- **Target near the top.** Global rank becomes nearly saturated because moving from rank 100 to rank 10 is small
  relative to a 205k-item catalog. NDCG remains sensitive to top positions and continues refining the ranking.

For ESCI's multi-positive rows, NDCG is normalized by the ideal DCG for the relation's positive count and global
rank is averaged over positives. Products with the same search query but a different relation remain in the
catalog as hard negatives. This prevents all three intent-specific queries from collapsing onto Exact.

---

## 5. Task 1: Amazon Beauty Next-Purchase Recommendation

### 5.1 Task definition

**Input:** the shopper's observed purchase sequence before time `t`.  
**Ground truth:** the held-out next purchase.  
**Retrieval setting:** leave-one-out evaluation against the full catalog of approximately 43,982 products.

The benchmark asks the system to rank one held-out item above the full product catalog. The intent does not form
part of the benchmark input; it is assigned offline only when building training and per-intent evaluation rows.

### 5.2 Intent design and preprocessing

| Intent | Offline labeling signal | Retrieval objective |
|---|---|---|
| Personalized | target fine category repeatedly appears in purchase history | continue a durable product interest |
| Complementary | recent purchases predict the target category with at least 2× transition lift | retrieve a cross-category follow-on |
| Trending | target fine category is among recent top sellers | retrieve the hot product that fits the shopper |
| Brand-loyalty | target brand occurs in purchase history | retrieve the next item from a trusted brand |

Complementary and Brand-loyalty replace generic Exploratory because they have clearer product semantics and
independent behavioral evidence. At inference, no next-purchase label or intent annotation is available; the
system runs all four intent retrievals from the observed history and current context.

### 5.3 Results

| Model | Personalized | Complementary | Trending | Brand-loyalty | **MACRO N@10** | MACRO N@100 |
|---|---:|---:|---:|---:|---:|---:|
| Concat-ctx (no generation) | 0.017 | 0.002 | 0.004 | 0.027 | 0.012 | 0.026 |
| Base single-query | n/a | n/a | n/a | n/a | 0.011 | 0.020 |
| Trained single-query (GRPO, best validation step 240) | n/a | n/a | n/a | n/a | 0.012 | 0.019 |
| Base, per-intent (zero-shot) | 0.025 | 0.005 | 0.009 | 0.049 | 0.022 | 0.038 |
| Sonnet (zero-shot) | 0.033 | 0.020 | 0.008 | 0.069 | 0.032 | 0.056 |
| *Rec-R1 (external)* | n/a | n/a | n/a | n/a | *0.0338* | n/a |
| **Ours (trained, per-intent)** | **0.032** | **0.030** | **0.015** | **0.079** | **0.039** | **0.060** |

The full-catalog values are low because each row contains one positive among roughly 44k products; relative gaps
are therefore more informative than absolute NDCG.

- Decomposition is necessary: trained per-intent retrieval reaches `0.039`, compared with `0.012` for trained
  single-query retrieval, a gain of `+0.027` or `3.3×`.
- Complementary supplies the clearest learned capability. It improves from `0.005` with zero-shot per-intent
  prompting to `0.030` after training, a `6×` gain, and exceeds Sonnet's `0.020`.
- Brand-loyalty is the strongest absolute intent at `0.079`, showing that the domain-specific taxonomy exposes a
  useful signal that a generic exploration category would miss.
- The trained policy reaches `0.039`, above Sonnet (`0.032`) and Rec-R1's reported single-query result
  (`0.0338`).

The late Beauty single-query checkpoint is degenerate, with responses growing to the token budget and format
validity collapsing. We therefore report its best validation checkpoint at step 240. This choice favors the
baseline but means the two Beauty arms are not read at equal optimizer steps.

---

## 6. Task 2: MIND News Recommendation

### 6.1 Task definition

**Input:** reader click history plus the current impression and its candidate articles.  
**Ground truth:** the clicked article or articles inside that impression.  
**Retrieval setting:** candidate-pool ranking, approximately 23 articles per impression.

An impression is one exposure event: a set of articles shown together, with clicks recorded inside that pool.
Shown but unclicked articles are negatives. Unexposed news is not treated as negative because the user never had
an opportunity to click it. As with Beauty, intent labels are created offline for training; they are not required
when the model serves a new impression.

### 6.2 Intent design and preprocessing

| Intent | Offline labeling signal | Retrieval objective |
|---|---|---|
| Personalized | target sub-category appears at least 3× in history | continue the active fine-grained staple |
| Exploratory | target category is outside history top-5 but appears in the current session | follow the session's new direction |
| Trending | target is in the top 5% of globally clicked items in the prior hour | choose the popular story this reader would click |
| Zeitgeist | target is under 24 hours old and its entity burst is at least 3× in the prior six hours | choose the breaking story for this reader |

Personalized uses sub-category rather than broad category labels, reducing same-class candidate competition from
`8.9` to `2.8` articles per pool. The model receives up to 100 history items. Trending and Zeitgeist both use
external time-varying signals, but they answer different questions: Trending tracks persistent popularity,
whereas Zeitgeist tracks sudden event or entity bursts.

### 6.3 Results

All rows below use one protocol: 512 examples per intent, seed 42, per-intent ground truth, and the strict parser.
The single-query arms emit one query per impression and that query is scored against each intent's own targets.

| Model | Personalized | Exploratory | Trending | Zeitgeist | **MACRO** | Nat.-freq wtd. |
|---|---:|---:|---:|---:|---:|---:|
| Concat-ctx (no generation) | 0.360 | 0.295 | 0.412 | 0.333 | 0.350 | n/a |
| Base single-query | 0.379 | 0.319 | 0.434 | 0.396 | 0.382 | 0.406 |
| Trained single-query | 0.433 | 0.317 | 0.462 | 0.425 | 0.409 | 0.438 |
| Base, per-intent (zero-shot) | 0.422 | 0.347 | 0.459 | 0.378 | 0.401 | 0.430 |
| **Ours (v7)** | **0.404** | **0.417** | **0.486** | **0.443** | **0.438** | **0.455** |
| Sonnet (zero-shot) | 0.409 | 0.467 | 0.490 | 0.476 | 0.460 | 0.467 |
| *PNR-LLM (external)* | n/a | n/a | n/a | n/a | n/a | *0.4349* |

- The trained single-query policy improves over its base (`0.382 → 0.409`), so the baseline is capable of
  learning. However, it mainly becomes a better Personalized query: Personalized reaches `0.433`, while
  Exploratory remains essentially unchanged (`0.319 → 0.317`).
- Per-intent retrieval reaches `0.438`, `+0.029` above the matched trained single-query policy. The largest gap is
  Exploratory (`0.417` versus `0.317`), the intent most likely to conflict with established history.
- Relative to the zero-shot per-intent base, the trained policy improves Trending from `0.459` to `0.486`
  (`+0.027`) and Zeitgeist from `0.378` to `0.443` (`+0.065`). RL therefore learns to use both sustained
  popularity and sudden-news signals more effectively.
- Sonnet remains ahead on the refined setting (`0.460` versus `0.438`). The current 4B policy often produces
  longer, less discriminative queries, motivating better profile construction and reward guidance rather than a
  claim that training dominates scale in every domain.

---

## 7. Task 3: Amazon ESCI Product Search

### 7.1 Task definition

**Input:** one search query, averaging approximately 3.5 words. There is no user, session, or history.  
**Ground truth:** Amazon's human labels on query-product pairs: Exact, Substitute, Complement, or Irrelevant.  
**Retrieval setting:** full-catalog ranking over 205,594 products.

The intent labels are dataset annotations, not model inputs. We keep queries carrying all three relevant
relations, so Exact, Substitute, and Complement coexist for the same query. `Irrelevant` is not an intent and
remains negative. For evaluation, a relation's positives are the products with that relation; products under the
other two relations remain hard negatives.

### 7.2 Intent design

Unlike Beauty and MIND, ESCI does not use our behavioral rules.

| Intent | Human-labelled meaning | Retrieval objective |
|---|---|---|
| Exact | product satisfies every query specification | retrieve the fully specified direct match |
| Substitute | product relaxes a specification but serves the same function | retrieve a different brand, size, or model |
| Complement | product does not fulfill the query but is used with the exact item | retrieve an accessory, refill, part, or companion |

There are 10,201 queries with all three relations. The extreme label imbalance—Exact is 76.1% of judgments and
Complement only 2.3%—makes this a direct test of dilution under a third party's intent definition. It also removes
the user-modeling assumption: the same architecture must decompose the meanings latent in a short query alone.

### 7.3 Results at NDCG@10

The evaluation uses 400 test queries × 3 intents, greedy decoding, and the full catalog.

| Model | Exact | Substitute | Complement | **MACRO** |
|---|---:|---:|---:|---:|
| Raw search query | 0.5272 | 0.1463 | 0.0859 | 0.2531 |
| Base, per-intent (zero-shot) | 0.3978 | 0.1224 | 0.0965 | 0.2056 |
| Base, blended (zero-shot) | 0.3799 | 0.1279 | 0.0520 | 0.1866 |
| Trained single-query | 0.4757 | 0.1333 | 0.0781 | 0.2290 |
| **Ours (trained, per-intent)** | **0.5287** | **0.1455** | **0.1188** | **0.2644** |

The gain is intentionally stated narrowly: **Complement improves by 38% without sacrificing Exact or
Substitute.** Exact changes from `0.5272` to `0.5287`, Substitute from `0.1463` to `0.1455`, and Complement from
`0.0859` to `0.1188`.

The raw query is already near-optimal for Exact, so unnecessary rewriting hurts. Zero-shot per-intent prompting
drops Exact to `0.3978`; training recovers the full loss by learning to preserve the original query. Complement
requires the opposite action: the model must expand the query into a different but compatible product. This
selective copy-or-expand behavior is the main ESCI result.

Substitute remains difficult because the desired relation is set-level: retrieve items like the exact product but
exclude the exact matches. In the frozen embedding geometry, exact products usually rank ahead of substitutes,
so improving this relation may require set-aware retrieval or explicit down-weighting of Exact rather than a
better query string alone.

### 7.4 NDCG@100 reference

| Model | Exact | Substitute | Complement | **MACRO NDCG@100** |
|---|---:|---:|---:|---:|
| *Rec-R1 (external, single query)* | n/a | n/a | n/a | *≈0.3158* |
| **Ours (trained, per-intent)** | **0.6427** | **0.3038** | **0.2156** | **0.3874** |

Our macro is approximately `+0.072` above Rec-R1's reported value. This comparison is indicative rather than
protocol-identical because Rec-R1 uses its own query subset, candidate protocol, and a single general-relevance
objective. NDCG@10 remains the primary cutoff for comparisons within our experiments.

---

## 8. Analysis

### 8.1 Decomposition is necessary

The central ablation holds the policy, reward recipe, and training budget fixed while changing whether one query
or one query per intent is retrieved.

| Task | Trained single query | Trained per-intent | Δ |
|---|---:|---:|---:|
| Amazon Beauty, MACRO NDCG@10 | 0.012 | **0.039** | **+0.027 (3.3×)** |
| MIND, MACRO NDCG@10 | 0.409 | **0.438** | **+0.029** |
| Amazon ESCI, MACRO NDCG@10 | 0.229 | **0.264** | **+0.035** |

The trained single-query policy is not simply weak. On MIND it improves overall and even beats the per-intent
policy on Personalized (`0.433` versus `0.404`). It nevertheless loses Exploratory by `0.100`. More optimization
makes the blended query better at its dominant lane; it does not make one retrieval occupy several conflicting
regions. On Beauty, one blended query is nearly equal to the no-generation floor, while decomposition makes query
generation useful. On ESCI, the same pattern appears under human labels we did not design. These results identify
the improvement as removal of dilution rather than a generic increase in prose quality.

### 8.2 RL learns intent-specific query actions

Comparing the trained per-intent policy with zero-shot per-intent generation shows that RL does not apply one
universal rewrite strategy.

| Task | Input signal | Learned query behavior | Result |
|---|---|---|---|
| MIND | current session turns toward politics | **follow** the current session rather than repeat long-term history | Trending `+0.027`; Zeitgeist `+0.065` |
| Beauty | repeated trusted brand, such as AmLactin | **anchor** the query to the brand and relevant product attributes | Brand-loyalty `0.049 → 0.079` |
| Beauty | recent purchases imply a new category | **infer** a cross-category follow-on | Complementary `0.005 → 0.030` |
| ESCI | short search query such as `aqua vac 650` | **copy** for Exact/Substitute and **expand** only for Complement | Complement `+38%` |

For ESCI, average generated length falls from about 47 words zero-shot to `4 / 5 / 34` words for Exact,
Substitute, and Complement. Nothing in the reward explicitly asks for short output. The policy learns the null
action because extra text damages retrieval where the raw query is already sufficient. Conversely, on Beauty,
surface semantics alone do not reveal that foundation can lead to setting powder or that a recent routine implies
a cross-category companion. The `6×` Complementary gain is therefore evidence of a learned behavioral transition,
not merely better paraphrasing.

### 8.3 Reward design enables full-catalog training

The combined reward addresses two different stages of ranking.

**When targets are far back**, truncated NDCG has no signal. On Beauty, any target beyond rank 500 receives
`NDCG@500 = 0`; rank 501 is indistinguishable from the bottom of the catalog. Global rank still provides a smooth
ordering and supplies the initial signal needed to move targets forward. With the combined reward, Beauty MACRO
NDCG@10 improves from the zero-shot per-intent base of `0.022` to `0.039`.

**When targets are near the front**, global rank becomes nearly saturated but NDCG remains useful. On ESCI, the
global-rank component reaches approximately `0.992` while the NDCG component remains `0.415`. Complement recall
is `0.181` at 10 and `0.771` at 500, showing that many positives are already in the front portion of the catalog
but still need top-rank refinement. Thus global rank bootstraps the tail-to-head movement, while NDCG optimizes
the head.

This interpretation is consistent across the 44k-item Beauty catalog and 205,594-item ESCI catalog using the
same coefficients. However, it is not yet a causal ablation: earlier NDCG-only runs and the current combined
reward differ in more than the reward term. A matched pure-NDCG comparison remains necessary.

---

## 9. Limitations

- **MIND still favors the larger zero-shot model.** Sonnet reaches `0.460` MACRO versus our `0.438`. The current
  policy tends to generate long descriptions, suggesting that profile quality and reward guidance need further
  refinement.
- **The ESCI gain is one intent wide.** Complement improves substantially, while Exact and Substitute are ties.
  This is still meaningful because Complement is the rare, structurally diluted relation, but it is not a sweep.
- **The Beauty trained single-query baseline collapses late.** We report its best validation checkpoint at step
  240; a stable rerun with length or repetition control would provide a cleaner matched-step comparison.
- **The dense-reward claim lacks a controlled A/B.** The current mechanism and convergence behavior are
  consistent with the proposed explanation, but pure NDCG versus combined reward has not been isolated under
  identical settings.
- **Personalization remains an information bottleneck.** Long histories are verbose and do not clearly identify
  which stable preference is active now. A better user profile may be more useful than feeding the full history.
- **The retriever is deliberately frozen.** This provides clean attribution to query text but also means that
  relation types poorly represented by the embedding space—especially Substitute—cannot be repaired by policy
  training alone.

---

## 10. Next-Step Optimization

1. **Improve personalization.** Refine the Personalized system prompt; use a stronger model to convert long user
   histories into concise, structured profiles; and compare profile-based context with directly supplying the
   full history.
2. **Improve reward guidance.** Give the model more useful signal in the middle ranks, and run a controlled
   comparison of `global rank + NDCG` against pure NDCG to establish the causal contribution of the dense reward.
3. **Broaden the training search.** Try more rollouts, additional GRPO and sampling hyperparameters, and different
   base models to improve both stability and final retrieval quality.

---

## 11. Mid-Term Conclusions

1. **Multi-intent decomposition beats trained single-query retrieval on all three tasks.** The matched gains are
   `+0.027` on Beauty, `+0.029` on MIND, and `+0.035` on ESCI.
2. **RL learns intent-specific behavior that prompting alone does not reliably reach.** It can follow the current
   session, infer cross-category complements, anchor to a trusted brand, and learn the null action where rewriting
   hurts.
3. **Dense reward makes large-catalog optimization practical.** Global rank supplies catalog-wide movement while
   NDCG refines the top of the ranking; the next step is to validate this explanation with a controlled reward
   ablation.

The central result is architectural: when distinct needs point to different regions of the catalog, the system
should **separate the retrievals, not just the wording**.

