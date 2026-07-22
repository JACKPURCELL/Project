# Weekly Report: Multi-Intent Generative Retrieval (MIND + Amazon Beauty)

Date: 2026-07-21

## Method in one line
RL (GRPO)-trained Qwen3-4B generates one natural-language retrieval query per intent; a frozen
Qwen3-Embedding-4B ranks candidates by that query. Recommendation is decomposed into several
**interpretable intents**, each mapping to a distinct retrieval strategy.

**Baselines** (all use the same frozen retriever): Concat-ctx = no LLM, embed the raw input context
directly as the query (the "no-generation" floor); Base = base Qwen3-4B zero-shot; Sonnet =
Claude Sonnet-4.6 zero-shot; Ours = our RL-trained multi-intent model.

**Shared reward design**: `reward = 0.6·NDCG@k + 0.4·AUC + format`.
- NDCG@k: quality of ranking the target into the top k (aligns with the eval metric).
- AUC: fraction of the candidate pool the target outranks = `1 − (rank−1)/(N−1)`. **Continuous,
  un-truncated** — provides an "move it up" gradient even when the target is outside the cutoff
  (key for large-pool cold-start); replaces the noisy pairwise-semantic term of earlier versions.
- The retriever is **frozen** throughout; only the query-generating policy LLM is trained.

---

# I. MIND (news recommendation, candidate-pool retrieval)

**Setup**: ~23 candidates per impression, rank within the pool. reward = `0.6·NDCG@10 + 0.4·AUC + 0.01·format`.

## 1.1 Intent design (4 intents, unified "external/internal signal × user signal" disambiguation)
| Intent | Definition (labeling rule) | Retrieval target |
|---|---|---|
| **Personalized** | target **subcategory** ∈ user's high-freq history subcats (≥3×) | continue a fine-grained sub-topic the reader repeatedly consumes |
| **Exploratory** | target category ∉ history top-5, and ∈ current-session categories | the **new direction** the session turned to |
| **Trending** | target in the top-5% globally-clicked pool in the last hour | the trending story **this reader** would click |
| **Zeitgeist** | target is <24h-old news whose entity burst ≥3× in the prior 6h | the breaking story **this reader** would click |

Unified principle: use history/session (user signal) to disambiguate "which one" from the global
trending / burst / new-direction candidates. This week Personalized was changed from category to
**subcategory** definition (same-class candidate competition 8.9→2.8), and history context extended 50→100.

## 1.2 Results (ablation ladder, per-intent eval, NDCG@10)
| Model | Personalized | Exploratory | Trending | Zeitgeist | **MACRO** | nat-freq wtd |
|---|---|---|---|---|---|---|
| Concat-ctx (no generation) | 0.360 | 0.295 | 0.412 | 0.333 | 0.350 | — |
| Base (zero-shot) | 0.422 | 0.347 | 0.459 | 0.378 | 0.401 | 0.430 |
| **Ours (v7)** | 0.404 | 0.417 | 0.486 | 0.443 | **0.438** | **0.455** |
| Sonnet (zero-shot) | 0.409 | 0.467 | 0.490 | 0.476 | **0.460** | 0.467 |
| PNR-LLM (external, Hierarchical LLM Prompting) | — | — | — | — | — | 0.4349 |

- Ladder: concat 0.350 < base 0.401 < ours 0.438 < Sonnet 0.460. Query generation far exceeds concat (+0.09); training beats base (+0.037).
- PNR-LLM is the external paper's reported nDCG@10 (AUC 0.6888 / MRR 0.3358 / nDCG@5 0.3750 / nDCG@10 0.4349).
- **Intent decomposition vs single query** (same base model, A2口径): single query 0.371 < multi-intent 0.412 (+0.041) — decomposition has independent value.
- This week Sonnet zero-shot **overtakes us** in this setup (subcategory+hist100): 0.460 vs 0.438 — longer
  history + finer-grained targets favor the larger model; our 4B queries are long (56–73 words vs Sonnet 33),
  likely over-verbose from training, to be investigated. (Under the earlier category+hist50 setup we ≈ Sonnet.)
- Version progression: v5(0.429) → v6(AUC reward 0.433) → **v7(subcategory+hist100 0.438, nat-wtd first breaks 0.455)**.

## 1.3 Query examples (v7, one good hit per intent, all target rank 1)
- **[personalized]** target [lifestyle/royals] Stella McCartney Deleted a Meghan Markle Post
  query: "Meghan Markle earns support from Camilla ... challenges in the royal family ..." (locks onto the "royal family" high-freq sub-topic)
- **[exploratory]** target [news/elections-2020] Rep. Tim Ryan endorses Biden
  query: "political confrontation between Meghan McCain and Donald Trump Jr ... signals a shift toward political discourse ..." (captures the session's turn to politics)
- **[trending]** target [news/newscrime] Husband arrested 37 years after wife found dead with an ax
  query: "A man is arrested 37 years after his wife was found dead ... gone viral with 508 clicks ..." (trending × the reader's crime interest)
- **[zeitgeist]** target [music/celebrity] John Legend Is PEOPLE's Sexiest Man Alive 2019
  query: "John Legend named PEOPLE's Sexiest Man Alive 2019 ... amid a surge of high-profile celebrity news ..." (burst event × interest)

---

# II. Amazon Beauty (product recommendation, full-catalog retrieval)

**Setup**: no candidate list (the ~44k catalog is too large) — pure **full-catalog generative retrieval**
(rank over ~44k products). reward cutoff enlarged to @500: `reward = 0.6·NDCG@500 + 0.4·AUC + 0.02·format`.

## 2.1 Intent design (4 intents, incl. e-commerce-specific ones)
| Intent | Definition | Retrieval target |
|---|---|---|
| **Personalized** | target fine-category ∈ user's high-freq history categories | continue a durable repeated interest |
| **Complementary** | target fine-category strongly predicted from recent purchases by the transition matrix (≥2× lift) | the **complementary / sequential follow-on** the recent purchase sets up (often cross-category) |
| **Trending** | target fine-category among the last-7-day top sellers | a recent hot product this user would buy |
| **Brand-loyalty** | target brand ∈ user's history brands | the next item from a trusted brand (often a new category under that brand) |

Complementary and Brand-loyalty are **e-commerce-specific** intents absent in news; data-verified to
carry signal (category transition 5× lift, brand recurrence 10%).

## 2.2 Results (full-catalog retrieval, NDCG@10 / @100)
| Model | Personalized | Complementary | Trending | Brand-loyalty | **MACRO N@10** | MACRO N@100 |
|---|---|---|---|---|---|---|
| Concat-ctx (no generation) | 0.017 | 0.002 | 0.004 | 0.027 | 0.012 | 0.026 |
| Base single-query | — | — | — | — | 0.011 | 0.020 |
| Base (per-intent) | 0.025 | 0.005 | 0.009 | 0.049 | 0.022 | 0.038 |
| Sonnet (zero-shot) | 0.033 | 0.020 | 0.008 | 0.069 | 0.032 | 0.056 |
| _Rec-R1 (external paper)_ | — | — | — | — | _0.0338_ | — |
| **Ours (trained)** | 0.032 | 0.030 | 0.015 | 0.079 | **0.039** | **0.060** |

- Low absolute values reflect task difficulty (locating a single target among 44k); read the relative gaps.
- **Intent decomposition matters more on Amazon**: base single-query 0.011 ≈ concat 0.012 (almost no lift), but base **per-intent** 0.022 doubles it.
- **Ours ≥ Sonnet zero-shot** (0.039 vs 0.032); training vs base (per-intent) **+78%**.
- **Complementary base 0.005→ours 0.030 (6×) and beats Sonnet** — a capability that must be *learned*; a strong zero-shot LLM can't infer it.
- **Brand-loyalty highest (0.079)** — the framework surfaces domain-specific intents.

## 2.3 Query examples (trained model, per intent)
- **[personalized]** "Foundation Palette with high-definition formula, stainless steel spatula, professional makeup brush set, brand Graftobian or Real Techniques"
- **[complementary]** "Shampoos | African Pride | Moisture Miracle Aloe & Coconut Water Pre-Shampoo" (haircare sequential follow-on)
- **[trending]** "Shampoos | Biolage | SmoothProof Leave-In Cream, Frizz-Controlling ..."
- **[brand_loyalty]** "Lotion with alpha-hydroxy acids and ceramides, for dry skin, brand AmLactin" (locks onto the trusted brand)

---

# III. Cross-dataset takeaways
1. **Generation > no generation**: concat is the floor (MIND 0.350 / Amazon 0.012).
2. **Multi-intent > single query** (verified on both datasets): MIND 0.371→0.412, Amazon 0.011→0.022 (2×) — intent decomposition has independent value.
3. **Training > base**: MIND +0.037, Amazon +78%; Amazon complementary's 6× lift is the strongest evidence of "training teaches a new capability".
4. **Sonnet overtakes (only in the MIND v7 setup)**: 0.460 vs 0.438, to be investigated (verbose queries / whether to use a larger base). On Amazon Ours is still highest.
5. **Literature check**: MIND SOTA (zetik/UniUM-Fastformer/MINER, AUC~0.73) all rely on end-to-end training of a PLM/LLM encoder — **not learnable** with our frozen retriever; co-click/popularity is unusable in our framework or equals Trending. We are a different (interpretable generative) paradigm.

**To improve**: MIND v7 queries are long (56–73 words vs Sonnet's 33 yet less accurate) — trained queries tend to
pile up content; likely a concrete cause of Sonnet overtaking us. Investigate next week (length penalty / distill a concise style).

---

## Appendix: Full System Prompts (all 8 intents)

Each prompt is [system] + [user]; the user side fills in the intent objective + history/session/context/candidates.
Below are all 8 system prompts verbatim. (Source: `src/mind_candidate_aware_intent_prompt.py`, `src/amazon_multi_intent_prompt.py`)

### MIND (4 intents)

**Personalized** (subcategory version, updated this week):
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

### Amazon Beauty (4 intents)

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

---
Source reports: `RESULTS_multi_intent.md`, `testset_v7_step400.md`, `testset_sonnet_v7.md`,
`mind_base_perintent_v7.md`, `mind_base_singlequery.md`, `amazon_multi_intent_step400.md`, `amazon_base_qwen.md`,
`amazon_base_singlequery.md`, `amazon_sonnet.md`, `*_concat_baseline.md`, `mind_v5_main_model_spec.md`.
