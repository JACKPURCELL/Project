# Weekly Report (9/1 -- 9/8)

## 1. Related Work: Intent-aware Retrieval Literature

### 1.1 Literature Sources

Conducted a systematic search of intent-aware retrieval / recommendation literature in response to the mentor's question about whether intent-based retrieval has precedent.

| Paper | Venue/Year | Type | Relation to our work |
|-------|-----------|------|---------------------|
| [Jannach & Zanker, Intent-Aware RS Survey](https://dl.acm.org/doi/10.1145/3700890) | ACM TORS 2024 | Survey | Establishes intent-aware rec as an existing research direction |
| [Mehrotra et al. (Spotify)](https://dl.acm.org/doi/10.1145/3308558.3313613) | WWW 2019 | Explicit intent modeling | 6 music intents for satisfaction prediction; single intent per session |
| [Bénédict et al. (Videoland)](https://dl.acm.org/doi/full/10.1145/3606375) | ACM TORS 2023 | Explicit intent modeling | 8 video intents (explorative vs decisive); replicates Mehrotra's methodology |
| [Shi & Ghedira](https://dl.acm.org/doi/10.1145/3019612.3019761) | SAC 2017 | Explicit intent modeling | 4 e-commerce intents; clickstream prediction then switching hybrid; field-tested |
| [Kapoor et al.](https://dl.acm.org/doi/10.1145/2792838.2800172) | RecSys 2015 | Explicit intent modeling | Music novelty/discovery intent; predicts time-varying appetite for new content |
| [Loyola et al.](https://dl.acm.org/doi/10.1145/3109859.3109917) | RecSys 2017 | Explicit intent modeling | Binary browse-vs-purchase intent; encoder-decoder architecture |
| [INSPIRE (Desai et al., Walmart)](https://arxiv.org/abs/2606.23889) | eCom@SIGIR 2026 | E-commerce ad retrieval | **Most recent and closest to our work**; see 1.2 |
| [MuISQA](https://arxiv.org/abs/2511.16283) | 2025 | Multi-intent RAG for QA | Different setting (scientific QA) |

### 1.1b How Explicit Intent Papers Differ from Intent-Q

The five explicit intent papers above (Mehrotra, Bénédict, Shi, Kapoor, Loyola) share one trait: they all **detect one intent at a time** and use it to adjust the recommendation strategy.

| Dimension | These 5 papers | Intent-Q |
|-----------|---------------|----------|
| Intent count | Detect **one** active intent per session | Each user has **m coexisting** intents simultaneously |
| How intent is used | Modulate a single scoring function / switch algorithms / predict satisfaction | Each intent generates an independent query driving an independent retrieval path |
| Retrieval paths | 1 | m (per-intent) |
| Training | Classifier / encoder-decoder / no training (survey) | RL (GRPO with per-intent retrieval reward) |
| Task | Recommendation (no query generation) | Retrieval (generate text query then dense retriever) |

**Key distinction:** Their intents are session-level states ("Is the user browsing or buying?" "Discovering new music or listening to favorites?"), detected and used to switch strategy. Our intents are multiple needs coexisting at the same moment (Personalized + Complementary + Trending + Brand-loyalty), each requiring its own independent retrieval path.

### 1.2 INSPIRE Deep Dive

INSPIRE is Walmart's intent-aware framework for food ad retrieval. The core idea is to tag queries and products with structured attribute labels and match on those.

**Pipeline:**
1. Define 7 attribute dimensions: brand, flavor, dietary_preference, ingredient, product_subtype, cuisine_type, size
2. Use 3 teacher LLMs (Gemma-3 27B, LLaMA-3.1 8B, Qwen3 8B) to extract attribute values from queries and products (JSON output); cross-model consensus filters noise
3. GPT-4 verification (check hallucinations and omissions)
4. LoRA SFT distillation to Phi-4-mini-instruct for inference
5. Concatenate predicted intent attributes to query text, feed into bi-encoder for dense retrieval

**Key differences from Intent-Q:**

| | INSPIRE | Intent-Q |
|---|---|---|
| What "intent" means | Product attribute facets (brand, flavor, dietary...) | User retrieval intents (Brand-seeking, Complementary, Exploratory...) |
| Granularity | One query has multiple attributes, but **still one retrieval** | Each intent drives **its own independent retrieval** |
| How intent is used | Attribute values concatenated to query text as augmentation | Each intent generates an independent text query |
| Training | SFT distillation | RL (GRPO with retrieval-based reward) |
| Retrieval paths | 1 | m |
| Problem addressed | Query too short/ambiguous, missing implicit preferences | Multi-intent geometric dilution (Proposition 1) |

**Positioning:** INSPIRE is essentially query expansion / augmentation. It uses intent attributes to enrich short query semantics but does not perform decomposition or multi-path retrieval. In our related work we explicitly differentiate: INSPIRE enriches a single query representation; we decompose the request into per-intent independent retrieval paths, addressing a fundamentally different problem.

### 1.3 How the Literature Leads to Our Intent Concept

Citation chain:
- **Jannach survey** -> Intent-aware rec is an established research direction, but all methods use intent to modulate a single scoring function, never generating multiple retrieval paths
- **MIND/ComiRec/MiaSRec** -> Coexisting multi-interest modeling is thoroughly validated in the ID-based paradigm, but representations are opaque latent vectors that cannot transfer
- **INSPIRE** -> Intent-aware is beginning to be explored in text-based retrieval, but remains single-query augmentation
- **Intent-Q** -> Brings "coexisting intents + independent retrieval" from the ID-based paradigm into text-based retrieval, with end-to-end RL-trained query generation to solve geometric dilution

---

## 2. Updates on Abstract and Intro Based on Comments

### 2.1 Key Feedback and Responses

| Feedback | Core issue | Resolution |
|----------|-----------|------------|
| Interpretability has no evaluation support | "human-readable" and "interpretable" lack user study; numbers are no different from gibberish queries | **Removed all** interpretability claims from the entire paper |
| The real differentiator is text-basedness | Text-based enables transfer (Table 4 proves it); readable has no evaluation | Intro and related work unified to "text-based formulation enables cross-catalog transfer" |

---

## 3. RQ Restructuring

### 3.1 RQ Changes

| | Old | New |
|---|---|---|
| RQ1 | Dilution bottleneck (Sec 4.1, 4.2) | **Unchanged** |
| RQ2 | Interpretability (Sec 4.1 qualitative examples) | **Label-free deployment** (Sec 4.4): Can per-intent lists be merged into a deployable ranking without intent labels? |
| RQ3 | Label-free deployment (Sec 4.4) | **Structure vs multiplicity** (Sec 5.2): Does the gain come from explicit intent structure or merely from having more retrieval paths? |

### 3.2 Rationale

- **Old RQ2 (Interpretability) dropped**: No evaluation support; would be attacked by reviewers. Sec 5.1's qualitative analysis is retained as a pure analysis paragraph, no longer responsible for answering an RQ.
- **Label-free promoted to RQ2**: Sec 4.4 appears before Sec 5.2 in the paper; matching RQ order to section order reads more naturally.
- **Structure vs multiplicity as RQ3**: This is the central finding; placing it last gives the strongest punchline.

### 3.3 New Narrative Arc

> RQ1 (Sec 4.1/4.2) proves dilution exists and decomposition works -> RQ2 (Sec 4.4) proves deployment needs no intent labels -> RQ3 (Sec 5.2) answers "why it works": intent structure, not path count

---

## 4. MQ-RL (MultiQuery-RL) Experiment

### 4.1 What is MQ-RL

Compute-matched baseline: same base model, same GRPO training budget, generates m queries, but the prompt carries no intent labels and simply asks for "four different retrieval descriptions covering four different aspects." Reward is fused-list NDCG.

### 4.2 Changes Made

- Table 2 (Beauty): Added MQ-RL row (0.0229); delta row changed to "over MQ-RL" (+58%)
- Table 3 (MIND): Added MQ-RL row (0.409); added delta row (+16%)
- Sec 5.2: New "Compute-matched setting" paragraph describing the MQ-RL experiment and conclusions
- Conclusion: Updated the central finding's evidence chain to include MQ-RL

### 4.3 Significance

MQ-RL fills the final gap in the Sec 5.2 "structure vs multiplicity" argument. Previously we only had temperature sampling and zero-shot controls, both confounded (one reuses the single-query policy, the other is untrained). MQ-RL removes both confounds and is the strongest ablation.

---

## 5. Related Work Structure Update

Added two paragraphs + one insertion:

| Location | Content |
|----------|---------|
| Multi-interest paragraph (existing) | Inserted MiaSRec citation as a session-based multi-intent representative |
| **New paragraph: Intent-aware retrieval** | Cites Jannach survey (direction is established) + 5 explicit intent papers + INSPIRE (single-query augmentation); differentiates from our work |
| Multi-query decomposition paragraph (existing) | Unchanged |

The new paragraph's core argument: existing intent-aware methods either use intent to modulate a single scoring function (all methods covered by the survey and the 5 explicit-intent papers) or use intent attributes to augment a single query (INSPIRE). We are the first to decompose intents into independent retrieval paths with end-to-end RL training.

**Related work narrative structure (after revision):**

| Paragraph | What it covers | Gap it identifies |
|-----------|---------------|-------------------|
| Text-based retrieval for rec | Prompting -> SFT -> RL progression | All methods commit one query to one retrieval |
| Multi-interest representation | ID-based multi-path methods | Opaque latent vectors; cannot transfer across catalogs |
| Intent-aware retrieval | Explicit intent taxonomies + INSPIRE | Single active intent per session; single scoring function |
| Multi-query decomposition | Multi-query in IR settings | No end-to-end RL; no intent routing |

Closing sentence unifies all four gaps: Intent-Q sits at the intersection of multi-path structure (from multi-interest), text-based retrieval (enabling transfer), coexisting intents (not single-session), and end-to-end per-intent RL training.

---

## 6. Appendix A.4: Qualitative Case Studies

### 6.1 Content

Added qualitative case study analysis in Appendix A.4: 4 cases per dataset (one per intent), 8 cases total. Each case shows the generated query text and retrieval rank for Intent-Q gold lane, MQ-RL best query, and Single trained, giving reviewers a direct view of query quality differences across the three arms.

### 6.2 Case Selection

| Dataset | Intent | IQ Rank | MQ-RL Rank | Single Rank |
|---------|--------|---------|------------|-------------|
| Beauty | Personalized | 2 | 111 | 7,513 |
| Beauty | Complementary | 4 | 7,464 | 6,903 |
| Beauty | Trending | 4 | 36 | 518 |
| Beauty | Brand loyalty | 2 | 3,390 | 1,753 |
| MIND | Personalized | 1 | 4 | 69 |
| MIND | Trending | 1 | 17 | 60 |
| MIND | Zeitgeist | 1 | 18 | 42 |
| MIND | Exploratory | 2 | 25 | 22 |

All ranks verified against raw JSONL data; exact match confirmed. All 8 cases come from 8 different users.
