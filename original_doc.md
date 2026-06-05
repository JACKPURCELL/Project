# Intern Project Proposal- Reinforcement Learning for Personalized Query Generation in Video Discovery

>**Author: [Phanideep Gampa](https://quip-amazon.com/JOH9EAt95q8) [Pritom Akash](https://quip-amazon.com/KBD9EACvKjZ)**

## Problem

Recent content discovery systems have begun surfacing natural-language recommendation prompts —  phrases like "Gripping mystery shows to binge" or "Feel-good comedies for tonight" that users tap to discover content. Behind the scenes, these prompts are retrieved from multiple *recommendation sources*: some reinforce known preferences, some surface popular content, some encourage exploration of unfamiliar territory, and some respond to current cultural moments and real-world events. 

The retrieval stage issues one dense query per request, built from a single encoding of the user profile. The profile is summarized from behavioral history offline — lossy, potentially stale, and partially missing for sparse-history users — yet retrieval trusts it completely. This has three consequences:


* **Source identity collapses at retrieval.** Every source pulls candidates from the same flat profile representation, so the source whose intent is exploratory retrieves near-neighbors of established tastes.
* **Profile-context mismatch is invisible.** When the user's current-session behavior contradicts the long-term profile (genre shift, lapsed-returning user, adult watching children's content), retrieval cannot detect or adjust.
* **Sparse-profile users degrade uniformly** rather than gracefully routing around missing sections.




## Literature

* **LLM-based Personalized Query Expansion for User-Centric Retrieval** (arXiv:2510.08935, 2025). Closest prior; supervised / zero-shot, not RL.
* **ProEx — Profile Extrapolation for Recommendation** (arXiv:2512.00679, 2026). Multi-profile retrieval beats single-profile retrieval.
* **Cold-Start Personalization via Training-Free Priors from Structured World Models** (arXiv:2602.15012, 2026). Cold-start as a routing problem across preference dimensions.
* **Cold-Start CTR with Multimodal LLMs (Xiaohongshu)** (arXiv:2603.01590, 2026). Industrial evidence LLM-synthesized profile features improve cold-start.
* **Token-Controlled Reranking (CoRec)** (arXiv:2511.17913, 2025). Attribute-conditioned control at inference.
* **Cardinality-Constrained Diversity-Aware Retrieval** (arXiv:2604.02554, 2026). Formal structure for the diversity-control handle.
* **Counterfactual Inference under Thompson Sampling** (arXiv:2504.08773, 2025). Off-policy evaluation for exploration policies.
* **LeReT: Grounding by Trying — LLMs with RL-Enhanced Retrieval** (ICLR 2025). RL framework that explores search queries via preference-based optimization. +29% retrieval accuracy.
* **Task-Oriented Query Reformulation with Reinforcement Learning** (Nogueira & Cho, 2017). Foundational — RL agent selects terms to maximize document recall.
* **Capturing Diverse Targets with Multi-Query Retrieval** (arXiv:2511.02770, 2025). Multiple query vectors for multimodal document distributions.
* **Diverse Multi-Query Rewriting for RAG** (arXiv:2411.13154, 2024). Queries with varying information quantities retrieve diverse documents.
* **Effectiveness of LLMs in Temporal User Profiling for Recommendation** (arXiv:2511.00176, 2025). Short-term vs long-term textual profile summaries.
* **PrLM: Learning Explicit Reasoning for Personalized RAG via Contrastive Reward Optimization** (arXiv:2508.07342, 2025). RL trains LLMs to reason over retrieved user profiles.



## Hypothesis

* **H1.** A small generative model that emits one retrieval sub-query per source, trained via RL against an end-to-end retrieval-quality reward, beats deterministic template stitching and flat-profile retrieval.
* **H2.** Conditioning the generator on **short-term session state** lets the policy learn when to downweight profile sections behaviorally inconsistent with the current session — one mechanism for profile staleness, cold-start, and session-intent shifts.
* **H3.** A **diversity-control vector** at generation time lets one policy produce the full relevance/diversity Pareto frontier without retraining.



## Architecture

![flow](./project/fig.png)


    ### Why Publishable?

* Combines three active research lines — LLM query generation for personalized retrieval, policy-learned retrieval with behavioral reward, controllable recommendation — into a concrete deployable system. 
* The **profile-uncertainty handling** angle (H2) is genuinely under-explored: almost no public work treats the LLM-summarized user representation as an uncertain input the retriever must reason over. 

 
