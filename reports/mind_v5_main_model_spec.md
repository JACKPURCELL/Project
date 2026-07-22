# MIND Candidate-Aware Multi-Intent v5 — Full Implementation Spec (MAIN MODEL)

**Status:** v5 is the main model as of 2026-07-19. It supersedes v3/v4.
**One-line:** RL-trained (GRPO) Qwen3-4B generates an intent-conditioned natural-language
retrieval query per (impression, intent); a frozen Qwen3-Embedding-4B ranks the impression's
candidates by cosine similarity. Four intents share ONE unifying principle: **external/internal
signal × user signal disambiguation** (use the user's history/session to pick WHICH
popular/breaking/stable/new story this reader clicks).

---

## 1. Result (test set, 512/intent balanced, seed 42, dense NDCG@10)

| intent | v3 | **v5 (main)** | Δ |
|---|---|---|---|
| Personalized | 0.369 | 0.371 | +0.002 |
| Exploratory | 0.377 | **0.401** | +0.024 |
| Trending | 0.465 | 0.475 | +0.010 |
| Zeitgeist | 0.387 | **0.467** | **+0.080** |
| **MACRO (bal)** | 0.399 | **0.429** | **+0.030** |
| NDCG (nat-freq wtd) | 0.412 | 0.427 | +0.015 |

Val peak (128-row): macro 0.434 @ step 400; test macro 0.429 — val/test consistent this time.
Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v5_400step/global_step_400/actor/merged_hf`.
Report: `reports/testset_v5_step400.md`.

**Biggest win: Zeitgeist +0.080** from making its objective use history/session to pick which
burst story the reader clicks (A/B pre-validated +0.013–0.015 on both Trending & Zeitgeist).

---

## 2. Dataset

- **Source:** MINDsmall (`behaviors_parquet`, `news_meta_parquet`), seed-42 train/val/test.
- **Builder:** `src/prepare_mind_candidate_aware_grpo_data.py`
- **Command:**
  ```
  python src/prepare_mind_candidate_aware_grpo_data.py \
    --out_dir data/processed/mind_candidate_aware_intent_next1_session_v5 \
    --targets_path data/processed/targets_causal_zeitgeist_explore_session.parquet \
    --template_version v2 --history_cap 50 --session_clicks 3
  ```
- **Key params (v5 changes vs v3 in bold):**
  - `history_cap` = **50** (v3 was 15) — long-term history items shown (most-recent 50)
  - `session_clicks` = 3 — most-recent 3 clicks form CURRENT SESSION (unchanged; defines Exploratory label)
  - `template_version` = v2
  - target horizon = current impression only (next-1)
  - candidate pool = the raw MIND impression, VERIFIED identical to behaviors (mean 35.8, p50 23, p90 90, max 299)
- **Targets file** `targets_causal_zeitgeist_explore_session.parquet` defines the 4 intent labels:
  - **Personalized:** clicked category ∈ user history top-3 categories
  - **Exploratory (session-driven):** clicked category ∉ history top-5 AND ∈ current-session categories
    (NOT the old "any non-history category" — that was unlearnable at ~0.15; session-anchoring made it learnable)
  - **Trending:** clicked story in the top-5% globally-clicked pool in [t-1h, t]
  - **Zeitgeist:** clicked story is <24h old with an entity bursting ≥3× in the 6h before the impression hour (hourly causal)
- **Row counts (source, pre-balancing):** train pers 82660 / expl 11847 / tren 84500 / zeit 21934;
  test pers 9558 / expl 1397 / tren 9821 / zeit 2634.
- **active_sources_per_row:** 1 intent 62106 rows, 2 intents 60998, 3 intents 15788, 4 intents 1172
  (a row exists per (impression,intent) only if that intent's rule matched a click; 16901 impressions
  skipped for no labeled target). NOTE: this is why our impression set is a *subset* — clicks that match
  no rule are dropped, so this is NOT the full MIND impression set.
- **Balanced manifest for 400 steps:**
  ```
  python src/build_mind_balanced_grpo_manifest.py \
    --input_dir data/processed/mind_candidate_aware_intent_next1_session_v5 \
    --output_dir data/processed/mind_candidate_aware_intent_next1_session_v5_balanced_400 \
    --steps 400 --batch_size 32 --seed 20260716 --val_rows_per_intent 32
  ```
  → 32/step × 400 steps, equal intent mix per batch; val 32/intent (128 total).

---

## 3. Prompt (template_version = v2)

### 3.1 User template (`USER_TEMPLATE_V2`)
```
Generate one intent-specific internal retrieval description for this user's current news impression.

[INTENT]
{intent_label}

[INTENT OBJECTIVE]
{intent_objective}

[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
{long_term_history}

[CURRENT SESSION]
The most recent clicks before this impression. The current clicked news is never shown as clicked.
{current_session}

[TRENDING CONTEXT]
Popular topics available before this impression.
{trending_context}

[ZEITGEIST CONTEXT]
Burst events and entities available before this impression.
{zeitgeist_context}

[CURRENT IMPRESSION CANDIDATES]
These are all news articles available for ranking in this impression. Their display numbers are reading aids only,
not stable ids. No click labels are shown.
{candidate_news}

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write one coherent natural-language description of the news content to retrieve, normally 100-200 tokens and never more than 220 tokens.
- Write it the way a news article reads: state the actual topics, events, people, places, and organizations to look for. Do NOT describe the reader and do NOT open with phrases like "This user may be interested in" or "The user has shown interest in".
- Describe the single most likely target story for this intent in concrete depth. Ground every detail in the candidates, history, session, or dynamic context.
- Do not summarize the whole candidate list and do not infer abstract personality traits.
- Do not output candidate numbers, candidate ids, rankings, scores, percentages, bullet lists, Boolean syntax,
  explanations, rationales, or unsupported facts.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{"query": "one intent-specific natural-language retrieval description"}
</answer>
```
- Item rendering (history/session/candidates): `- [category/subcategory] Title - abstract(≤140 chars) | entities: e1, e2` (via `render_items`).
- Rendered prompt tokens with hist=50: mean 4040, p90 5903, p99 7659, max 9159 (< 12288 limit).

### 3.2 System prompts (per intent) — the "signal × user" framing
All four end with the same retriever/format instruction:
> A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking. Return only one valid JSON object inside `<answer>` tags. Do not reveal analysis or reasoning.

**Personalized:** "several stable long-standing interests… act on only one this turn — the one the CURRENT SESSION is on. Identify that active recurring interest, find the candidate story that continues it. Read long-term history for enduring interests; use current session to decide which is active now — not what is popular or new."

**Exploratory:** "starting a NEW interest in this session NOT among long-term staples. Look at CURRENT SESSION for the fresh direction, find the candidate story that continues that emerging direction. Follow the session, not the long-term history."

**Trending (v5 CHANGED):** "likely to click a story broadly popular right now — but only the popular story that fits their own interests. Use TRENDING CONTEXT to find which are popular, then LONG-TERM HISTORY and CURRENT SESSION to pick the one popular story this reader would click. Popularity narrows the field; the reader's interests choose within it."

**Zeitgeist (v5 CHANGED):** "likely to click a story about an event/entity rapidly breaking — the breaking story that fits their own interests. Use ZEITGEIST CONTEXT to find which are breaking, then HISTORY and SESSION to pick the one this reader would click. Burst signal narrows the field; the reader's interests choose within it."

### 3.3 Intent objectives (`INTENT_OBJECTIVES`, injected at `[INTENT OBJECTIVE]`)
- **personalized:** pick the recurring interest the CURRENT SESSION is on; describe the candidate story continuing it; don't blend interests or switch off-session.
- **exploratory:** identify the fresh session direction NOT among long-term staples; describe the candidate continuing that emerging direction; anchor in session.
- **trending (v5 CHANGED):** trending × history/session — pick the trending story matching the reader's interests; popularity narrows, history/session chooses.
- **zeitgeist (v5 CHANGED):** burst × history/session — pick the breaking story matching the reader's interests; burst narrows, history/session chooses.

Prompt module: `src/mind_candidate_aware_intent_prompt.py` (`SYSTEM_PROMPTS`, `INTENT_OBJECTIVES`, `USER_TEMPLATE_V2`, `build_messages`).

---

## 4. Training (GRPO via verl)

- **Launcher:** `scripts/run_mind_candidate_aware_intent_grpo_session_v5.sh`
- **Env:** conda `verl_old`; 8×A100 (`CUDA_VISIBLE_DEVICES=0-7`); `HF_HUB_OFFLINE=1`;
  embedding server at `http://127.0.0.1:8001`; news-embed cache `data/processed/mind_qwen3_embedding_4b`.
- **Base model:** `Qwen/Qwen3-4B-Instruct-2507`, thinking disabled.
- **Algorithm:** GRPO, `adv_estimator=grpo`, `norm_adv_by_std_in_grpo=True`, `use_kl_in_reward=False`.
- **Key hyperparams:**
  - lr 5e-7; kl_loss_coef 0.01 (`use_kl_loss=True`, `low_var_kl`); entropy_coeff 0.0
  - train_batch_size 32; ppo_mini_batch 16; micro_batch/gpu 1; use_dynamic_bsz True
  - rollout: vLLM, n=4, temperature 1.0, top_p 0.95, top_k -1 (divsample); TP=2; gpu_mem_util 0.42
  - **max_prompt_length 12288** (v3 was 9216); max_response_length 384;
    **max_model_len 12800 / max_num_batched_tokens 12800** (v3 was 9600); truncation=error
  - val: greedy (do_sample=False, temp 0, n=1), val_max_samples 128
  - total 400 steps; save_freq 20; test_freq 10
- **Config note:** v5 keeps v3's stable config (std-norm ON, KL 0.01, lr 5e-7). v4's "std-norm OFF +
  KL 0.03 + lr 3e-7" was tested and gave NO test-set gain, so it was NOT carried forward.
- **KL behavior:** climbs to ~0.4 by step 400 (like v3). Val peak is still at step 400 and test
  confirms it — the KL rise did not hurt held-out performance.

---

## 5. Reward

- **Function:** `src/compute_mind_candidate_aware_intent_reward.py::compute_score_single`
- **Formula:** `reward = 0.7·NDCG@10 + 0.3·pairwise_semantic + 0.01·format`
  - NDCG@10: parse `<answer>{"query":...}` → embed via Qwen3-Embedding-4B → cosine-rank candidates → NDCG@10 vs target(s)
  - pairwise_semantic: cosine margin of positives vs hard negatives (temperature 0.05, hard_negative_k 5)
  - format: valid JSON-in-`<answer>` (weight 0.01)
  - max_query_tokens 220
- Retriever is FROZEN (no gradient); only the policy LLM is trained.

---

## 6. Evaluation

- **Test-set (per-intent):** `scripts/eval_candidate_aware_testset.py` — 512/intent balanced, seed 42,
  greedy, dense NDCG@10/Recall@5/Recall@10. Test glob:
  `data/processed/mind_candidate_aware_intent_next1_session_v5/test-*.parquet`.
- **Auto after training:** `scripts/watch_v5_and_eval.sh` waits for training to finish, merges the
  val-peak + step-400 checkpoints (`verl.model_merger`), runs the test-set eval.
- **MIND-aligned unbiased (v5, 800 impressions, all-4-queries max-pool, no label leak, ALL clicks as
  targets, full pool):** NDCG@10 **0.412**, nDCG@5 **0.358**, MRR **0.381**.
  - vs v3 unbiased: 0.400 / 0.346 / 0.360 — v5 improves on all three.
  - vs zetik SOTA (nDCG@10 0.4735 / nDCG@5 0.4175 / MRR 0.378): NDCG@10 gap −0.062, but **MRR 0.381 >
    SOTA 0.378** — our interpretable query-gen method already matches/beats the CTR reranker at ranking
    the first correct hit.
  - Script: `scripts/eval_mind_aligned_unbiased.py` (max_model_len 13312 for hist50 prompts).
  - Caveats: our impression set is a subset (rule-matched clicks only) and split is seed-42, so NOT
    directly leaderboard-postable — this is a method-feasibility number, not a leaderboard entry.
  - (Biased label-picked-query max-pool was 0.4324 NDCG@10 for v3 — inflated by leak, not used.)

---

## 7. Provenance / lineage

- v1 → semantic/candidate-blind era (invalid to compare directly; different protocol).
- v2 candidate-blind: std-norm OFF was most stable there.
- v3 (session_v3): session-driven Exploratory + session-disambiguated Personalized; test macro 0.399.
- v4 (v4stable): std-norm OFF + KL 0.03 + lr 3e-7 → no test gain; abandoned.
- **v5 (main): unified signal×user objectives (Trending/Zeitgeist now use history/session) + history_cap 50
  + 12288-token window. Test macro 0.429.**

## 8. Key empirical facts (for the paper)

- Literature (2 verified deep-research passes): NO prior MIND work does "LLM generates NL query →
  frozen dense retriever ranks". All MIND LLM works are content-enrichment (PNR-LLM, category-desc),
  instruction-tuned CF (RecLM), ICL interest modeling (RecICL), or discriminative scorers (Prompt4NR).
  QueRec/SciNUP do the paradigm but on Amazon/arXiv, not MIND. → our approach is first-on-MIND.
- Sonnet zero-shot on the same task/prompts is NOT better than our 4B: our Exploratory 0.37 vs
  Sonnet 0.17 (a prior 0.459 Sonnet number was a scoring bug, retracted). → gains are from RL+design,
  not model scale. Personalized caps ~0.37 even for Sonnet → information bottleneck, not capability.
- History A/B (zero-train): hist15≈hist50≈Sonnet-profile on Personalized/Exploratory (weak/mixed) —
  the history-length win showed up mainly once retrained in v5 alongside the objective change.
