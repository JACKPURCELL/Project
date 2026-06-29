# Handoff — Multi-Intent Query Generation (as of 2026-06-29)

This is a context-handoff for whoever picks up next. The **design source-of-truth is
`reports/uptodate_design_0624.md`**; the **running progress log is `reports/updates_0630.md`**
(lineage: `updates_0616.md` → `updates_0623.md` → `updates_0630.md`). Read those two first.
This doc is the 5-minute orientation + the exact open threads.

---

## 1. What the project is (one paragraph)

A ≤2B policy generates, for one user-moment, an internal retrieval **query per coexisting intent**
(Personalized / Exploratory / Trending / Zeitgeist) on MIND news. These queries are NOT
user-facing search sentences; they are retrieval strings that may contain categories,
subcategories, entities, and dense keyword context. A **frozen retriever** (now configurable:
BM25 / BGE / hybrid over metadata-enriched news docs) turns each query's recall of the user's
real clicks into the training/eval signal. Core
hypothesis **H1**: the union of multi-intent queries covers far more of the user's near-future
clicks than any single objective (~1.5× on MIND-small, already shown). Plan: SFT warm-start →
**GRPO RL** with recall as reward. Two design contributions beyond Rec-R1: multi-intent (C1),
session-conditioned profile down-weighting (C2/H2), diversity-control `<div>` token (C3/H3).

---

## 2. Pipeline & where things live

```
build_profiles → build_sft_inputs/build_conflict_samples → gen_llm_queries_target (TEACHER)
   → assemble_sft_verl (train parquet) → run_sft_verl.sh (SFT) → eval_sft_model.py (eval)
```
- **Env**: `/home/ubuntu/miniconda3/envs/verl2/bin/python` (transformers 5.12, verl 0.9, 8×A100). `base`/system python has nothing.
- **All LLM calls = Bedrock `us.anthropic.claude-sonnet-4-6`** (token in env `AWS_BEARER_TOKEN_BEDROCK`).
- **Config**: `config_sft.yaml`. Targets config: `config.yaml`.
- **Teacher cache**: `data/processed/cache/llm_queries_target.jsonl` (old version `t3`, 4,931 ok moments / 31,758 queries).
  Current prompt version is **`t4`** because the output contract changed to internal retrieval queries.
- **Train data**: `data/processed/sft_verl_{train,val,test}.parquet` (81,240 / 4,479 / 9,555 rows, split by user).
- **Trained model**: `checkpoints/sft_qwen3_4b_lora/merged_fixed_t3` (old t3 SFT; use only as the previous checkpoint / KL anchor).
  A true t4 run requires regenerating teacher cache and reassembling SFT data.
- **Eval output table**: `reports/eval_sft_table.md`.

---

## 3. The two teachers (important — don't confuse them)

`config_sft.yaml: teacher_generator` switches between:
- **`target` (DEFAULT, current)** = `src/gen_llm_queries_target.py`. **Distillation teacher**: input = ONLY
  the moment's next-5 clicked news + each news's intent tag(s); NO profile/session/context. Output =
  per-news 3 div queries. Div labels are **words `high/medium/low`** (renamed from `0.8/0.5/0.2`).
- **`input`** = `src/gen_llm_queries.py`. Older "no-peek" teacher — but NOT truly input-only:
  personalized←profile, trending←CONTEXT, **exploratory/zeitgeist←target categories** (half-leaking).

The student (policy) ALWAYS sees only PROFILE/SESSION/CONTEXT, never target. The teacher seeing the
answer is legitimate distillation, but see §4 for why it doesn't transfer.

---

## 4. Key empirical findings (read before re-running anything)

1. **SFT gives ≈0 lift over zero-shot base.** SFT(best div) − Base(best div): Protocol A mean @1
   +0.012 / @5 −0.005; Protocol B +0.03 but almost entirely from Zeitgeist. Root cause is structural,
   not a tuning issue: **the teacher's queries are written from the next-5 answer, which the student
   can't see**, so the student only copies surface style (the `latest on …` phrasing, the div ladder),
   not the information advantage. **Imitation SFT's ceiling is base when the teacher's edge comes from
   info the student can't access.** → The conclusion is to stop iterating SFT and go to RL.

2. **Teacher is a ceiling ONLY under Protocol B, not Protocol A.** This caused a lot of confusion;
   the resolution (confirmed by code + data): `build_future_targets` takes next-5 from `range(i+1, n)`
   — **strictly excluding the current screen**. So Protocol A's targets (current screen, 441 personalized)
   and Protocol B's targets (next-5, 1,215) **overlap only 6.7%**. The teacher wrote its queries for the
   next-5 it saw → dominates B (open-book), but on A it's tested on current-screen clicks it never wrote
   for → it sits BELOW base. The real driver is "which news the query targets" (teacher = per-news narrow;
   base = per-user broad), NOT "did it see the exposure." A and B are **both rerank** (rank within a real
   impression's ~24 candidates); calling B "retrieval" earlier was a misnomer.

3. **Intent collapse (source collapse) is real and observed.** On strong-theme profiles, SFT (and base)
   write the same sentence across multiple intents (e.g. all of Personalized/Trending/Zeitgeist → "Trump
   impeachment inquiry"). This is the target `R_cross` (inter-intent diversity reward) is meant to fix in RL.

4. **No global-best div level.** Personalized leans medium, Zeitgeist leans low, Exploratory leans high
   — supports making `<div>` part of the policy (H3), not hard-coded.

---

## 5. Gotchas / traps (will bite if not known)

- **verl 0.9 LoRA auto-merge is broken** — it writes a model bitwise-identical to base (`‖merged−base‖=0`).
  Always verify a merge with a weight-diff. The working model `merged_fixed_t3` was produced by a manual
  PEFT merge (load base → `PeftModel.from_pretrained(adapter)` → `merge_and_unload()`); verified `‖Δ‖≈0.93`.
  The `verl.model_merger` CLI ALSO produced base-identical weights but DID save a valid `lora_adapter/` —
  use that adapter for the manual merge.
- **`assemble_sft_verl.py` overwrites the train/val/test parquets** — don't run it casually; it clobbers
  the current 81k-row training set.
- **Background Python logs look "stuck"**: stdout is block-buffered when redirected to a file, so
  progress bars (`\r`) don't flush. Check the cache file growth or GPU util instead; the run is fine.
- **Numeric div legacy**: old caches use `0.8/0.5/0.2`; `sft_common.canon_div()` maps them to `high/medium/low`.
  All readers normalize, so old + new caches both load.

---

## 6. THE ONE PENDING ITEM: multi-query union eval (code done, not yet run)

The metric had a real bug: training is **multi-query per (intent,div)** (avg 2.12, max 5), but eval used
only **1 query per (intent,div)**. Fixed in `eval_sft_model.py` (parses OK, **not yet re-run**):
- Denominator is unchanged = ground-truth click count (NOT query count). Numerator now **unions N queries**
  (any of the N hitting top-K counts).
- **Same N=5 for teacher/SFT/base** (union recall grows with #queries, so this controls the confound).
  SFT/base switched greedy → `do_sample=True, num_return_sequences=5, temperature=0.8`. Teacher takes its
  first 5. B3 stays a single template query.
- Metric 2 SINGLE = personalized's N queries union (H1 contrast, N-aligned with MULTI).
- New cache files `*_mq.jsonl`; new flag `--n_eval` (default 5).

**Run it:**
```
cd /home/ubuntu/Project
/home/ubuntu/miniconda3/envs/verl2/bin/python src/eval_sft_model.py \
    --model checkpoints/sft_qwen3_4b_lora/merged_fixed_t3 --regen --n_eval 5
```
(~10–20 min on one A100 for the 5× sampling, then BGE scoring; writes `reports/eval_sft_table.md`.)
**Expectation**: all three methods' recall rises; SFT−base gap likely still ≈0; the real beneficiary is
H1 (MULTI vs SINGLE) in Metric 2. The §5 tables in `updates_0630.md` / `uptodate_design_0624.md` are the
OLD single-query numbers and should be refreshed after this run.

---

## 7. Recommended next step: RL (GRPO)

This is where the actual gains should come from (SFT is exhausted, see §4.1). Design lives in
`uptodate_design_0624.md` §A.4 (reward) / §A.5 (GRPO) / §C (H2/H3). Scouting already done:

- **verl has GRPO + custom-reward built in**: entrypoint `verl.trainer.main_ppo` with
  `algorithm.adv_estimator=grpo`; custom reward via `reward.custom_reward_function.{path,name}`
  (loader: `verl/trainer/ppo/reward.py::get_custom_reward_fn`). Reward fn signature:
  `compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs) -> {"score": float, ...}`.
- **Reward = frozen retriever recall — reuse, don't reimplement**: `eval_sft_model.py` now has the
  pool construction (`pool_of`, `build_future_targets` → `_origin`) plus metadata-enriched doc rendering
  and BM25/BGE/hybrid scoring. Cached dense docs now use `data/processed/cache/bge_news_meta_emb.npy`.
  A reward fn just needs: score query in the moment's pool → recall vs that source's targets.
- **Reward components** (design §A.4): main `R_recall` per source; `R_cross` (fixes §4.3 collapse);
  `R_div`, `R_format`, `R_followdiv` (H3). Start minimal (recall + R_cross), add the rest as ablations
  (Rec-R1 shows 1 reward can suffice — justify any extra).
- **GRPO group** = the 4 intents (or N samples per intent) form a natural group; KL anchor = the SFT
  model (`merged_fixed_t3`) or base directly (SFT≈base, so either works).
- Files to create: `config_rl.yaml`, `src/run_grpo_verl.sh`, `src/compute_recall_reward.py`,
  `src/prepare_grpo_data.py` (prompt + ground_truth per row).
- Backlog: shrink policy to ~2B (proposal spec ≤2B; Qwen3.5-2B had a verl chat-template conflict — see
  `updates_0623.md` §4 pitfall — needs a per-turn-render patch or an equivalent 2B model).

---

## 8. Quick file index

| What | Path |
|---|---|
| Design source-of-truth | `reports/uptodate_design_0624.md` |
| Progress log (latest) | `reports/updates_0630.md` (+ `_en.md`) |
| Teacher generator (default) | `src/gen_llm_queries_target.py` |
| Train-set assembler | `src/assemble_sft_verl.py` |
| SFT launcher | `src/run_sft_verl.sh` (env verl2) |
| Eval (metrics, multi-query) | `src/eval_sft_model.py` |
| Shared helpers (DIVS, targets, recall) | `src/sft_common.py`, `src/eval_llm_queries.py` |
| Trained model (verified) | `checkpoints/sft_qwen3_4b_lora/merged_fixed_t3` |
| Eval table | `reports/eval_sft_table.md` |
