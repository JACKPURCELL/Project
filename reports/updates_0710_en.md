# Progress Report: Experiments After 6/30

> This report includes only experiments directly relevant to the current conclusion and using broadly comparable retrieval protocols. Earlier runs with inconsistent retrievers or custom candidate pools are omitted.

## 1. Rec-R1 alignment: Lucene BM25 and the original retrieval reward

**Takeaway:** After aligning the core Rec-R1 sequential recommendation setup, the original NDCG reward produced local gains but did not increase consistently.

**What we did:** We reconstructed Amazon Beauty with 96,778 / 3,538 / 1,538 train/validation/test examples, a 43,982-item global pool, the latest 10 positive purchases as input, and the next positive item as target. The task remained:

~~~text
purchase history -> one internal query -> Pyserini/Lucene BM25 -> next item
~~~

The policy neither outputs item IDs nor sees the target. Training directly uses NDCG from the frozen retriever and reports Recall/NDCG at 10 and 50. To reduce all-zero rollout groups, reward retrieval depth was expanded to NDCG@1000 while evaluation remained at 10 and 50.

| Experiment | Step 0 NDCG@50 | Best NDCG@50 | Best step | Final NDCG@50 | Best Recall@50 | Final Recall@50 | Parse success (start → final) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lucene metadata + original prompt | 0.00488 | 0.01643 | 150 | 0.00768 | 0.05633 | 0.02378 | 0.452 → 0.958 |
| Lucene metadata + concise prompt | **0.01216** | **0.01857** | 200 | **0.00962** | **0.06069** | **0.02921** | 0.999 → 0.994 |

**Comparison with Rec-R1 Table 3 (all values in percent):**

| Source / Split | Model / Experiment | R@10 | N@10 | R@50 | N@50 |
|---|---|---:|---:|---:|---:|
| Rec-R1 paper / Transductive test | GPT-4o + BM25 | 0.00 | 0.00 | 1.48 | 0.33 |
| Rec-R1 paper / Transductive test | Qwen-2.5-3B-Instruct + BM25 | 1.30 | 0.75 | 2.41 | 0.98 |
| Rec-R1 paper / Transductive test | **Rec-R1-3B + BM25** | **3.53** | **1.74** | **5.76** | **2.22** |
| Rec-R1 paper / Inductive test | GPT-4o + BM25 | 1.00 | 0.50 | 2.90 | 0.90 |
| Rec-R1 paper / Inductive test | Qwen-2.5-3B-Instruct + BM25 | 1.80 | 0.84 | 3.60 | 1.25 |
| Rec-R1 paper / Inductive test | **Rec-R1-3B + BM25** | **6.00** | **3.38** | **8.30** | **3.89** |
| Ours / mixed validation | Lucene metadata + original prompt, best step 150 | 1.98 | 0.87 | 5.63 | 1.64 |
| Ours / mixed validation | Lucene metadata + concise prompt, best step 200 | **2.30** | **1.05** | **6.07** | **1.86** |

Paper results are from [Rec-R1 Table 3](https://arxiv.org/pdf/2503.24289). The paper already reports percentages; our decimal metrics are multiplied by 100 in this table. Our best concise checkpoint is close to or slightly above transductive Rec-R1 on R@50, but remains below Rec-R1 on NDCG@50. The gap is larger against inductive Rec-R1.

This is not a strict reproduction comparison. The paper reports transductive and inductive test results selected by the best validation checkpoint, whereas our current numbers are from unsplit mixed validation. The backbones are Qwen-2.5-3B versus Qwen3-4B, and the index fields and training reward K also differ. The table therefore establishes scale only and does not support a claim that our method outperforms Rec-R1.

**Problem:** The policy occasionally found better queries, but the learning curve was not stable. Continued training increased response length and KL while retrieval quality regressed. The final checkpoints were substantially worse than intermediate checkpoints, so the result is a reproducible local optimum rather than steadily rising reward.

**Next step:** Use validation-NDCG early stopping and best-checkpoint selection, then identify why full-query NDCG provides insufficient within-group advantage.

## 2. The retrieval reward remains sparse

**Takeaway:** Even without multi-intent generation, Amazon global retrieval with one target among 43,982 items remains a sparse-reward problem.

**What we did:** We inspected train/validation reward, hit rates, target ranks, query length, KL, and within-group rollout differences. Expanding reward depth from 50 to 1000 gave more samples non-zero NDCG, but top-50 hits remained rare.

| Reward / evaluation setting | Targets | Item pool | Best Recall@50 | Samples outside Top-50 |
|---|---:|---:|---:|---:|
| Full-query NDCG@1000 reward; Recall@50 evaluation | 1 | 43,982 | 0.06069 | about 93.9% |

**Problem:** Each example has only one next-item target. A rollout must generate the right product type or entity and then make BM25 rank that item within K out of 43,982 products. Most rollouts receive zero or nearly identical reward, so GRPO has little ranking signal within a group. Format reward saturates quickly, and increasing K adds weak credit without identifying which query entity caused a hit.

**Next step:** Keep full-query NDCG as the main reward and add bounded component-level positive credit for finer entity attribution.

## 3. Entity/component-level credit assignment

**Takeaway:** Component reward identifies useful entities, but naive positive or negative shaping introduces new reward shortcuts and late-stage collapse.

**What we did:** We split each Boolean-style query into up to eight entity/product components, retrieved every component independently with Lucene, and logged best/top/mean component NDCG and useful/noisy component rates. We implemented direct per-component retrieval rather than masked-query regression. The reward was:

~~~text
R = full_query_NDCG + lambda_format * R_format
    + lambda_component * positive_component_NDCG
~~~

| Experiment | Step 0 NDCG@50 | Best NDCG@50 | Best step | Final NDCG@50 | Best Recall@50 | Final Recall@50 | Final parse |
|---|---:|---:|---:|---:|---:|---:|---:|
| Component v2: noise shaping | 0.01225 | 0.01598 | 125 | 0.00189 | 0.05332 | 0.00709 | 0.854 |
| Component v3: positive-only | **0.01234** | **0.01702** | 150 | **0.00919** | **0.05502** | **0.03006** | 0.500 |

**Problem:** Penalizing zero-reward components encourages the model to delete components and shorten queries. Positive-only credit can encourage entity stuffing. Component count itself becomes exploitable, and improved auxiliary reward does not guarantee improved full-query retrieval.

**Next step:** Use component reward only as a capped positive auxiliary term gated by a valid full query. Fix the component budget, strengthen KL/length controls, and continue selecting checkpoints by full-query validation NDCG.

## 4. OPD teacher feasibility test

**Takeaway:** Larger Qwen models did not produce stronger retrieval queries. Only Sonnet showed a small advantage over Qwen3-4B with salvage, supporting filtered rather than unfiltered OPD.

**What we did:** We evaluated multiple zero-shot policies/teachers on the same 100 MIND impression examples with identical history/profile inputs and frozen BM25 evaluation. Qwen3-4B mainly failed strict JSON parsing, so we added bare-query salvage: when the model produced a usable query with an invalid JSON wrapper, the query was still extracted for retrieval. Its parse success after salvage was 0.96.

| Model | Parse success | NDCG@5 | Recall@5 |
|---|---:|---:|---:|
| Sonnet-strict | 0.99 | **0.2833** | **0.4342** |
| Qwen3-4B salvage | 0.96 | 0.2608 | 0.3717 |
| Qwen3-30B-A3B | 0.96 | 0.2461 | 0.3808 |
| Qwen3.5-4B | 0.89 | 0.2406 | 0.3517 |
| Qwen3.6-35B-A3B | 0.95 | 0.2295 | 0.3525 |

| Comparison | ΔNDCG@5 | ΔRecall@5 |
|---|---:|---:|
| Sonnet-strict − Qwen3-4B salvage | +0.0225 | +0.0625 |

Qwen3-30B-A3B and Qwen3.6-35B-A3B both underperformed the salvaged 4B model, showing that larger model size did not translate into better retrieval queries.

**Problem:** This is teacher qualification, not a completed OPD training result. Sonnet's average advantage is modest and it does not improve every example. Unfiltered distillation would copy teacher regressions and stylistic changes back into the student.

**Next step:** Use Sonnet rewrite only for student parse failures or low-reward samples, and retain only pairs where teacher_reward > student_reward. Measure improved-pair coverage and mean reward delta before launching filtered OPD.

## 5. Move to MIND impression-level single-query retrieval

**Takeaway:** The current MIND impression pool reduces the search space and provides a cleaner test of retrieval-grounded GRPO.

**What we did:** We defined:

~~~text
history/profile -> one internal query
-> frozen BM25 over the hidden current impression pool
-> current-click NDCG@5
~~~

The policy sees neither candidate IDs nor the candidate list; the pool is used only by the frozen reward and evaluation.

| Split | Examples |
|---|---:|
| Train | 133,716 |
| Validation | 7,735 |
| Test | 15,514 |

See Section 4 for the model zero-shot comparison. It provides no evidence for unfiltered Qwen-to-Qwen OPD.

**Problem:** After the verl2 stack update, both Qwen3.5-4B and the Qwen3-4B-Instruct fallback failed before step 0 during vLLM EngineCore/KV-cache initialization with std::bad_alloc. No MIND impression GRPO result is available yet.

**Next step:** Restore a compatible verl/vLLM runtime or fix vLLM worker/KV-cache allocation, then complete an n=4 rollout smoke test. Multi-intent generation or filtered Sonnet OPD should be restored only after base-to-GRPO NDCG@5 improves clearly.

## 6. Current conclusion

**Takeaway:** The priority is not adding more reward terms; it is first proving that standard full-query retrieval reward can optimize the policy consistently in a controlled search space.

**What we did:** We aligned the Rec-R1 sequential query-generation task, moved to Lucene BM25, tested the original NDCG reward, larger reward K, and component-level credit, completed OPD teacher qualification, and prepared the MIND impression single-query pipeline.

**Problem:** Amazon global next-item reward is too sparse, component shaping is easier for the policy to exploit, larger Qwen models do not provide reliable teacher gains, and the MIND experiment is currently blocked by the runtime.

**Next step:** First complete MIND impression single-query training with rollout n=4, comparing step 0 against the best checkpoint on NDCG@5 and Recall@5. That result will determine whether to restore multi-intent generation, add filtered OPD, or continue component attribution research.
