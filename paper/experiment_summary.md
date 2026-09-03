# Intent-Q Experiment Summary

## Research Questions and Writing Roadmap

Paper intro (line 58) defines three RQs that structure all experiments:

| RQ | Question | Primary Evidence | Supporting Evidence |
|---|---|---|---|
| RQ1: Dilution bottleneck | Does structural dilution genuinely bottleneck single-query retrieval, and can per-intent decomposition overcome it? | Table 2 (Beauty, 4.1), Table 3 (MIND, 4.2) | Table 4 (Transfer, 4.3), Table 6 left (Structure vs Multi, 5.2), Table 7 (Reward, 5.3), A.3 Per-Lane Reachability, B.1 2014 Amazon, B.2 Rec-R1, B.3 Steam, B.4 Cross-Retriever |
| RQ2: Interpretability | Can explicit natural-language decomposition achieve effective retrieval while remaining interpretable? | Section 5.1 (Per-Intent Behavior), Table 2/3 per-intent columns | A.2 Lane Geometry (embedding separation), A.3 Per-Lane Reachability (per-lane mechanism) |
| RQ3: Label-free deployment | Can the per-intent lists be merged into a deployable ranking without intent labels or tuned combiners? | Table 5 (Label-free, 4.4) | Table 6 right (zero-shot label value), C.1 Fusion Strategies, C.2 Latency, C.3 Lane Selection, C.4 Coverage |

**Writing logic:**
- Section 4 answers RQ1 (4.1 Beauty, 4.2 MIND, 4.3 Transfer) then RQ3 (4.4 Label-free)
- Section 5 answers RQ2 (5.1 Per-Intent Behavior) then digs into mechanism (5.2 Structure vs Multiplicity, 5.3 Reward)
- Appendix A deepens mechanism understanding (geometry, reachability)
- Appendix B provides external comparisons and robustness (GLoSS, Rec-R1, Steam, cross-retriever, history, joint training)
- Appendix C covers deployment practicalities (fusion, latency, lane selection, coverage)

---

## Main Text

| Table | Section | What | Why | Result | RQ |
|---|---|---|---|---|---|
| Table 1 (Intent dist.) | 3.2 | Beauty/MIND 4-intent distribution | Intent design is sound; distribution is non-uniform | Beauty: Brand 42%, Compl 14%; MIND: Person 56% | setup |
| Table 2 (Main results) | 4.1 | Beauty per-intent N@10 + 4 replication datasets | Does decomposition beat single-query? | N@10 4x+, Compl 7x gain; positive on all 6 datasets | Dilution bottleneck |
| Table 3 (MIND) | 4.2 | MIND per-intent N@10 | Does dilution also exist in news recommendation? | Exploratory +41% (0.317->0.447), largest gain | Dilution bottleneck |
| Table 4 (Transfer) | 4.3 | Beauty-trained policy applied to other Amazon categories | Does the target domain need its own training? | Clothing/Sports transfer; Video Games does not | Dilution bottleneck |
| Table 5 (Label-free) | 4.4 | Remove intent labels, round-robin fusion | Can the system deploy without intent labels? | Positive on all 6 datasets; round-robin matches oracle-routed | Label-free deployment |
| Table 6 (Structure vs Multiplicity) | 5.2 | Left: trained multiplicity vs decomposition; Right: zero-shot labeled vs unlabeled | Does the gain come from intent structure or bare path multiplicity? | Trained: bare paths recover only a small fraction; Zero-shot: MIND labels help, Beauty no difference | Dilution bottleneck + Label-free deployment |
| Table 7 (Reward) | 5.3 | Pure NDCG vs NDCG + global-rank reward | Does the global-rank reward help? | Helpful but not the decisive factor | Dilution bottleneck |

## Appendix A: Ablations and Controls

| Table | Section | What | Why | Result | RQ |
|---|---|---|---|---|---|
| (ref Table 6) | A.1 | Extended analysis of Table 6 | More detail on multiplicity vs decomposition | Same conclusion as Table 6; temperature sampling produces distinct queries | Dilution bottleneck |
| Lane Geometry | A.2 | Pre/post-training lane embedding cosine distance, Jaccard overlap, query format | Does training separate intents in embedding space? | Distance increases; Beauty learns catalog field layout (73.9%) | Interpretability |
| Per-Lane Reachability | A.3 | Change in median rank of target within gold lane | How does training help weak intents? | Compl: 4740->1297; Brand: 5073->1445 | Dilution bottleneck + Interpretability |

## Appendix B: Generalization Evidence

| Table | Section | What | Why | Result | RQ |
|---|---|---|---|---|---|
| 2014 Amazon | B.1 | Comparison with GLoSS and other LLM baselines (2014 release) | How does Intent-Q compare to same-paradigm SOTA? | Beats GLoSS-3B on all 6 metrics, approaches GLoSS-8B | Dilution bottleneck |
| Rec-R1 | B.2 | Comparison with Rec-R1 under 3 serving protocols | How does Intent-Q compare to RL-retrieval SOTA? | Wins under all 3 protocols | Dilution bottleneck |
| Steam vs Published | B.3 | Comparison with BERT4Rec and other published baselines | Can the pipeline beat traditional methods on a non-Amazon domain? | 1.7x BERT4Rec | Dilution bottleneck |
| Cross-Retriever | B.4 | Same queries re-encoded by 4 different retrievers | Does the gain live in the query or the retriever? | Margin preserved across all; 110M bge matches 4B Qwen3 | Dilution bottleneck |
| History Length | B.5 | Decomposition margin at different history lengths | Which users benefit most? | Beauty: short history gains most; MIND: no monotonic trend | Dilution bottleneck |
| Joint Training | B.6 | Mixed training vs single-dataset training | Does training data source matter? | All 4 regimes reach the same place | Dilution bottleneck |

## Appendix C: Serving

| Table | Section | What | Why | Result | RQ |
|---|---|---|---|---|---|
| Fusion Strategies | C.1 | 6 fusion methods compared | Is round-robin good enough? | Score-norm is best; round-robin matches oracle | Label-free deployment |
| Inference Latency | C.2 | Per-stage latency profiling | How much latency does parallel 4-lane add? | 1.24x single-query | Label-free deployment |
| Lane Selection | C.3 | Performance retention when running only k of m lanes | Can we skip half the lanes? | 2 lanes retain 103% | Label-free deployment |
| Catalog Coverage | C.4 | Coverage / Gini / popularity analysis | Does decomposition improve diversity? | Coverage 22.7->26.1%, Gini 0.416->0.340 | Label-free deployment |
