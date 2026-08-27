1. **Motivation.** A single retrieval is structurally insufficient. Regardless of query quality, one embedding produces one ranking that reflects only the dominant intent; the rest are suppressed. Proposition 1 proves this is geometric — it happens inside the dot product, after the query is written.

2. **Proposal.** Issue one independent query and one independent retrieval per intent. GRPO trains a single ≤4B policy where each lane receives its own reward without interfering with the others. A continuous global-rank term keeps the reward informative across large catalogs where truncated NDCG is zero for most rollouts.

3. **Evaluation settings.** Beauty (full catalog, 44k items, hard retrieval) and MIND (candidate pool of ~23, easy retrieval). The two extremes bracket the difficulty range.

4. **Per-intent results (Tables 2, 3).** The gains land precisely on the intents that dilution suppresses — Complementary +7× on Beauty, Exploratory +41% on MIND. Training a single-query policy cannot recover these lanes no matter the budget. This directly validates the motivation: the suppressed intents are indeed suppressed, and decomposing recovers them.

5. **Label-free fusion (Table 4).** Labels route reward during training; inference needs none. Round-robin interleaving — no weights, no scores, no tuned constants — matches oracle routing. Intent labels are a training signal, not a deployment dependency.

6. **Generalisation (Table 5 + transfer).** The same pipeline replicates unchanged on four additional datasets. A single Beauty-trained policy transfers to Clothing and Sports with no loss; only a domain boundary (Amazon → Steam) makes retraining worthwhile. Training installs a way of decomposing a history, not the vocabulary of one catalog.

7. **Analysis (Tables 6, 7).** The multiplicity control closes the last gap: on Beauty, bare multi-path explains only 6–8% of the decomposition gain; on MIND, 58–66% (because retrieval is already easy there and denoising alone helps). This rules out the alternative explanation that issuing more queries is enough.

8. **Closing the loop.** Motivation: single retrieval structurally suppresses non-dominant intents → per-intent results: decomposition recovers exactly those intents → fusion: deployment needs no labels → generalisation: not tied to one catalog → analysis: the gain is from intents, not from extra paths. Structural dilution is resolved by explicit decomposition.

---

## Future work: LLM role-play user evaluation

Current evaluation is purely ranking-based (NDCG, Recall against held-out purchases/clicks). This measures whether the system retrieves the item the user actually bought, but does not measure whether a user would perceive the decomposed results as more useful, diverse, or intent-aligned.

**todo:** Use an LLM to role-play as the user and evaluate the quality of retrieved lists. Given a user's purchase history and the retrieved results from each arm (single-query vs. decomposed), the LLM judges which list better serves the user's plausible needs — covering multiple intents rather than clustering around one. This serves as a proxy for human preference evaluation without the cost of a full user study.



This would complement the ranking metrics with a preference signal and provide evidence that the structural argument (dilution → decomposition) translates into perceived quality, not just metric improvement.
