# ESCI (Amazon Shopping Queries) in the Intent-Q setting

Design record for the third dataset. Written 2026-07-27.

## 1. Why ESCI is worth adding

On MIND and Amazon Beauty our intents are **mined by our own rules** (top-k repeated category →
"personalized", category-transition lift ≥ 2 → "complementary", previous-week top sellers →
"trending", …). The obvious reviewer objection is that the decomposition only works because we
invented the intents, so the "intents" may be artifacts of our heuristics rather than real,
separable user needs.

ESCI removes that objection. It ships **human annotations of the relation between a shopper's search
query and a product**:

| label | meaning |
|---|---|
| **E**xact | satisfies every specification in the query |
| **S**ubstitute | does not satisfy all specifications but is a functional alternative |
| **C**omplement | does not satisfy the query, but is used together with an exact item |
| Irrelevant | irrelevant to the query |

So the three intents we retrieve for are *third-party human labels*, not our rules. And
`Complement` is exactly our flagship Beauty result (cross-category sequential follow-on), now with a
human-defined ground truth.

### Data facts (US split, verified)

- 1,420,372 judgements / 74,888 queries / 982,641 products
- label counts: Exact 988,062 · Substitute 280,324 · Irrelevant 122,273 · Complement 29,713
- mean judged pool ≈ 19 products/query; mean query length 3.5 words
- queries carrying **all three** of E/S/C: 7,479 train + 2,723 test; train/test query overlap = 1

Two properties matter for us:

1. **The three relations coexist for one and the same query** — they are not separate datasets or
   separate query populations. That is precisely the multi-intent setting.
2. **They are wildly imbalanced in volume** (≈11.4 Exact vs ≈2.9 Complement per query). A single
   blended retrieval is therefore pulled toward the Exact region of the embedding space and
   structurally dilutes Complement. That is our thesis, and here it can be tested against human
   labels.

## 2. Intent split

`exact` / `substitute` / `complement`, taken directly from the human labels. Irrelevant is not an
intent; those products stay in the catalog as negatives.

We keep only queries that carry **all three** relations (10,201 queries: 7,479 train / 2,723 test),
so all three intents are trained and evaluated on **exactly the same queries**. Otherwise a
per-intent comparison would be confounded by which queries each intent happens to appear on.

Row counts after filtering to products we embedded (216,083 of 216,083 judgements kept):

| split | rows | per intent |
|---|---|---|
| train | 20,634 | 6,878 |
| valid | 1,800 | 600 (held out of ESCI *train* queries) |
| test | 8,169 | 2,723 (ESCI's own test queries) |

Validation queries are carved out of the train partition so ESCI's test queries stay unseen.

## 3. Input to the policy

**The search query alone.** Nothing else.

- ESCI has no users, no sessions and no history, so there is no profile to condition on. The
  "context" in this domain is the query string itself, which is short (3.5 words) and heavily
  underspecified — that underspecification *is* the reason several intents coexist.
- We deliberately do **not** show the judged candidate pool. On MIND we are candidate-aware because
  MIND impressions genuinely come with a candidate list; here the pool is the *annotated* set, so
  showing it would leak the positives. ESCI therefore runs in the Amazon-Beauty style: full-catalog
  generative retrieval.
- Prompts: `src/esci_multi_intent_prompt.py`. Each intent gets a system prompt that defines its
  relation and explicitly forbids collapsing into the neighbouring relations (the Complement prompt
  bans describing the queried product or a substitute for it; the Substitute prompt bans describing
  an accessory). Prompt length ≈ 560 tokens, so the run is cheap.

## 4. Retrieval and reward

**Retrieval.** One generated natural-language product description per intent → frozen
Qwen3-Embedding-4B → ranked against the **entire 205,594-product ESCI catalog** (all products
appearing in the selected queries). Same frozen-retriever protocol as the other two domains.

**Reward** (`src/compute_esci_multi_intent_reward.py`), identical in shape to MIND v7 / Beauty:

```
reward = 0.6 · NDCG@500 + 0.4 · global-rank + 0.02 · format
```

- **positives for intent *i* = only the products a human labelled with relation *i* for that query**
  (capped at 32 per row). This is the load-bearing decision: the products annotated with the *other*
  relations of the same query remain in the catalog as **hard negatives**, so a Complement
  description that drifts into describing the exact match ranks well on items that earn no credit.
  Without this, all three intents collapse to "retrieve the Exact items".
- **NDCG@500**, binary relevance, normalized by the ideal DCG for that row's number of positives
  (multi-positive, unlike MIND/Beauty which have a single leave-one-out target).
- **global-rank** = mean over positives of `1 − (rank−1)/(N−1)`: the fraction of the 205k catalog
  each positive beats. Dense everywhere, so there is still gradient when every positive sits outside
  the top-500 — the same large-catalog cold-start problem we introduced it for on Beauty.

## 5. Runs

| run | data | what it tests |
|---|---|---|
| `scripts/run_esci_multi_intent_grpo.sh` | 400 steps × 48 (16 queries × 3 intents) | ours |
| `scripts/run_esci_single_query_grpo.sh` | 400 steps × 48, same query set, one blended query | H1: 3 retrievals vs 1 |
| `--mode raw` in `scripts/eval_esci_multi_intent.py` | — | retriever-only floor (the shopper's raw query) |
| `--mode model` on the base model | — | zero-shot 4B, per intent |
| `--mode single` on the base model | — | zero-shot 4B, one blended query |

The single-query ablation is matched on batch size, optimizer steps **and query set**: where the
multi-intent run spends its three slots per query on three per-intent descriptions, the ablation
spends them on three rollouts of one blended description. Only the decomposition differs.

Evaluation: `scripts/eval_esci_multi_intent.py`, 400 test queries × 3 intents, greedy decoding,
full-catalog retrieval, NDCG@{10,50,100,500} + Recall@k over that intent's human-labelled positives.

## 6. Expectations

- `exact` should already be strong zero-shot: the query *is* an approximate description of the exact
  product, so the retriever-only floor is high and there is limited headroom.
- `substitute` and especially `complement` are where decomposition should pay: they require
  generating content the query does not contain (a different brand/size; an accessory), and they are
  the relations a blended query dilutes.
- The interesting number for the paper is therefore not the macro average but **complement**, on
  human labels, against (a) the raw query, (b) zero-shot 4B, (c) a trained single blended query.
