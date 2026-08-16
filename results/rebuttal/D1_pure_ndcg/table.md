# D1 — matched pure-NDCG control (Beauty)

One variable changes: `ndcg_weight 0.6 -> 1.0`, `auc_weight 0.4 -> 0.0`. Base model, intent set, retriever, data, seed, batch sizes, LR, KL, rollout.n and step budget are the launcher's defaults, i.e. identical to the published arm. Curves in `curves.png`, every plotted point in `curves.csv`.

Gate: at step 400 the validation score equals `ndcg + 0.02·format` to within 0.0000, so the pure-NDCG reward really was in force (a run that silently kept 0.6/0.4 would fail this).

| step | combined 0.6·NDCG@500 + 0.4·grank | pure 1.0·NDCG@500 |
|---|---|---|
| **val NDCG@500 (the retrieval reward)** |  |  |
| 0 | 0.0537 | 0.0604 |
| 40 | 0.0469 | 0.0481 |
| 80 | 0.0529 | 0.0503 |
| 120 | 0.0493 | 0.0555 |
| 200 | 0.0552 | 0.0523 |
| 300 | 0.0571 | 0.0584 |
| 400 | 0.0676 | 0.0611 |
| **val mean target rank (lower better)** |  |  |
| 0 | 11301.3125 | 11152.6641 |
| 40 | 10844.1328 | 11383.8906 |
| 80 | 10313.4922 | 10920.8359 |
| 120 | 8930.9531 | 10101.0312 |
| 200 | 8232.8203 | 8940.6484 |
| 300 | 8225.3281 | 8572.9766 |
| 400 | 7576.0469 | 8440.4688 |
| **val fraction of rows inside the NDCG cutoff** |  |  |
| 0 | 0.2578 | 0.2500 |
| 40 | 0.2266 | 0.2266 |
| 80 | 0.2422 | 0.2422 |
| 120 | 0.2344 | 0.2734 |
| 200 | 0.2578 | 0.2656 |
| 300 | 0.2656 | 0.2891 |
| 400 | 0.3281 | 0.3047 |
| **val recall@100** |  |  |
| 0 | 0.1406 | 0.1406 |
| 40 | 0.1172 | 0.1172 |
| 80 | 0.1484 | 0.1484 |
| 120 | 0.1172 | 0.1484 |
| 200 | 0.1484 | 0.1406 |
| 300 | 0.1641 | 0.1719 |
| 400 | 0.1875 | 0.1641 |

