# G2 — cross-retriever robustness (Beauty)

No retraining anywhere: INTENT-Q's already-generated queries are re-encoded and the catalogue re-indexed with each encoder. Fusion `advance`, no intent label read. 2048 rows.

| encoder | arm | NDCG@10 (MACRO) | Nat.-freq wtd | Δ INTENT-Q − single-query [95% CI] | p |
|---|---|---|---|---|---|
| bge-base-en-v1.5 | concat | 0.0227 | 0.0159 | — | — |
| bge-base-en-v1.5 | single_trained | 0.0098 | 0.0077 | — | — |
| bge-base-en-v1.5 | intentq | 0.0384 | 0.0297 | +0.0286 [+0.0228, +0.0346] | 0.000 |
| bge-base-en-v1.5 | intentq_t08 | 0.0384 | 0.0291 | — | — |
| bge-base-en-v1.5 | base_perintent | 0.0257 | 0.0188 | — | — |
| e5-large-v2 | concat | 0.0120 | 0.0087 | — | — |
| e5-large-v2 | single_trained | 0.0111 | 0.0087 | — | — |
| e5-large-v2 | intentq | 0.0383 | 0.0295 | +0.0273 [+0.0214, +0.0334] | 0.000 |
| e5-large-v2 | intentq_t08 | 0.0382 | 0.0289 | — | — |
| e5-large-v2 | base_perintent | 0.0226 | 0.0169 | — | — |
| blair-roberta-large | concat | 0.0016 | 0.0016 | — | — |
| blair-roberta-large | single_trained | 0.0012 | 0.0012 | — | — |
| blair-roberta-large | intentq | 0.0040 | 0.0030 | +0.0028 [+0.0007, +0.0052] | 0.005 |
| blair-roberta-large | intentq_t08 | 0.0028 | 0.0021 | — | — |
| blair-roberta-large | base_perintent | 0.0031 | 0.0024 | — | — |
| Qwen3-Embedding-4B (trained against) | concat | 0.0109 | 0.0085 | — | — |
| Qwen3-Embedding-4B (trained against) | single_trained | 0.0107 | 0.0090 | — | — |
| Qwen3-Embedding-4B (trained against) | intentq | 0.0382 | 0.0300 | +0.0275 [+0.0213, +0.0338] | 0.000 |
| Qwen3-Embedding-4B (trained against) | intentq_t08 | 0.0376 | 0.0294 | — | — |
| Qwen3-Embedding-4B (trained against) | base_perintent | 0.0226 | 0.0168 | — | — |
