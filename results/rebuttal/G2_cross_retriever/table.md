# G2 — cross-retriever robustness (Beauty)

No retraining anywhere: INTENT-Q's already-generated queries are re-encoded and the catalogue re-indexed with each encoder. Fusion `rrf60`, no intent label read. 2048 rows.

| encoder | arm | NDCG@10 (MACRO) | Nat.-freq wtd | Δ INTENT-Q − single-query [95% CI] | p |
|---|---|---|---|---|---|
| bge-base-en-v1.5 | concat | 0.0227 | 0.0159 | — | — |
| bge-base-en-v1.5 | single_trained | 0.0098 | 0.0077 | — | — |
| bge-base-en-v1.5 | intentq | 0.0362 | 0.0279 | +0.0265 [+0.0207, +0.0323] | 0.000 |
| bge-base-en-v1.5 | intentq_t08 | 0.0374 | 0.0286 | — | — |
| bge-base-en-v1.5 | base_perintent | 0.0286 | 0.0214 | — | — |
| e5-large-v2 | concat | 0.0120 | 0.0087 | — | — |
| e5-large-v2 | single_trained | 0.0111 | 0.0087 | — | — |
| e5-large-v2 | intentq | 0.0347 | 0.0269 | +0.0236 [+0.0179, +0.0294] | 0.000 |
| e5-large-v2 | intentq_t08 | 0.0347 | 0.0259 | — | — |
| e5-large-v2 | base_perintent | 0.0248 | 0.0189 | — | — |
| blair-roberta-large | concat | 0.0016 | 0.0016 | — | — |
| blair-roberta-large | single_trained | 0.0012 | 0.0012 | — | — |
| blair-roberta-large | intentq | 0.0031 | 0.0025 | +0.0019 [+0.0005, +0.0035] | 0.003 |
| blair-roberta-large | intentq_t08 | 0.0029 | 0.0024 | — | — |
| blair-roberta-large | base_perintent | 0.0028 | 0.0023 | — | — |
| Qwen3-Embedding-4B (trained against) | concat | 0.0109 | 0.0085 | — | — |
| Qwen3-Embedding-4B (trained against) | single_trained | 0.0107 | 0.0090 | — | — |
| Qwen3-Embedding-4B (trained against) | intentq | 0.0362 | 0.0282 | +0.0254 [+0.0195, +0.0316] | 0.000 |
| Qwen3-Embedding-4B (trained against) | intentq_t08 | 0.0370 | 0.0291 | — | — |
| Qwen3-Embedding-4B (trained against) | base_perintent | 0.0212 | 0.0159 | — | — |
