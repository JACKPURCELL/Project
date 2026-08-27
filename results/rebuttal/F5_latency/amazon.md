# F5 — latency and cost: amazon

Single request, batch size 1, one A100, greedy, 48 timed requests. m = 4 lanes x 2 pass(es) = 8 generations per request. The retriever is the shared TP=8 Qwen3-Embedding-4B service, so the embedding figure includes one HTTP round trip.

| stage | single-query | INTENT-Q (m lanes, sequential) | INTENT-Q (m lanes, concurrent) |
|---|---|---|---|
| generation P50 | 892 ms | 9644 ms | 1159 ms |
| generation P95 | 1190 ms | 12232 ms | 1787 ms |
| query embedding P50 | 18.7 ms | 149.9 ms | 18.7 ms |
| catalogue retrieval P50 | 0.39 ms | 1.55 ms | 0.39 ms |
| fusion P50 | — | 1.74 ms | 1.74 ms |
| **total P50** | **911 ms** | **9799 ms** (10.76x) | **1180 ms** (1.30x) |

Generation dominates: retrieval is a single dense matmul against a fully resident index and costs 0.39 ms, fusion 1.74 ms. So the cost of the design variable is essentially the 4x 4B forward, which concurrency removes from latency but not from spend.

**Read the multiplier as approximately mx, not as the exact ratio printed.** The two arms are different checkpoints, so a per-call difference between them rides on top of the m-fold lane count; the defensible claim is that sequential decomposition costs about m generations, and concurrency removes that from latency but not from spend.

See G2/B3 for the cheaper alternative: one generation plus m retriever instructions, which pays the embedding and retrieval columns m times but the generation column once.

