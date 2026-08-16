# F5 — latency and cost: amazon

Single request, batch size 1, one A100, greedy, 48 timed requests. m = 4 lanes. The retriever is the shared TP=8 Qwen3-Embedding-4B service, so the embedding figure includes one HTTP round trip.

| stage | single-query | INTENT-Q (m lanes, sequential) | INTENT-Q (m lanes, concurrent) |
|---|---|---|---|
| generation P50 | 836 ms | 4218 ms | 1040 ms |
| generation P95 | 1073 ms | 5211 ms | 1559 ms |
| query embedding P50 | 17.7 ms | 70.8 ms | 17.7 ms |
| catalogue retrieval P50 | 0.39 ms | 1.57 ms | 0.39 ms |
| fusion P50 | — | 1.75 ms | 1.75 ms |
| **total P50** | **854 ms** | **4292 ms** (5.03x) | **1060 ms** (1.24x) |

Generation dominates: retrieval is a single dense matmul against a fully resident index and costs 0.39 ms, fusion 1.75 ms. So the cost of the design variable is essentially the 4x 4B forward, which concurrency removes from latency but not from spend.

See G2/B3 for the cheaper alternative: one generation plus m retriever instructions, which pays the embedding and retrieval columns m times but the generation column once.

> **Read the multiplier as ≈m×, not as 5.03×.** The two arms are different checkpoints, so a per-call difference between them (1040 ms per INTENT-Q lane against 836 ms for the single-query arm, batch size 1, n=48) rides on top of the 4x lane count. The defensible statement is that sequential decomposition costs about m generations and concurrency reduces that to about one generation of latency but not of spend.
