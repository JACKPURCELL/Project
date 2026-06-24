# SFT model vs teacher / floor / ceiling — held-out test users, per-source micro recall

*238 test moments (159 held-out users) · frozen BGE-base-en-v1.5 · greedy decode · same moment set for all methods.*

B3 = fair template floor. **Z_d** = UNTRAINED base model zero-shot (same prompt/div as SFT — isolates 'did our DATA help' from base ability / prompt engineering). **T_d** = Bedrock teacher (what SFT imitated). **S_d** = our SFT model. B4sub = oracle ceiling (TRUE target sub-cats).


# Metric 1 — per-source micro Recall@K (each intent works; E/Z don't collapse)


## Protocol A — RERANK (current impression clicks / ~24 pool)

| method | PERS@1 | PERS@3 | PERS@5 | PERS@10 | EXPL@1 | EXPL@3 | EXPL@5 | EXPL@10 | TREN@1 | TREN@3 | TREN@5 | TREN@10 | ZEIT@1 | ZEIT@3 | ZEIT@5 | ZEIT@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 template (floor) | 0.068 | 0.248 | 0.363 | 0.565 | 0.125 | 0.300 | 0.369 | 0.537 | 0.070 | 0.300 | 0.420 | 0.578 | 0.079 | 0.319 | 0.433 | 0.619 |
| Base 0-shot div0.8 | 0.190 | 0.342 | 0.448 | 0.630 | 0.050 | 0.281 | 0.381 | 0.525 | 0.153 | 0.310 | 0.437 | 0.633 | 0.093 | 0.279 | 0.514 | 0.636 |
| Base 0-shot div0.5 | 0.181 | 0.337 | 0.469 | 0.638 | 0.100 | 0.275 | 0.300 | 0.467 | 0.260 | 0.433 | 0.533 | 0.676 | 0.164 | 0.386 | 0.471 | 0.688 |
| Base 0-shot div0.2 | 0.214 | 0.390 | 0.495 | 0.610 | 0.098 | 0.296 | 0.371 | 0.508 | 0.237 | 0.443 | 0.521 | 0.731 | 0.193 | 0.340 | 0.490 | 0.671 |
| Teacher div0.8 | 0.168 | 0.330 | 0.445 | 0.591 | 0.106 | 0.294 | 0.362 | 0.575 | 0.093 | 0.303 | 0.440 | 0.573 | 0.079 | 0.293 | 0.486 | 0.664 |
| **SFT div0.8** | 0.161 | 0.307 | 0.401 | 0.577 | 0.100 | 0.250 | 0.388 | 0.531 | 0.083 | 0.273 | 0.407 | 0.590 | 0.071 | 0.314 | 0.443 | 0.671 |
| Teacher div0.5 | 0.137 | 0.331 | 0.448 | 0.571 | 0.087 | 0.331 | 0.438 | 0.594 | 0.090 | 0.260 | 0.413 | 0.641 | 0.107 | 0.357 | 0.521 | 0.707 |
| **SFT div0.5** | 0.180 | 0.350 | 0.460 | 0.593 | 0.125 | 0.256 | 0.350 | 0.487 | 0.093 | 0.293 | 0.400 | 0.601 | 0.093 | 0.333 | 0.483 | 0.717 |
| Teacher div0.2 | 0.161 | 0.315 | 0.466 | 0.646 | 0.094 | 0.294 | 0.400 | 0.556 | 0.097 | 0.315 | 0.478 | 0.633 | 0.129 | 0.398 | 0.583 | 0.710 |
| **SFT div0.2** | 0.148 | 0.349 | 0.500 | 0.614 | 0.106 | 0.244 | 0.356 | 0.463 | 0.083 | 0.263 | 0.423 | 0.611 | 0.171 | 0.400 | 0.579 | 0.719 |
| B4 ceiling (oracle) | 0.226 | 0.396 | 0.523 | 0.710 | 0.319 | 0.531 | 0.669 | 0.825 | 0.263 | 0.508 | 0.618 | 0.768 | 0.243 | 0.518 | 0.719 | 0.836 |

## Protocol B — RETRIEVAL micro (next-5 clicks / own source pool)

| method | PERS@1 | PERS@3 | PERS@5 | PERS@10 | EXPL@1 | EXPL@3 | EXPL@5 | EXPL@10 | TREN@1 | TREN@3 | TREN@5 | TREN@10 | ZEIT@1 | ZEIT@3 | ZEIT@5 | ZEIT@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 template (floor) | 0.108 | 0.249 | 0.339 | 0.517 | 0.188 | 0.393 | 0.508 | 0.718 | 0.094 | 0.277 | 0.372 | 0.559 | 0.080 | 0.290 | 0.383 | 0.576 |
| Base 0-shot div0.8 | 0.170 | 0.367 | 0.464 | 0.620 | 0.073 | 0.244 | 0.331 | 0.467 | 0.146 | 0.324 | 0.398 | 0.599 | 0.075 | 0.282 | 0.382 | 0.565 |
| Base 0-shot div0.5 | 0.178 | 0.361 | 0.461 | 0.625 | 0.096 | 0.256 | 0.350 | 0.495 | 0.136 | 0.420 | 0.504 | 0.648 | 0.093 | 0.316 | 0.445 | 0.607 |
| Base 0-shot div0.2 | 0.168 | 0.345 | 0.450 | 0.575 | 0.101 | 0.241 | 0.347 | 0.498 | 0.146 | 0.370 | 0.461 | 0.652 | 0.103 | 0.344 | 0.460 | 0.623 |
| Teacher div0.8 | 0.160 | 0.334 | 0.434 | 0.612 | 0.297 | 0.489 | 0.551 | 0.725 | 0.075 | 0.263 | 0.371 | 0.573 | 0.118 | 0.281 | 0.408 | 0.566 |
| **SFT div0.8** | 0.155 | 0.330 | 0.420 | 0.571 | 0.095 | 0.288 | 0.419 | 0.582 | 0.094 | 0.261 | 0.366 | 0.590 | 0.108 | 0.301 | 0.360 | 0.579 |
| Teacher div0.5 | 0.180 | 0.370 | 0.445 | 0.594 | 0.316 | 0.533 | 0.603 | 0.755 | 0.101 | 0.274 | 0.359 | 0.558 | 0.096 | 0.316 | 0.433 | 0.604 |
| **SFT div0.5** | 0.165 | 0.344 | 0.443 | 0.590 | 0.085 | 0.274 | 0.394 | 0.543 | 0.105 | 0.256 | 0.346 | 0.561 | 0.072 | 0.293 | 0.414 | 0.572 |
| Teacher div0.2 | 0.140 | 0.328 | 0.449 | 0.574 | 0.283 | 0.516 | 0.632 | 0.772 | 0.104 | 0.287 | 0.374 | 0.557 | 0.149 | 0.353 | 0.490 | 0.615 |
| **SFT div0.2** | 0.163 | 0.350 | 0.449 | 0.591 | 0.118 | 0.286 | 0.378 | 0.504 | 0.099 | 0.282 | 0.417 | 0.563 | 0.125 | 0.344 | 0.439 | 0.607 |
| B4 ceiling (oracle) | 0.203 | 0.400 | 0.522 | 0.678 | 0.317 | 0.536 | 0.637 | 0.734 | 0.224 | 0.455 | 0.590 | 0.746 | 0.258 | 0.555 | 0.651 | 0.767 |


# Metric 2 — aggregate Recall@K: total coverage of next-K, MULTI-intent vs SINGLE

*Denominator = the whole moment's target set T(m). MULTI = all 4 intents' queries combined (Protocol A: RRF-fused top-K; Protocol B: union-over-queries, micro). SINGLE = the personalized query alone covering all of T(m) — the H1 contrast: one well-written objective cannot cover coexisting intents.*


## Protocol A — single screen, RRF top-K

| method | coverage | @1 | @3 | @5 | @10 |
|---|---|---|---|---|---|
| B3 template (floor) | MULTI (4 intents) | 0.063 | 0.258 | 0.342 | 0.524 |
| B3 template (floor) | single (P-only) | 0.074 | 0.245 | 0.386 | 0.575 |
| Base 0-shot div0.8 | MULTI (4 intents) | 0.119 | 0.300 | 0.451 | 0.598 |
| Base 0-shot div0.8 | single (P-only) | 0.176 | 0.345 | 0.437 | 0.619 |
| Base 0-shot div0.5 | MULTI (4 intents) | 0.121 | 0.333 | 0.463 | 0.602 |
| Base 0-shot div0.5 | single (P-only) | 0.165 | 0.336 | 0.451 | 0.640 |
| Base 0-shot div0.2 | MULTI (4 intents) | 0.151 | 0.340 | 0.433 | 0.609 |
| Base 0-shot div0.2 | single (P-only) | 0.187 | 0.376 | 0.477 | 0.597 |
| Teacher div0.8 | MULTI (4 intents) | 0.067 | 0.259 | 0.382 | 0.517 |
| Teacher div0.8 | single (P-only) | 0.158 | 0.315 | 0.457 | 0.604 |
| **SFT div0.8** | MULTI (4 intents) | 0.084 | 0.256 | 0.357 | 0.528 |
| **SFT div0.8** | single (P-only) | 0.155 | 0.319 | 0.418 | 0.592 |
| Teacher div0.5 | MULTI (4 intents) | 0.090 | 0.277 | 0.402 | 0.559 |
| Teacher div0.5 | single (P-only) | 0.134 | 0.335 | 0.444 | 0.565 |
| **SFT div0.5** | MULTI (4 intents) | 0.085 | 0.264 | 0.355 | 0.532 |
| **SFT div0.5** | single (P-only) | 0.160 | 0.331 | 0.459 | 0.578 |
| Teacher div0.2 | MULTI (4 intents) | 0.117 | 0.281 | 0.388 | 0.566 |
| Teacher div0.2 | single (P-only) | 0.161 | 0.314 | 0.452 | 0.614 |
| **SFT div0.2** | MULTI (4 intents) | 0.095 | 0.247 | 0.339 | 0.547 |
| **SFT div0.2** | single (P-only) | 0.142 | 0.337 | 0.470 | 0.596 |
| B4 ceiling (oracle) | MULTI (4 intents) | 0.256 | 0.452 | 0.582 | 0.730 |
| B4 ceiling (oracle) | single (P-only) | 0.225 | 0.388 | 0.512 | 0.679 |

## Protocol B — next-5 cross-screen, union-over-queries (micro)

| method | coverage | @1 | @3 | @5 | @10 |
|---|---|---|---|---|---|
| B3 template (floor) | MULTI (4 intents) | 0.178 | 0.383 | 0.500 | 0.694 |
| B3 template (floor) | single (P-only) | 0.086 | 0.241 | 0.337 | 0.519 |
| Base 0-shot div0.8 | MULTI (4 intents) | 0.252 | 0.435 | 0.556 | 0.710 |
| Base 0-shot div0.8 | single (P-only) | 0.133 | 0.300 | 0.400 | 0.565 |
| Base 0-shot div0.5 | MULTI (4 intents) | 0.249 | 0.465 | 0.577 | 0.720 |
| Base 0-shot div0.5 | single (P-only) | 0.141 | 0.298 | 0.406 | 0.581 |
| Base 0-shot div0.2 | MULTI (4 intents) | 0.253 | 0.464 | 0.585 | 0.720 |
| Base 0-shot div0.2 | single (P-only) | 0.128 | 0.292 | 0.421 | 0.558 |
| Teacher div0.8 | MULTI (4 intents) | 0.275 | 0.478 | 0.585 | 0.740 |
| Teacher div0.8 | single (P-only) | 0.122 | 0.288 | 0.376 | 0.549 |
| **SFT div0.8** | MULTI (4 intents) | 0.216 | 0.411 | 0.546 | 0.718 |
| **SFT div0.8** | single (P-only) | 0.115 | 0.273 | 0.364 | 0.543 |
| Teacher div0.5 | MULTI (4 intents) | 0.311 | 0.517 | 0.626 | 0.787 |
| Teacher div0.5 | single (P-only) | 0.141 | 0.310 | 0.390 | 0.548 |
| **SFT div0.5** | MULTI (4 intents) | 0.222 | 0.449 | 0.589 | 0.747 |
| **SFT div0.5** | single (P-only) | 0.130 | 0.286 | 0.389 | 0.554 |
| Teacher div0.2 | MULTI (4 intents) | 0.291 | 0.510 | 0.624 | 0.771 |
| Teacher div0.2 | single (P-only) | 0.121 | 0.281 | 0.387 | 0.545 |
| **SFT div0.2** | MULTI (4 intents) | 0.251 | 0.478 | 0.592 | 0.742 |
| **SFT div0.2** | single (P-only) | 0.135 | 0.303 | 0.395 | 0.554 |
| B4 ceiling (oracle) | MULTI (4 intents) | 0.285 | 0.501 | 0.627 | 0.762 |
| B4 ceiling (oracle) | single (P-only) | 0.163 | 0.329 | 0.447 | 0.614 |
