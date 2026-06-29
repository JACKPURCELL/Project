# SFT model vs teacher / floor / ceiling — held-out test users, per-source micro recall

*492 test moments (256 held-out users) · frozen BGE-base-en-v1.5 · greedy decode · same moment set for all methods.*

Chain: **B3 floor → Base 0-shot → SFT → Teacher (ceiling)**. B3 = fair template floor. **Z_d** = UNTRAINED base zero-shot (same prompt/div as SFT — isolates 'did our DATA help' from base ability). **S_d** = our SFT model. **T_d** = target-based teacher (writes queries FROM the answer) = the CEILING SFT distils toward. NOTE: the teacher is a true ceiling only under Protocol B (it saw next-5); under Protocol A it wrote for next-5, not the current screen, so it can sit below Base there.


# Metric 1 — per-source micro Recall@K (each intent works; E/Z don't collapse)


## Protocol A — RERANK (current impression clicks / ~24 pool)

| method | PERS@1 | PERS@3 | PERS@5 | PERS@10 | EXPL@1 | EXPL@3 | EXPL@5 | EXPL@10 | TREN@1 | TREN@3 | TREN@5 | TREN@10 | ZEIT@1 | ZEIT@3 | ZEIT@5 | ZEIT@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 template (floor) | 0.109 | 0.280 | 0.375 | 0.535 | 0.111 | 0.310 | 0.395 | 0.535 | 0.089 | 0.315 | 0.440 | 0.622 | 0.144 | 0.356 | 0.496 | 0.693 |
| Base 0-shot div=high | 0.194 | 0.395 | 0.496 | 0.642 | 0.088 | 0.269 | 0.333 | 0.494 | 0.125 | 0.332 | 0.428 | 0.624 | 0.080 | 0.339 | 0.434 | 0.653 |
| Base 0-shot div=medium | 0.163 | 0.367 | 0.476 | 0.615 | 0.064 | 0.240 | 0.345 | 0.491 | 0.168 | 0.418 | 0.501 | 0.669 | 0.110 | 0.326 | 0.443 | 0.672 |
| Base 0-shot div=low | 0.165 | 0.366 | 0.467 | 0.605 | 0.085 | 0.251 | 0.319 | 0.491 | 0.173 | 0.407 | 0.535 | 0.716 | 0.125 | 0.360 | 0.466 | 0.679 |
| **SFT div=high** | 0.131 | 0.351 | 0.446 | 0.598 | 0.126 | 0.307 | 0.366 | 0.578 | 0.166 | 0.357 | 0.496 | 0.659 | 0.144 | 0.352 | 0.439 | 0.650 |
| Teacher div=high (ceiling) | 0.118 | 0.318 | 0.420 | 0.595 | 0.149 | 0.292 | 0.399 | 0.562 | 0.145 | 0.375 | 0.492 | 0.660 | 0.102 | 0.314 | 0.409 | 0.654 |
| **SFT div=medium** | 0.168 | 0.384 | 0.501 | 0.655 | 0.123 | 0.244 | 0.343 | 0.522 | 0.131 | 0.355 | 0.467 | 0.663 | 0.167 | 0.337 | 0.424 | 0.654 |
| Teacher div=medium (ceiling) | 0.160 | 0.332 | 0.429 | 0.592 | 0.137 | 0.299 | 0.384 | 0.552 | 0.176 | 0.373 | 0.491 | 0.673 | 0.125 | 0.307 | 0.394 | 0.657 |
| **SFT div=low** | 0.127 | 0.334 | 0.447 | 0.614 | 0.088 | 0.240 | 0.348 | 0.519 | 0.152 | 0.380 | 0.498 | 0.707 | 0.155 | 0.360 | 0.456 | 0.660 |
| Teacher div=low (ceiling) | 0.149 | 0.317 | 0.424 | 0.588 | 0.149 | 0.298 | 0.416 | 0.546 | 0.156 | 0.359 | 0.491 | 0.658 | 0.080 | 0.321 | 0.408 | 0.650 |

## Protocol B — RETRIEVAL micro (next-5 clicks / own source pool)

| method | PERS@1 | PERS@3 | PERS@5 | PERS@10 | EXPL@1 | EXPL@3 | EXPL@5 | EXPL@10 | TREN@1 | TREN@3 | TREN@5 | TREN@10 | ZEIT@1 | ZEIT@3 | ZEIT@5 | ZEIT@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 template (floor) | 0.087 | 0.243 | 0.367 | 0.529 | 0.180 | 0.381 | 0.494 | 0.652 | 0.069 | 0.241 | 0.358 | 0.546 | 0.121 | 0.258 | 0.393 | 0.613 |
| Base 0-shot div=high | 0.164 | 0.340 | 0.444 | 0.619 | 0.083 | 0.200 | 0.267 | 0.454 | 0.086 | 0.247 | 0.376 | 0.565 | 0.077 | 0.292 | 0.402 | 0.604 |
| Base 0-shot div=medium | 0.168 | 0.330 | 0.448 | 0.623 | 0.069 | 0.199 | 0.289 | 0.435 | 0.124 | 0.297 | 0.413 | 0.603 | 0.147 | 0.300 | 0.420 | 0.627 |
| Base 0-shot div=low | 0.150 | 0.345 | 0.440 | 0.604 | 0.090 | 0.216 | 0.329 | 0.467 | 0.133 | 0.323 | 0.443 | 0.611 | 0.143 | 0.345 | 0.455 | 0.649 |
| **SFT div=high** | 0.154 | 0.324 | 0.414 | 0.570 | 0.092 | 0.236 | 0.369 | 0.545 | 0.116 | 0.296 | 0.420 | 0.617 | 0.229 | 0.389 | 0.475 | 0.663 |
| Teacher div=high (ceiling) | 0.457 | 0.575 | 0.650 | 0.745 | 0.625 | 0.725 | 0.797 | 0.856 | 0.558 | 0.674 | 0.742 | 0.829 | 0.763 | 0.869 | 0.913 | 0.949 |
| **SFT div=medium** | 0.184 | 0.372 | 0.474 | 0.629 | 0.084 | 0.210 | 0.299 | 0.496 | 0.091 | 0.278 | 0.410 | 0.603 | 0.209 | 0.370 | 0.490 | 0.661 |
| Teacher div=medium (ceiling) | 0.511 | 0.612 | 0.675 | 0.761 | 0.706 | 0.792 | 0.815 | 0.865 | 0.597 | 0.698 | 0.752 | 0.837 | 0.828 | 0.892 | 0.917 | 0.952 |
| **SFT div=low** | 0.147 | 0.315 | 0.425 | 0.562 | 0.087 | 0.244 | 0.332 | 0.506 | 0.154 | 0.331 | 0.438 | 0.633 | 0.259 | 0.419 | 0.510 | 0.667 |
| Teacher div=low (ceiling) | 0.512 | 0.600 | 0.655 | 0.753 | 0.767 | 0.801 | 0.819 | 0.867 | 0.600 | 0.694 | 0.741 | 0.843 | 0.834 | 0.895 | 0.919 | 0.958 |


# Metric 2 — aggregate Recall@K: total coverage of next-K, MULTI-intent vs SINGLE

*Denominator = the whole moment's target set T(m). MULTI = all 4 intents' queries combined (Protocol A: RRF-fused top-K; Protocol B: union-over-queries, micro). SINGLE = the personalized query alone covering all of T(m) — the H1 contrast: one well-written objective cannot cover coexisting intents.*


## Protocol A — single screen, RRF top-K

| method | coverage | @1 | @3 | @5 | @10 |
|---|---|---|---|---|---|
| B3 template (floor) | MULTI (4 intents) | 0.096 | 0.282 | 0.367 | 0.545 |
| B3 template (floor) | single (P-only) | 0.102 | 0.279 | 0.394 | 0.548 |
| Base 0-shot div=high | MULTI (4 intents) | 0.105 | 0.291 | 0.401 | 0.588 |
| Base 0-shot div=high | single (P-only) | 0.151 | 0.350 | 0.448 | 0.614 |
| Base 0-shot div=medium | MULTI (4 intents) | 0.120 | 0.306 | 0.439 | 0.592 |
| Base 0-shot div=medium | single (P-only) | 0.140 | 0.334 | 0.437 | 0.597 |
| Base 0-shot div=low | MULTI (4 intents) | 0.116 | 0.318 | 0.437 | 0.600 |
| Base 0-shot div=low | single (P-only) | 0.136 | 0.343 | 0.439 | 0.597 |
| **SFT div=high** | MULTI (4 intents) | 0.114 | 0.301 | 0.384 | 0.583 |
| **SFT div=high** | single (P-only) | 0.128 | 0.334 | 0.419 | 0.594 |
| Teacher div=high (ceiling) | MULTI (4 intents) | 0.112 | 0.299 | 0.404 | 0.573 |
| Teacher div=high (ceiling) | single (P-only) | 0.108 | 0.306 | 0.404 | 0.578 |
| **SFT div=medium** | MULTI (4 intents) | 0.116 | 0.311 | 0.415 | 0.579 |
| **SFT div=medium** | single (P-only) | 0.143 | 0.338 | 0.453 | 0.640 |
| Teacher div=medium (ceiling) | MULTI (4 intents) | 0.136 | 0.315 | 0.412 | 0.592 |
| Teacher div=medium (ceiling) | single (P-only) | 0.140 | 0.313 | 0.411 | 0.592 |
| **SFT div=low** | MULTI (4 intents) | 0.109 | 0.287 | 0.402 | 0.596 |
| **SFT div=low** | single (P-only) | 0.114 | 0.314 | 0.429 | 0.604 |
| Teacher div=low (ceiling) | MULTI (4 intents) | 0.124 | 0.313 | 0.411 | 0.584 |
| Teacher div=low (ceiling) | single (P-only) | 0.125 | 0.310 | 0.420 | 0.595 |

## Protocol B — next-5 cross-screen, union-over-queries (micro)

| method | coverage | @1 | @3 | @5 | @10 |
|---|---|---|---|---|---|
| B3 template (floor) | MULTI (4 intents) | 0.184 | 0.373 | 0.493 | 0.657 |
| B3 template (floor) | single (P-only) | 0.083 | 0.218 | 0.336 | 0.496 |
| Base 0-shot div=high | MULTI (4 intents) | 0.211 | 0.405 | 0.533 | 0.704 |
| Base 0-shot div=high | single (P-only) | 0.127 | 0.279 | 0.386 | 0.554 |
| Base 0-shot div=medium | MULTI (4 intents) | 0.232 | 0.432 | 0.545 | 0.700 |
| Base 0-shot div=medium | single (P-only) | 0.129 | 0.280 | 0.388 | 0.557 |
| Base 0-shot div=low | MULTI (4 intents) | 0.248 | 0.457 | 0.579 | 0.729 |
| Base 0-shot div=low | single (P-only) | 0.124 | 0.285 | 0.394 | 0.548 |
| **SFT div=high** | MULTI (4 intents) | 0.224 | 0.429 | 0.536 | 0.696 |
| **SFT div=high** | single (P-only) | 0.122 | 0.270 | 0.368 | 0.528 |
| Teacher div=high (ceiling) | MULTI (4 intents) | 0.581 | 0.716 | 0.787 | 0.865 |
| Teacher div=high (ceiling) | single (P-only) | 0.284 | 0.414 | 0.506 | 0.626 |
| **SFT div=medium** | MULTI (4 intents) | 0.227 | 0.437 | 0.562 | 0.722 |
| **SFT div=medium** | single (P-only) | 0.135 | 0.297 | 0.400 | 0.560 |
| Teacher div=medium (ceiling) | MULTI (4 intents) | 0.653 | 0.759 | 0.811 | 0.879 |
| Teacher div=medium (ceiling) | single (P-only) | 0.318 | 0.437 | 0.522 | 0.641 |
| **SFT div=low** | MULTI (4 intents) | 0.204 | 0.403 | 0.531 | 0.677 |
| **SFT div=low** | single (P-only) | 0.121 | 0.272 | 0.381 | 0.525 |
| Teacher div=low (ceiling) | MULTI (4 intents) | 0.670 | 0.759 | 0.806 | 0.879 |
| Teacher div=low (ceiling) | single (P-only) | 0.316 | 0.429 | 0.509 | 0.637 |
