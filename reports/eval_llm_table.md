# LLM-generated queries vs baselines — per-source micro recall

*2,363 moments · frozen BGE-base-en-v1.5 · same moment set for all methods.*

B3 = fair template (profile/context categories, never target). LLM_{div} = our Sonnet-4.6 queries at 3 diversity levels. B4sub = oracle ceiling (query reverse-built from TRUE target sub-categories).


## Protocol A — RERANK (current impression clicks / ~24 pool)

| method | PERS@1 | PERS@3 | PERS@5 | PERS@10 | EXPL@1 | EXPL@3 | EXPL@5 | EXPL@10 | TREN@1 | TREN@3 | TREN@5 | TREN@10 | ZEIT@1 | ZEIT@3 | ZEIT@5 | ZEIT@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 template (floor) | 0.096 | 0.255 | 0.367 | 0.542 | 0.083 | 0.251 | 0.345 | 0.497 | 0.076 | 0.280 | 0.397 | 0.595 | 0.117 | 0.314 | 0.415 | 0.605 |
| LLM div0.8 (broad) | 0.144 | 0.334 | 0.447 | 0.617 | 0.108 | 0.264 | 0.361 | 0.532 | 0.091 | 0.291 | 0.420 | 0.596 | 0.089 | 0.323 | 0.450 | 0.603 |
| LLM div0.5 (medium) | 0.156 | 0.356 | 0.460 | 0.613 | 0.109 | 0.273 | 0.368 | 0.544 | 0.100 | 0.300 | 0.424 | 0.618 | 0.114 | 0.353 | 0.463 | 0.644 |
| **LLM div0.2 (focused)** | 0.155 | 0.337 | 0.453 | 0.624 | 0.105 | 0.269 | 0.367 | 0.535 | 0.112 | 0.317 | 0.436 | 0.618 | 0.156 | 0.397 | 0.509 | 0.666 |
| B4 ceiling (oracle) | 0.245 | 0.470 | 0.577 | 0.728 | 0.280 | 0.548 | 0.652 | 0.786 | 0.261 | 0.516 | 0.646 | 0.781 | 0.303 | 0.600 | 0.718 | 0.813 |

## Protocol B — RETRIEVAL micro (next-5 clicks / own source pool)

| method | PERS@1 | PERS@3 | PERS@5 | PERS@10 | EXPL@1 | EXPL@3 | EXPL@5 | EXPL@10 | TREN@1 | TREN@3 | TREN@5 | TREN@10 | ZEIT@1 | ZEIT@3 | ZEIT@5 | ZEIT@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 template (floor) | 0.099 | 0.248 | 0.359 | 0.535 | 0.186 | 0.378 | 0.487 | 0.677 | 0.079 | 0.256 | 0.362 | 0.562 | 0.107 | 0.280 | 0.375 | 0.565 |
| LLM div0.8 (broad) | 0.147 | 0.331 | 0.437 | 0.605 | 0.281 | 0.499 | 0.596 | 0.751 | 0.076 | 0.258 | 0.369 | 0.569 | 0.122 | 0.317 | 0.433 | 0.601 |
| LLM div0.5 (medium) | 0.155 | 0.347 | 0.449 | 0.610 | 0.322 | 0.551 | 0.653 | 0.780 | 0.089 | 0.255 | 0.370 | 0.566 | 0.147 | 0.335 | 0.450 | 0.637 |
| **LLM div0.2 (focused)** | 0.146 | 0.335 | 0.452 | 0.618 | 0.306 | 0.550 | 0.655 | 0.784 | 0.096 | 0.281 | 0.399 | 0.580 | 0.167 | 0.369 | 0.485 | 0.656 |
| B4 ceiling (oracle) | 0.206 | 0.427 | 0.539 | 0.687 | 0.291 | 0.539 | 0.648 | 0.776 | 0.212 | 0.443 | 0.567 | 0.733 | 0.272 | 0.525 | 0.644 | 0.783 |
