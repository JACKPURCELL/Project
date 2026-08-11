# Where MIND's fusion gain comes from (trained policy, alpha=0.5)

- 1536 rows, intent `trending` excluded (aux contains the target verbatim in 79% of rows)
- gen = generation alone; aux = history/session alone; fuse = blend at alpha=0.5

## 1. Where the gain lands, bucketed by how well generation alone did

| bucket | n | gen | aux | fuse | Δ (fuse−gen) | share of total gain |
|---|---|---|---|---|---|---|
| gen failed to parse | 5 | 0.1463 | 0.5987 | 0.5987 | +0.4524 | +15% |
| gen = 0 (miss) | 493 | 0.0000 | 0.1146 | 0.0529 | +0.0529 | +175% |
| gen 0–0.3 | 76 | 0.2468 | 0.2549 | 0.2522 | +0.0054 | +3% |
| gen 0.3–0.7 | 622 | 0.4705 | 0.4601 | 0.4809 | +0.0104 | +43% |
| gen > 0.7 | 342 | 0.9948 | 0.6588 | 0.9364 | -0.0584 | -134% |

## 2. Is it a few big rescues, or a broad shift?

- rows improved: **337** (21.9%)
- rows hurt: **261** (17.0%)
- rows unchanged: 938 (61.1%)
- mean gain among improved rows: +0.2024
- mean loss among hurt rows: -0.2043

## 3. Are the two signals redundant?

- cos(v_gen, v_aux): mean **0.509**, median 0.509, p10 0.297, p90 0.721
- 1.0 would mean the generated query is a restatement of the history (skip connection frees
  nothing); near 0 would mean they are orthogonal sources.

- gain on the **more redundant** half (cos high): +0.0018
- gain on the **less redundant** half (cos low): +0.0146

## 4. Headroom: per-row oracle alpha

- fixed alpha=0.5: **0.4339**
- per-row oracle alpha: **0.5182** (unreachable, but bounds any gating scheme)
- generation alone: 0.4242

| intent | gen | fuse | oracle | headroom above fixed alpha |
|---|---|---|---|---|
| personalized | 0.4088 | 0.4290 | 0.5319 | +0.1029 |
| exploratory | 0.4179 | 0.4265 | 0.5193 | +0.0927 |
| zeitgeist | 0.4460 | 0.4463 | 0.5035 | +0.0572 |
