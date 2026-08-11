# Where MIND's fusion gain comes from (trained policy, alpha=0.5)

- 512 rows, intent `trending` excluded (aux contains the target verbatim in 79% of rows)
- gen = generation alone; aux = history/session alone; fuse = blend at alpha=0.5

## 1. Where the gain lands, bucketed by how well generation alone did

| bucket | n | gen | aux | fuse | Δ (fuse−gen) | share of total gain |
|---|---|---|---|---|---|---|
| gen = 0 (miss) | 172 | 0.0000 | 0.1522 | 0.0845 | +0.0845 | +137% |
| gen 0–0.3 | 38 | 0.2353 | 0.2619 | 0.2653 | +0.0300 | +11% |
| gen 0.3–0.7 | 193 | 0.4790 | 0.4476 | 0.5008 | +0.0218 | +40% |
| gen > 0.7 | 109 | 0.9904 | 0.6082 | 0.9054 | -0.0851 | -87% |

## 2. Is it a few big rescues, or a broad shift?

- rows improved: **137** (26.8%)
- rows hurt: **94** (18.4%)
- rows unchanged: 281 (54.9%)
- mean gain among improved rows: +0.2313
- mean loss among hurt rows: -0.2244

## 3. Are the two signals redundant?

- cos(v_gen, v_aux): mean **0.351**, median 0.340, p10 0.252, p90 0.463
- 1.0 would mean the generated query is a restatement of the history (skip connection frees
  nothing); near 0 would mean they are orthogonal sources.

- gain on the **more redundant** half (cos high): +0.0205
- gain on the **less redundant** half (cos low): +0.0209

## 4. Headroom: per-row oracle alpha

- fixed alpha=0.5: **0.4296**
- per-row oracle alpha: **0.5319** (unreachable, but bounds any gating scheme)
- generation alone: 0.4089

| intent | gen | fuse | oracle | headroom above fixed alpha |
|---|---|---|---|---|
| personalized | 0.4089 | 0.4296 | 0.5319 | +0.1023 |
