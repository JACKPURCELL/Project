# BM25 decouple test — full query vs extracted keywords

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_divsample_400step/global_step_360/actor/merged_hf`  ·  1024 rows (256/intent), greedy, dense z + alpha*bm25 z
- Mean surviving keyword tokens per query: personalized=13.2, exploratory=6.2, trending=18.5, zeitgeist=17.4

## Macro NDCG@10 by fusion weight

| variant | a=0.0 | a=0.3 | a=0.5 | a=0.8 | a=1.2 | a=2.0 |
|---|---|---|---|---|---|---|
| dense-only | 0.4255 | 0.4255 | 0.4255 | 0.4255 | 0.4255 | 0.4255 |
| dense+BM25(full) | 0.4255 | 0.4263 | 0.4271 | 0.4274 | 0.4233 | 0.4208 |
| dense+BM25(keywords) | 0.4255 | 0.4264 | 0.4253 | 0.4255 | 0.4241 | 0.4206 |

## Per-intent, dense+BM25(keywords)

| intent | dense | a=0.3 | a=0.5 | a=0.8 | a=1.2 | a=2.0 | best |
|---|---|---|---|---|---|---|---|
| personalized | 0.4582 | 0.4577 | 0.4534 | 0.4578 | 0.4545 | 0.4492 | a=0.0:0.4582 |
| exploratory | 0.2871 | 0.2875 | 0.2873 | 0.2868 | 0.2881 | 0.2865 | a=1.2:0.2881 |
| trending | 0.5084 | 0.5042 | 0.5029 | 0.5026 | 0.4989 | 0.4937 | a=0.0:0.5084 |
| zeitgeist | 0.4483 | 0.4562 | 0.4578 | 0.4546 | 0.4550 | 0.4528 | a=0.5:0.4578 |

- Dense-only macro: **0.4255**
- Best per-intent dense+BM25(keywords) macro: **0.4281** (gain +0.0026)

## Keyword extraction examples

**full:** This user may be interested in coverage of missing persons cases involving natural disasters or remote locations, particularly in the U.S. and abroad, with a focus on stories invol
**keywords:** Grand Canyon Niagara Falls Florida Cambodia Texas

**full:** This user may be interested in coverage of health and fitness topics with a focus on sustainable weight loss through mindful habits and non-diet approaches, particularly stories in
**keywords:** whys Christmas Santa Clarita California

**full:** This user may be interested in coverage of recent events in Iowa and Minnesota, particularly involving missing persons and community incidents, as well as ongoing stories around ge
**keywords:** Iowa Minnesota Also Miranda Lambert Elton John

**full:** This user may be interested in coverage of the Supreme Court's immigration case involving Justice Sonia Sotomayor, particularly focusing on judicial procedures and immigration poli
**keywords:** s immigration case involving Justice Sonia Sotomayor, particularly focusing on judicial procedures and immigration policy, as well as ongoing interest in celebrity-related events tied to Halloween and cultural sensitivity, such as Pamela Anderson Supreme Court Justice Sonia Sotomayor Halloween Pamela Anderson Native American TV Ron Ely Tarzan

**full:** This user may be interested in coverage of Donald Trump-related political reactions and controversies, particularly in the context of recent public events such as his appearance at
**keywords:** Donald Trump World Series Dr Maya Rockeymoore Cummings Capitol Democratic Trump

**full:** This user may be interested in coverage of the Wang Sicong ban on luxury privileges linked to the Wang Jianlin family fortune, as well as stories involving China's elite and associ
**keywords:** s elite and associated social restrictions, given their long-term interest in royal and high-profile family dynamics, including Prince William and Kate Middleton Wang Sicong Wang Jianlin China Prince William Kate Middleton Pakistan Dean Foods
