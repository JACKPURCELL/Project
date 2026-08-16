# NOTES — G2: does the gain survive a retriever the policy never trained against?

## (1) What the result is

No retraining anywhere. INTENT-Q's already-generated queries are re-encoded with a different
sentence encoder, the Beauty catalogue is re-indexed with the same encoder, and A1's label-free
protocol is re-run on identical rows. Fusion `rrf60`, 2,048 rows.

| encoder | no-generation | trained single-query | base per-intent | **INTENT-Q** | INTENT-Q − single-query |
|---|---|---|---|---|---|
| Qwen3-Embedding-4B *(trained against)* | 0.0109 | 0.0107 | 0.0271 | **0.0362** | +0.0255 |
| bge-base-en-v1.5 | 0.0227 | 0.0098 | 0.0286 | **0.0362** | **+0.0265** [+0.0207, +0.0323], p < 0.001 |
| e5-large-v2 | 0.0120 | 0.0111 | 0.0248 | **0.0347** | **+0.0236** [+0.0179, +0.0294], p < 0.001 |

Recall@100 says the same: INTENT-Q 0.1934 (bge) and 0.2012 (e5) against the single-query arm's
0.0742 and 0.0820.

**The margin is unchanged on both unseen encoders.** The decomposition gain is not an artefact of
having optimised against Qwen3-Embedding-4B's particular geometry.

## (2) Does it support the paper's claims?

Yes, and it closes the second review's "frozen retriever limits generality" objection with a
measurement rather than an argument. It also raises the value of the surface-form finding in F2: on
Beauty the trained policy writes queries in the catalogue's own `Category | Brand | Title` layout
(73.0% of queries against the base model's 36.9%), and the obvious worry is that this is a trick
specific to how *this* index was built. G2 says the resulting queries still win under two encoders
with different tokenizers, pooling and training data, so the format imitation is helping retrieval
in general rather than exploiting one index.

## (3) What the text should say

Report the table as-is in the robustness section. Three sentences: the queries are unchanged, the
retriever is swapped, the margin holds. Then drop the caveat the second reviewer expected to have
to ask for.

## Counter-intuitive things worth flagging

- **The no-generation floor is retriever-dependent, badly.** concat-ctx scores 0.0109 under Qwen,
  0.0120 under e5-large and **0.0227 under bge-base** — it doubles. Whatever else the paper says
  about baselines, "the no-generation floor" is not a constant of the dataset and should never be
  quoted as one.
- **The trained single-query arm gets *worse* under bge-base** (0.0098 against its 0.0107 under
  Qwen) while every other arm improves or holds. It is the one arm whose degenerate output (see
  E1) has no reason to transfer.
- **bge-base is a 110M-parameter encoder and matches the 4B Qwen model on INTENT-Q's queries**
  (0.0362 both). If that holds up under scrutiny it is a deployment note worth making: the
  expensive part of this pipeline is the generator, not the retriever.
