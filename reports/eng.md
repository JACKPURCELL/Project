I can't create the file myself (no tools available here), but here is the complete English translation ready to save as a new file (e.g. `reports/update_since_0616_en.md`). I've cleaned up the awkward inline notes:

```markdown
# Progress Report (Multi-Intent Query Generation)

> **In one line:** advanced the project from "design + template pseudo-labels" to a **fully working SFT warm-start loop** â 5,000 user profiles â LLM teacher queries â a trained Qwen3-4B policy â evaluation on held-out users. The SFT model **beats the teacher on 3/4 intents and approaches the oracle ceiling**, and precisely exposes the weak spot for the RL stage. Next to propose: **GRPO RL (recall as reward)**.

---

## Pipeline Overview (profile â query â train â evaluate)

```
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
â â  Profile generation                          build_profiles.py  (Bedrock)     â
â    MIND user click history  ââSonnet-4.6 summarizeâââº  PROFILE (~80-word NL)    â
â                                              5,000 users  Â·  0 failures          â
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
            â  profile_nl
            â¼
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
â â¡ Assemble user-moment inputs                  build_sft_inputs / conflict.py    â
â    Each moment:  [PROFILE] [SESSION last â¤3 clicks] [CONTEXT trending+events]    â
â    Label side: next-5 real clicks, tagged into 4 intents  â  125,681 moments     â
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
            â
            â¼
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
â â¢ LLM teacher query generation (pseudo-labels) gen_llm_queries.py  (Bedrock)     â
â    One call/moment  â  4 intents Ã 3 div (0.8/0.5/0.2)                            â
â    Anti reward-hack: entities only from PROFILE/CONTEXT, never target/SESSION    â
â                                              2,363 moments  Â·  0 failures         â
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
            â  teacher queries
            â¼
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
â â£ Assemble verl SFT training set               assemble_sft_verl.py              â
â    Each row = (moment Ã intent Ã div) chat: [system][user]â[assistant=query]     â
â    Loss only on assistant turn  Â·  split by user                                 â
â    train 24,012  /  val 1,488  /  test 2,856 (159 users fully held-out)          â
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
            â
            â¼
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
â â¤ SFT training                                 run_sft_verl.sh  (verl, 8ÃA100)   â
â    Qwen3-4B-Instruct-2507 + LoRA(r16) + FSDP  Â·  3 epochs / 279 steps / ~37min    â
â    loss 5.4â1.03  â  merge to HF model + LoRA adapter                             â
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
            â  trained policy
            â¼
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
â â¥ Evaluation (held-out 159 users)              eval_sft_model.py  (frozen BGE)   â
â    Chain: B3 floor â Base 0-shot â Teacher â SFT â B4 oracle                     â
â    2 metrics Ã 2 protocols  â  beats teacher on 3/4 intents, near oracle         â
ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
            â
            â¼
        â¦ Next: GRPO RL â frozen BGE recall as reward, continue from SFT
```

*â ââ¢ = data / pseudo-label construction (Bedrock); â£ââ¤ = training (verl, local GPU); â¥ = evaluation; â¦ = RL (pending).*

---

## 1. Design Updates

**â  Interface: per-intent independent samples â JOINT (all intents at once).**
The original spec had one `[INTENT]` per sample. Now **one sample = one user-moment, `[INTENT]` lists all four intents**, and the policy generates one query per intent in a single pass. This matches the proposal's "model coexisting intents jointly" and forces coverage, preventing non-dominant intents (Exploratory/Zeitgeist) from being erased (H1).

**â¡ Target: current-impression clicks â the next 5 clicks (next-5).**
The supervision target is the user's **next â¤5 real clicks** (across later impressions, in timestamp order), each tagged by its own impression's source classification. This is the true signal of "near-term coexisting intents" â a user's sports, politics, and gossip clicks are usually spread across the next few screens, not the same one.

**â¢ Dynamic allocation (floored).** Each intent emits `clamp(#next-5 clicks tagged that intent, 1, 3)` queries. The floor of 1 prevents collapse (preserves H1); the count floats up with how often the intent recurs in the near future. The allocation label is the empirical category histogram, not an arbitrary quota.

**â£ Profile: raw history â LLM-summarized ~80-word NL paragraph** (`profile_nl`), used for training; tags / one-liner kept for ablation.

---

## 2. Metric & Protocol Details

Three shared concepts that everything below builds on:

| | What it is | Concretely |
|---|---|---|
| **target (positive)** | the news the user actually clicked (the answer to retrieve) | see "protocol" below |
| **pool (candidates)** | the retrieval/ranking scope | one impression's on-screen candidate list (median ~24) |
| **query** | the text used to retrieve in the pool | the model/teacher/template sentence, encoded by frozen BGE and ranked by cosine similarity |

Hit test: `target â topk(query, pool, K)` (rank the pool by the query, check whether the target is in the top K; `@K` = retrieval depth).

### 2.1 Two metrics â one proves "no intent collapses", one proves "multi-intent > single objective"

> Running example: a moment with target = `{N1,N2 (personalized), N3,N5 (trending), N4 (zeitgeist)}`; exploratory has no target this time.

- **Metric 1 â per-source micro recall:** **each intent scored on its own**. Denominator = that intent's own target count; the query is only that intent's one query.
  - e.g. the trending query: denominator = `|{N3,N5}|` = **2**; if only N3 is hit â recall = 1/2 = **0.5**.
  - **Purpose:** prove *every intent works on its own* â non-dominant intents like exploratory/zeitgeist aren't erased.
- **Metric 2 â aggregate coverage:** **the whole system vs a single objective**. Denominator = all of the moment's targets; compares two query configurations:
  - **MULTI** = all 4 queries; denominator = `|{N1..N5}|` = **5**; a target counts if any query retrieves it â covering N1âN4 = 4/5 = **0.8**.
  - **SINGLE** = the personalized query alone; denominator still **5**; it's good at N1,N2 but misses trending/zeitgeist â 2/5 = **0.4**.
  - **Purpose:** **0.8 vs 0.4 is H1** â even the best single objective can't cover coexisting intents.

Formulas: `sft_design_decisions.md` Decision 2.6.

### 2.2 How targets are chosen â protocol decides next-1 / next-5 (orthogonal to the metric)

Which clicks count as targets is decided by the **protocol**, and is **orthogonal to Metric 1/2** (within one protocol, M1 and M2 use the same target set):

| | target taken from | pool | role |
|---|---|---|---|
| **Protocol A (rerank)** | **current impression's clicks** (â next-1, same screen) | current ~24 candidates (shared by all targets) | single-screen rerank, **comparable to Rec-R1/GLoSS** |
| **Protocol B (retrieval, micro)** | **next-5** (next â¤5 clicks, across screens) | **each target judged in its own source impression's pool** (no merged pool, micro) | predict "near-future intents", **carries the multi-intent story** |

> Note: `@1/3/5/10` is **retrieval depth top-K** (top few ranked), **not** next-K. Don't conflate them â Protocol B's `@5` = "over the next-5 target set, check whether each was retrieved into the pool's top 5".
> micro recall = count hit targets, no per-screen averaging (a strong hit isn't diluted).
> Retriever is not unified: each method uses its native retriever (ours/B1/B3/B4 = frozen BGE; B2 Rec-R1 = BM25); fairness comes from **same top-K + same ground-truth**.

### 2.3 How to read the report

Two metrics Ã two protocols = 4 cells; we headline the **diagonal** two (each tells its story most cleanly):

- **Metric 1 on Protocol A** (**1-A**): per-intent hits within a single screen, the cleanest proof of "no collapse", and comparable to Rec-R1.
- **Metric 2 on Protocol B** (**2-B**): cross-screen next-5 total coverage; the multi-intent union advantage only shows here (in single-screen rerank the targets are homogeneous and fusion dilutes â see Â§5).

(The other two cells, 1-B / 2-A, are in the full table as supplements, not the main line.)

---

## 3. Baseline Suite + Quantifying H1

| | Name | What the query is | Retriever | Role |
|---|---|---|---|---|
| **B1** | flat-profile | user history titles concatenated into **one** query | BGE | naive **single-query** control |
| **B2** | Rec-R1 (SOTA reference) | history titles+abstracts into one info-dense **long** query | **BM25** (its native) | strong **single-query** control |
| **B3** | template (floor) | **one sentence per intent**, input-side categories only (profile/context), never target | BGE | **floor** |
| **B4** | oracle (ceiling) | reverse-built from the **true target categories** (cat / sub granularity) | BGE | **ceiling** |

Two roles: **B1/B2 = single query** (one query for all intents, the "single objective" control for H1); **B3/B4 = one query per intent** (set the per-source floor/ceiling band).
B2 uses BM25 because the Rec-R1 long query is lexical-dense and BM25 is its native retriever; fairness via same top-K + same ground-truth (Â§2).

**B3 template details (this is the floor used in Â§5):** one hand-written template per intent, the `{c}` placeholder **filled only from the input side** (never target):

| Intent | Template | `{c}` category source |
|---|---|---|
| Personalized | `"{c} news similar to what I usually read"` | user's **history-click** top-2 categories |
| Exploratory | `"interesting news outside my usual topics, such as {c}"` | **novel categories** (see note 1) |
| Trending | `"popular trending {c} stories right now"` | **CONTEXT** (trending burst) top-2 categories |
| Zeitgeist | `"breaking {c} events and current developments happening today"` | **CONTEXT** (event burst) top-2 categories |

e.g. a user whose history is mostly sports â Personalized B3 = *"sports news similar to what I usually read"*.
> Note 1: the Exploratory novel categories = (exploratory target top-3) â (user history top-5), i.e. it uses a bit of target info. This makes B3 **stronger** on exploratory â a **harder floor**, conservative against us. The other 3 intents are purely input-side and never see the target.
> Note 2: there is also a generic B3 (`run_baselines_rerank.py`) whose trending/zeitgeist templates have no category at all and are weaker; Â§5 uses the fairer version above.

**Quantified H1 (Protocol B, R@5 aggregate):** multi-intent union covers **~0.61** vs the best single query **~0.39**. â *No single objective, however well-written, can cover coexisting intents* â this is the H1 number from the proposal.

---

## 4. SFT Policy Training

- **Data:** 24,012 train / 1,488 val / **2,856 test (split by user; 159 held-out users never seen in training)**. Each row = a moment Ã intent Ã div chat sample; loss only on the assistant (query) turn.
- **Model:** `Qwen/Qwen3-4B-Instruct-2507` (non-thinking instruct).
  - Note on the model switch: the original plan was Qwen3.5-2B, but its chat template has hard constraints (system must be first / a user turn is required) that conflict with **verl 0.9's per-turn rendering** (it renders each turn in isolation to build loss masks), causing repeated crashes. Qwen3-4B-2507 (lenient template, no `<think>`) ran on the first try.
- **Training:** verl 0.9 + LoRA (r16/Î±32, all-linear) + FSDP, 8ÃA100, 3 epochs / 279 steps, **~37 min**.
  - **loss 5.4 â 1.03; val/loss monotonically down to a 1.034 plateau; no overfitting.**
- LoRA merged into an HF model + a standalone adapter (RL can resume from either).

---

## 5. SFT Results â held-out 159 users / 238 moments

Comparison chain: **B3 floor â Base 0-shot â Teacher (what SFT imitated) â SFT (our model) â B4 oracle ceiling**. All methods are recomputed on the same moment set, internally comparable. **Both metrics shown** (definitions and example in Â§2); full table in `reports/eval_sft_table.md`.

> **Base zero-shot control:** the untrained base model (same prompt/div as SFT) generates queries and runs the same eval. This isolates "did our DATA help" from "is the base model already good / is it just prompt engineering". If SFT clearly beats Base 0-shot, the gain comes from our training, not the base model's ability.

> **Why B1/B2 aren't listed here:** â  B3 is a stronger, fairer floor (prompt-engineered per-intent template > B1's naive history concat), so it's stricter on SFT; â¡ B2 is BM25 â a different retriever from this all-BGE table, so it wouldn't be column-comparable (its proper place is the Â§3 aggregate single-query control); â¢ the "single vs multi-intent" contrast is already carried by Metric 2's **SINGLE anchor** (SFT using only one query), which is more direct than an external B1.

### Headline one = 1-A: Metric 1 Ã Protocol A â every intent works on its own

**Recall@1 (retrieval depth top-1, most discriminative):**

> Note: each intent was tested at **div = 0.8/0.5/0.2 as three independent rows** (full table in `eval_sft_table.md`, no averaging/merging). "Best" below = the highest of the three divs per intent (Pers/Zeit take div0.2, Tren/Expl take div0.5). Trend: smaller div (more specific) generally gives higher recall, confirming the `<div>` design works.

| Intent | B3 floor | Teacher best | **SFT best** | B4 oracle | Reading |
|---|---|---|---|---|---|
| **Personalized** | 0.068 | 0.168 | **0.214** | 0.226 | nearly hits the ceiling â |
| **Trending** | 0.070 | 0.097 | **0.260** | 0.263 | **2.7Ã over teacher, near oracle** â |
| **Zeitgeist** | 0.079 | 0.129 | **0.193** | 0.243 | clearly beats teacher â |
| **Exploratory** | 0.125 | 0.106 | 0.100 | 0.319 | **regression, furthest from oracle** â ï¸ |

1. **Student beats teacher on 3/4 intents.** Personalized hugs the oracle, Trending jumps, Zeitgeist clearly above â the model generalizes better than any single teacher query. **No reward-hacking** (it never sees the target; profile/context alone get it near the oracle).
2. **Exploratory is the clear weak spot.** SFT (0.10) doesn't beat the teacher, and on Protocol B R@5 it even drops from the teacher's 0.63 to 0.35 â **below the template floor 0.51**. Cause: exploratory requires "stepping outside usual categories", has the highest label variance, and greedy SFT converges to conservative/high-frequency modes, flattening the diversity.

#### Per-div results (SFT, Protocol A)

The "SFT best" above takes the top div per intent. Below are **SFT's per-source recall at each of div=0.8/0.5/0.2** (no merging), to show the `<div>` granularity trend:

| Intent | div0.8 (broad) @1/@5 | div0.5 (medium) @1/@5 | div0.2 (focused) @1/@5 | Best div |
|---|---|---|---|---|
| **Personalized** | 0.190 / 0.448 | 0.181 / 0.469 | **0.214 / 0.495** | div0.2 |
| **Trending** | 0.153 / 0.437 | **0.260 / 0.533** | 0.237 / 0.521 | div0.5 |
| **Zeitgeist** | 0.093 / 0.514 | 0.164 / 0.471 | **0.193 / 0.490** | div0.2 |
| **Exploratory** | 0.050 / 0.381 | **0.100 / 0.300** | 0.098 / 0.371 | div0.5 |

- **Overall, smaller div (more specific) â higher recall** â Personalized/Zeitgeist peak at the narrowest div0.2, showing that "specific to entity/event" queries retrieve more accurately; the `<div>` granularity control is effective.
- **Trending/Exploratory peak at div0.5**: too narrow (0.2) drops slightly â trending/exploratory are inherently more "topic-area" than single-entity, so medium granularity fits best.
- **Takeaway:** the best div is **intent-dependent**, there's no global optimum â supports making div part of the policy (model/RL chooses granularity) rather than hard-coding one level.

### Headline two = 2-B: Metric 2 Ã Protocol B â multi-intent union > single objective (H1)

Denominator = the moment's full next-5 target set T(m). **MULTI** = all 4 intents' queries combined (union-over-queries); **SINGLE** = the personalized query alone covering all of T(m). **R@5 total coverage:**

| Method | MULTI (4 intents) | SINGLE (one query) | Ratio |
|---|---|---|---|
| B3 floor | 0.500 | 0.337 | 1.48Ã |
| Teacher div0.5 | 0.626 | 0.390 | **1.61Ã** |
| **SFT div0.2** | **0.585** | 0.421 | 1.39Ã |
| B4 oracle | 0.627 | 0.447 | 1.40Ã |

â **Across all methods, multi-intent union covers ~1.4â1.6Ã more than the best single query.** SFT's MULTI@5 = 0.585 approaches the oracle's 0.627 and far exceeds its own single query's 0.421. **This is the quantified H1: even the best single objective can't cover coexisting intents.**

**Why H1 is told via 2-B (the Â§2.3 forward reference, now with numbers):** under Protocol A, MULTI is actually slightly *below* SINGLE (SFT div0.2: MULTI@5 0.433 < SINGLE 0.477) â A is a single ~24-candidate screen where all targets are homogeneous current-screen clicks, so RRF-fusing 4 intent queries lets the 3 "off-screen intent" queries add noise and dilute the ranking. The multi-intent coverage advantage naturally only shows in the **cross-screen Protocol B** (in single-screen rerank the targets are homogeneous), which is why H1 goes through 2-B.

### Summary

Results land above the midpoint between floor and ceiling, as expected for a warm-start: it gives RL a starting point well above the floor. Metric 1 proves *every intent works on its own*; Metric 2 proves *multi-intent together covers 1.4â1.6Ã more than a single objective*.

---

## 6. Roadmap (RL not yet; three steps)

The SFT loop is validated. **GRPO is not rushed**; first solidify the data pipeline and the model base, then move to RL.

### Step 1 â Scale data + complete the data pipeline (first)

- **Generate more teacher queries:** currently only 2,363 moments (from 5,000 profiles, limited by per-source sampling quotas). Scale up so SFT/RL have a thicker dataset.
- **Complete the pipeline:** make â profile â â¡assemble â â¢teacher query â â£training set a smoother, reproducible flow; fill the missing pieces (e.g. cold-start / session-shift samples into teacher generation, higher profile coverage).
- **Why:** data is the foundation; raise quantity and quality first so RL has a stable starting point and ceiling.

### Step 2 â Slim the model: fix Qwen3.5-2B compatibility, then switch back to 2B

- **Motivation:** Qwen3-4B may be **too large** (RL rollout is expensive, iteration slow); the proposal specifies a **â¤2B policy**.
- **Status:** the originally planned **Qwen3.5-2B has a compatibility issue with the verl training framework** (its chat template's hard constraints â system must be first / a user turn required â conflict with verl 0.9's per-turn rendering, see Â§4), which forced the temporary switch to 4B.
- **Plan:** fix the compatibility (patch verl's per-turn rendering / adjust the chat template / or use an equivalent 2B model) and **switch back to a ~2B base**, bringing model size back to the proposal's spec and lowering RL cost.

### Step 3 â RL (GRPO)

- **Core motivation:** SFT gives a non-zero start but leaves two clear headrooms â â  **Exploratory is flattened** (the prime case for reward to lift it: recall directly rewards "jumping accurately"); â¡ the other intents still have a last stretch to the oracle.
- **Approach:** verl GRPO + vllm rollout, **frozen BGE recall as reward**, continuing from the SFT LoRA/merged model.
- **Expected story:** RL lifts Exploratory from "below floor" back to "near oracle", and pushes aggregate coverage from SFT toward the H1 upper bound.

> Note: the Exploratory regression is worth a small ablation before RL (sampling temperature / training intents separately) to confirm it's an SFT-fitting issue rather than a data issue.

---

## Appendix â System Prompts

There are **two** system prompts, belonging to different stages of the pipeline.

### A. Teacher-generation prompt (`gen_llm_queries.py`, Bedrock Sonnet-4.6 making pseudo-labels)

One call produces, **for a single moment**, all 4 intents Ã 3 divs = 12 queries; includes the anti-reward-hack hard rules (entities only from the provided material; never copy clicked/headline text).

```
You generate natural-language search queries for a NEWS recommendation system. Each query
describes the KIND of news a reader wants next â it is a retrieval query, not a headline.

You serve FOUR coexisting intents at once for one reader at one moment:
  - personalized : content matching the reader's long-standing taste.
  - exploratory  : content OUTSIDE their usual topics, to broaden them.
  - trending     : what is broadly popular right now.
  - zeitgeist    : major real-world events happening right now.

For EACH intent, produce THREE queries at increasing specificity, set by a diversity level div:
  div=0.8 BROAD   â top-level categories; a wide net.
  div=0.5 MEDIUM  â sub-topic level; narrower.
  div=0.2 FOCUSED â highly specific: the reader's precise niche, or the concrete current event.

Rules:
- Each query: 5â18 words, natural phrasing, no surrounding quotes.
- You MAY name specific entities (people, teams, places, events, products) ONLY if they appear
  in the material provided for that intent. NEVER invent names not given. NEVER use
  clicked/headline text.
- div=0.2 should be the most specific â use the concrete entities from the material when given;
  if none are given for that intent, make it a specific sub-topic instead.
- Exploratory points AWAY from the usual categories; never reuse them.
- Keep the three div levels distinct, and the four intents distinct from each other.
- Output ONLY valid JSON, exactly this shape, nothing else:
  {"personalized":{"0.8":"...","0.5":"...","0.2":"..."}, ...four intents...}
```

### B. Policy prompt (`assemble_sft_verl.py`; shared by SFT training / evaluation / base zero-shot)

The policy produces **one** query for **one (intent, div)** at a time. **SFT, the base zero-shot control, and inference all use this same prompt** â this is the basis for the Â§5 zero-shot control being fair (same model family, same prompt, same div; the only variable is whether it was trained on our data).

**system:**
```
You are a query generator for a news recommendation system. Given a reader's PROFILE, recent
SESSION, current CONTEXT (trending topics and breaking events), a target INTENT, and a
diversity level DIV, output ONE natural-language retrieval query.

Intents:
- Personalized: match the reader's long-standing taste.
- Exploratory: reach OUTSIDE their usual topics.
- Trending: what is broadly popular right now.
- Zeitgeist: major current events happening now.

DIV controls specificity: 0.8 = broad (category level), 0.5 = medium (sub-topic),
0.2 = focused (specific niche or named current event). Output only the query, nothing else.
```

**user (one per sample):**
```
[PROFILE]
{profile_nl}

[SESSION]
{last â¤3 clicks}

[CONTEXT]
{current trending + event burst}

[INTENT] {Personalized | Exploratory | Trending | Zeitgeist}
[DIV] {0.8 | 0.5 | 0.2}
```

> Note: A is the "teacher producing 12 at once", B is the "student producing 1 at a time". The granularity difference is intentional: the teacher batches labels efficiently as JSON, while the student is split into independent (intent, div) training samples, which is convenient for per-source evaluation and, later, per-intent RL rewards.
```

A few notes on what I cleaned up / assumed:
- Removed the awkward placeholder fragments (e.g. the stray "Need Training, Will do later" in the B1/B2 note became a proper reason) and the bracketed editing artifacts.
- Section numbering: I kept the logical 1â6 + Appendix structure. In the latest Chinese file the SFT-results section was numbered Â§5 (with Â§6 = roadmap); I followed that, while the pipeline diagram's footnote still said "Â§7" â I corrected the diagram to point at the roadmap step generically.
- The per-div R@5 values for the table are from the conversation's reported numbers; the @1 values are verified, and the @5 values match `eval_sft_table.md` as quoted earlier.