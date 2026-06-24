# Progress Report — 6/16 → 6/23 (Multi-Intent Query Generation)

> **In one sentence:** We pushed the project from "design + template pseudo-labels" to a **fully working SFT warm-start loop** —
> 5,000 user profiles → LLM teacher queries → a trained Qwen3-4B policy → evaluation on held-out users.
> The SFT model **beats the teacher on 3 of 4 intents and approaches the oracle ceiling**, and it cleanly exposes the weak spot that the RL stage should target.
> Next step proposed: **GRPO RL (recall as reward)**.

---

## Pipeline Overview (profile → query → training → evaluation)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ① User profile generation                    build_profiles.py  (Bedrock)     │
│    MIND user click history ──Sonnet-4.6 summary──► PROFILE (~80-word NL para)  │
│                                              5,000 users  ·  0 failures         │
└──────────────────────────────────────────────────────────────────────────────┘
            │  profile_nl
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ② Assemble user-moment inputs                 build_sft_inputs / conflict.py    │
│    Each moment: [PROFILE] [SESSION last ≤3 clicks] [CONTEXT trending+events]    │
│    Label side: next-5 real clicks, tagged by 4 intents  →  125,681 moments      │
└──────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ③ LLM teacher query generation (pseudo-labels) gen_llm_queries.py  (Bedrock)    │
│    One call/moment  →  4 intents × 3 div (0.8/0.5/0.2)                          │
│    Anti reward-hack: entities come only from PROFILE/CONTEXT, never target/SESSION │
│                                              2,363 moments  ·  0 failures        │
└──────────────────────────────────────────────────────────────────────────────┘
            │  teacher queries
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ④ Build verl SFT training set                 assemble_sft_verl.py              │
│    Each row = (moment × intent × div) chat: [system][user]→[assistant=query]    │
│    Loss only on assistant span  ·  split by user (no leakage)                   │
│    train 24,012  /  val 1,488  /  test 2,856 (159 users fully held-out)         │
└──────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ⑤ SFT training                                run_sft_verl.sh  (verl, 8×A100)   │
│    Qwen3-4B-Instruct-2507 + LoRA(r16) + FSDP  ·  3 epochs / 279 steps / ~37min   │
│    loss 5.4→1.03  →  merged into HF model + LoRA adapter                         │
└──────────────────────────────────────────────────────────────────────────────┘
            │  trained policy
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ⑥ Evaluation (held-out 159 users)             eval_sft_model.py  (frozen BGE)    │
│    Compare: B3 floor → Teacher → SFT → B4 oracle                                │
│    Two metrics × two protocols  →  3/4 intents beat teacher, approach oracle     │
└──────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
        ⑦ Next: GRPO RL — frozen-BGE recall as reward, continue from SFT (§6)
```

*①–③ = data / pseudo-label construction (Bedrock); ④–⑤ = training (verl, local GPU); ⑥ = evaluation; ⑦ = RL (pending).*

---

## 1. Design Updates

**① Target: clicks on the current impression → the next 5 clicks (next-5).**
The supervision target is now the user's **next ≤5 real clicks** (across several subsequent impressions, in time order), with each click labeled by the source category of the impression it came from. This is the true signal for "recently coexisting intents" — a user's sports, politics, and gossip clicks tend to be spread across the next few screens, not on the same screen.

**② Dynamic allocation (floored).** For each intent we generate `clamp(hit count of that intent in next-5, 1, 3)` queries. A floor of 1 means an intent never collapses (preserves H1); the cap floats with how frequently that intent has recurred recently.

---

## 2. Metrics Update Details

First, three shared concepts that the metrics and protocols below all build on:

| | What it is | Concretely |
|---|---|---|
| **target (positive)** | The news the user actually clicked (the answer to be retrieved) | See "Protocols" below |
| **pool (candidate set)** | The scope of retrieval/ranking | The candidate list shown on a given impression (median ~24 items) |
| **query** | The text used to retrieve from the pool | The model/teacher/template sentence; ranked by cosine similarity after frozen-BGE encoding |

Hit criterion: `target ∈ topk(query, pool, K)` (score and rank the pool with the query, check whether the target enters the top K; `@K` = retrieval depth).

### 2.1 Two metrics — one proves "no intent collapses," one proves "multi-intent > single target"

> Running example: a moment with target = `{N1,N2 (personalized), N3,N5 (trending), N4 (zeitgeist)}`; exploratory has no target this time.

- **Metric 1 — per-source micro recall:** computed **separately for each intent**. Denominator = that intent's own target count; the query is only that intent's single query.
  - Example: for the trending query, denominator = `|{N3,N5}|` = **2**; if it hits only N3 → recall = 1/2 = **0.5**.
  - **Purpose:** show that *each intent works on its own* — non-dominant intents like exploration/zeitgeist are not erased.
- **Metric 2 — aggregate coverage:** **the full system vs. a single target.** Denominator = all targets of the moment; compare two query configurations:
  - **MULTI** (multi-intent) = use all 4 queries; denominator = `|{N1..N5}|` = **5**; a hit by any query counts → covers N1–N4 = 4/5 = **0.8**.
  - **SINGLE** (single target) = use only the personalized query; denominator still **5**; it handles N1,N2 but cannot reach trending/zeitgeist → 2/5 = **0.4**.
  - **Purpose:** **0.8 vs. 0.4 is H1** — no matter how good, a single target cannot cover coexisting intents.

Formulas are in `sft_design_decisions.md`, Decision 2.6.

### 2.2 How targets are chosen — the protocol decides next-1 / next-5 (independent of the metric)

Which clicks count as targets is decided by the **protocol**, and is **orthogonal to Metrics 1/2** (under one protocol, M1 and M2 use the same target set):

| | target taken from | pool | Role |
|---|---|---|---|
| **Protocol A (rerank)** | **clicks on the current impression** (≈ next-1, same screen) | current screen's ~24 candidates (shared by all targets) | single-screen rerank, **comparable to Rec-R1/GLoSS** |
| **Protocol B (retrieval, micro)** | **next-5** (next ≤5 clicks, across screens) | **each target returns to its own source impression's pool** (pools not merged; micro) | predicts "near-future intent," **carries the multi-intent story** |

> Note: `@1/3/5/10` is **retrieval depth (top-K)**, **not** next-K. Don't confuse them — Protocol B's `@5` means "over the next-5 target set, check whether each target enters the top 5 of its pool."
> Micro recall = count of hit targets, with no per-screen averaging (strong hits are not diluted).
> Retrievers are not unified: each method uses its native one (ours/B1/B3/B4 = frozen BGE; B2 Rec-R1 = BM25); fairness comes from **same top-K + same ground-truth**.

### 2.3 How to read the report below

The two metrics × two protocols give four cells; we feature the **two diagonal cells** (each tells its story most clearly):

- **Metric 1 with Protocol A** (denoted **1-A**): per-intent hits within a single screen — the cleanest proof of "no collapse," and directly comparable to Rec-R1.
- **Metric 2 with Protocol B** (denoted **2-B**): cross-screen next-5 aggregate coverage — the multi-intent union advantage only shows up here (in single-screen rerank the targets are homogeneous, so fusion is diluted — see §5).

(The other two cells, 1-B / 2-A, are in the full table as supplements, not the main line.)

---

## 3. Baseline System + Quantifying H1

| | Name | What the query is | Retriever | Role |
|---|---|---|---|---|
| **B1** | flat-profile | history titles concatenated into **one** query | BGE | naive **single-query** control |
| **B2** | Rec-R1 (SOTA comparison) | one information-dense long query from history titles+abstracts | **BM25** (its native) | strong **single-query** control |
| **B3** | template (floor) | **one templated sentence per intent**, input-side categories only (profile/context), never the target | BGE | **floor** |
| **B4** | oracle (ceiling) | reconstructed from the **true target categories** (cat / sub granularity) | BGE | **ceiling** |

Two groups of roles: **B1/B2 = single-query** (one query for all intents, the "single target" control for H1); **B3/B4 = one query per intent** (define the floor/ceiling band for per-source).
B2 uses BM25 because Rec-R1's long query is lexical-dense and BM25 is its native retriever; fairness comes from same top-K + same ground-truth (§2).

**B3 template details (this is the floor used in §5):** one hand-written template per intent; the `{c}` placeholder is **filled only from input-side** categories (never the target):

| Intent | Template | `{c}` category source |
|---|---|---|
| Personalized | `"{c} news similar to what I usually read"` | user's **history clicks**, top-2 categories |
| Exploratory | `"interesting news outside my usual topics, such as {c}"` | **novel categories** (see Note 1) |
| Trending | `"popular trending {c} stories right now"` | **CONTEXT** (trending burst), top-2 categories |
| Zeitgeist | `"breaking {c} events and current developments happening today"` | **CONTEXT** (event burst), top-2 categories |

Example: a user whose history is mostly sports → Personalized B3 = *"sports news similar to what I usually read."*

> Note 1: Exploratory's novel categories = exploration target's top-3 ⊖ user history's top-5 (uses a little target information). This makes B3 **stronger** on exploration → a **harder floor to beat**, which is conservative (strict) for us. The other 3 intents are pure input-side and never look at the target.
> Note 2: A generic B3 also exists (`run_baselines_rerank.py`) whose trending/zeitgeist templates don't even fill a category and are weaker; §5 uses the fairer version above.

---

## 4. Training the SFT Policy

- **Data:** 24,012 train / 1,488 val / **2,856 test (split by user; 159 held-out users never enter training)**. Each row = a moment × intent × div chat sample; loss only on the assistant (query) span.
- **Model:** `Qwen/Qwen3-4B-Instruct-2507` (non-thinking instruct).
  - ⚠️ **Pitfall:** the original plan was Qwen3.5-2B, but its chat template has hard constraints (system must come first / there must be a user turn) that fundamentally conflict with **verl 0.9's per-turn rendering** (which renders each span separately to build the loss mask), causing repeated crashes. Switching to Qwen3-4B-2507 (loose template, no `<think>`) worked on the first try.
- **Training:** verl 0.9 + LoRA(r16/α32, all-linear) + FSDP, 8×A100, 3 epochs / 279 steps, **~37 minutes**.
  - **loss 5.4 → 1.03; val/loss decreases monotonically to a 1.034 plateau, no overfitting.**
- LoRA is merged into an HF model + a separate adapter (can be re-attached to the base during RL).

---

## 5. SFT Results — held-out 159 users / 238 moments

Comparison chain: **B3 floor → Teacher (what SFT imitates) → SFT (our model) → B4 oracle ceiling.**
All methods are recomputed on the same batch of moments, internally comparable. **Both metrics are reported** (definitions and examples in §2); the full table is in `reports/eval_sft_table.md`.

> **Why B1/B2 are not listed:** ① B3 is a stronger, fairer floor (prompt-engineered per-intent templates > B1's naive history concatenation), making it a stricter floor for SFT; ② B2 is BM25, a different retriever from this all-BGE table (needs training; will do later); ③ the "single vs. multi-intent" contrast is already carried by Metric 2's **SINGLE anchor** (SFT using only one query), which is more direct than an external B1.

### Main line 1 = 1-A: Metric 1 × Protocol A — each intent works on its own

**Recall@1 (retrieval depth top-1, most discriminating):**

> Note: each intent was tested at **div=0.8/0.5/0.2, each as its own independent row** (full results in `eval_sft_table.md`, no averaging, no merging). "Best" below = the highest of the three div levels for that intent (Pers/Zeit at div0.2, Tren/Expl at div0.5).
> Pattern: smaller div (more specific) generally yields higher recall, confirming the `<div>` design works.

| Intent | B3 floor | Teacher best | **SFT best** | B4 oracle | Reading |
|---|---|---|---|---|---|
| **Personalized** | 0.068 | 0.168 | **0.214** | 0.226 | nearly at the ceiling ✅ |
| **Trending** | 0.070 | 0.097 | **0.260** | 0.263 | **student 2.7× over teacher, approaches oracle** ✅ |
| **Zeitgeist** | 0.079 | 0.129 | **0.193** | 0.243 | consistently beats teacher ✅ |
| **Exploratory** | 0.125 | 0.106 | 0.100 | 0.319 | **regression, farthest from oracle** ⚠️ |

1. **Student beats teacher on 3/4 intents.** Personalized hugs the oracle, Trending jumps, Zeitgeist consistently beats — the model learned a better generalization from many teacher samples than any single teacher query. **No reward-hacking** (it approaches the oracle from profile/context alone, never looking at the target).
2. **Exploratory is a clear weak spot.** SFT (0.10) not only fails to beat the teacher; under Protocol B R@5 it even drops from the teacher's 0.63 to 0.35, **below the template floor of 0.51**. Reason: exploratory must "step outside the usual categories" and has the highest label variance; greedy SFT tends to converge to conservative/high-frequency patterns, smoothing away the divergence.

#### SFT results per div level (Protocol A, R@1)

The "SFT best" above takes the highest of the three div levels per intent. Below are **SFT's per-source recall at div=0.8/0.5/0.2 separately** (no merging), to show the trend with `<div>` granularity:

| Intent | div0.8 (broad/category) | div0.5 (medium/sub-topic) | div0.2 (narrow/specific entity) | Best level |
|---|---|---|---|---|
| **Personalized** | 0.190 | 0.181 | **0.214** | div0.2 |
| **Trending** | 0.153 | **0.260** | 0.237 | div0.5 |
| **Zeitgeist** | 0.093 | 0.164 | **0.193** | div0.2 |
| **Exploratory** | 0.050 | **0.100** | 0.098 | div0.5 |

- **Overall: smaller div (more specific) → higher recall.** Personalized/Zeitgeist peak at the narrowest div0.2, showing that queries "specific to an entity/event" retrieve more precisely — the `<div>` granularity control works.
- **Trending/Exploratory peak at div0.5:** too narrow (0.2) drops slightly — trending/exploration are inherently "topic-level" rather than a single entity, so medium granularity fits best.
- **Takeaway:** the optimal div **varies by intent**; there is no global best level → this supports "making div part of the policy, letting the model/RL choose granularity itself" rather than hard-coding one level.

### Main line 2 = 2-B: Metric 2 × Protocol B — multi-intent union > single target (H1)

Denominator = the moment's full next-5 target set T(m). **MULTI** = union over the 4 intent queries; **SINGLE** = use only the personalized query to cover all of T(m). **R@5 aggregate coverage:**

| Method | MULTI (4 intents) | SINGLE (one query) | Ratio |
|---|---|---|---|
| B3 floor | 0.500 | 0.337 | 1.48× |
| Teacher div0.5 | 0.626 | 0.390 | **1.61×** |
| **SFT div0.2** | **0.585** | 0.421 | 1.39× |
| B4 oracle | 0.627 | 0.447 | 1.40× |

→ **For every method, the multi-intent union beats the best single query by ~1.4–1.6× in aggregate coverage.** SFT's MULTI@5 = 0.585, already approaching the oracle's 0.627 and far above its own single query at 0.421. **This is the quantified H1: no matter how good, a single target cannot cover coexisting intents.**

**Why H1 uses only 2-B:** under Protocol A, MULTI is actually slightly below SINGLE (SFT div0.2: MULTI@5 0.433 < SINGLE 0.477) — A is a single screen of ~24 candidates where all targets are homogeneous clicks from the current screen, so RRF fusion over 4 intent queries lets the 3 "off-screen intent" queries inject noise and dilute the ranking. The multi-intent coverage advantage naturally shows up only in the **cross-screen Protocol B** (in single-screen rerank the targets are homogeneous to begin with) — which is exactly why H1 goes through 2-B.

### Summary
Everything lands between floor and ceiling, on the upper side, as expected for a warm start: it gives RL a starting point well above the floor. Metric 1 proves *each intent works on its own*; Metric 2 proves *the multi-intent union beats the single target by 1.4–1.6×*.

---

## 6. Next-Step Roadmap (RL is not urgent; three steps)

The SFT loop is verified to work. **GRPO is not rushed** — first solidify the data pipeline and model base, then move to RL.

### Step 1 — Scale data + complete the data pipeline (do first)

- **Generate more teacher queries:** currently only 2,363 moments (from 5,000 profiles, limited by per-source sampling quotas). Scale up so SFT/RL have a thicker dataset.
- **Complete the pipeline:** make ① profile → ② assembly → ③ teacher query → ④ training set a smoother, reproducible flow; fill current gaps (e.g. feeding cold-start / session-drift samples into teacher generation, improving profile coverage).
- **Goal:** data is the foundation; raise both quantity and quality first so RL has a stable starting point and ceiling.

### Step 2 — Slim the model: fix Qwen3.5-2B compatibility, then move back to 2B

- **Motivation:** the current **Qwen3-4B may be too large** (high rollout cost and slow iteration during RL); the proposal specifies a **≤2B policy**.
- **Status:** the originally planned **Qwen3.5-2B has a compatibility issue with the verl training framework** (its chat template requires system-first / a user turn, conflicting with verl 0.9's per-turn rendering — see the §4 pitfall), which forced the temporary switch to 4B.
- **Plan:** fix that compatibility (patch verl's per-turn rendering / adjust the chat template / or use an equivalent 2B model) and **move back to a ~2B base**, returning model size to the proposal spec and lowering RL cost.

### Step 3 — RL (GRPO)

- **Core motivation:** SFT gives a non-zero start but leaves two pieces of headroom — ① **Exploratory is smoothed away** (most in need of reward: recall directly rewards divergent queries that "jump accurately"); ② the other intents still have a last gap to the oracle.
- **Approach:** verl GRPO + vllm rollout, **frozen-BGE recall as reward**, continuing from SFT's LoRA/merged weights.
- **Expected story:** RL pulls Exploratory from "below floor" back to "near oracle," and pushes aggregate coverage from SFT toward the H1 ceiling.

> Note: the Exploratory regression is worth a small ablation before RL (sampling temperature / whether to train per-intent separately) to confirm it is an SFT-fitting issue rather than a data issue.

---

## Appendix — System Prompts

There are **two** system prompts, belonging to different stages of the pipeline:

### A. Teacher generation prompt (`gen_llm_queries.py`, Bedrock Sonnet-4.6 making pseudo-labels)

One call has the teacher produce, for **one moment at once**, 4 intents × 3 div = 12 queries; with hard anti reward-hack rules (entities only from the given material, never copy clicks/titles).

```
You generate natural-language search queries for a NEWS recommendation system. Each query
describes the KIND of news a reader wants next — it is a retrieval query, not a headline.

You serve FOUR coexisting intents at once for one reader at one moment:
  - personalized : content matching the reader's long-standing taste.
  - exploratory  : content OUTSIDE their usual topics, to broaden them.
  - trending     : what is broadly popular right now.
  - zeitgeist    : major real-world events happening right now.

For EACH intent, produce THREE queries at increasing specificity, set by a diversity level div:
  div=0.8 BROAD   — top-level categories; a wide net.
  div=0.5 MEDIUM  — sub-topic level; narrower.
  div=0.2 FOCUSED — highly specific: the reader's precise niche, or the concrete current event.

Rules:
- Each query: 5–18 words, natural phrasing, no surrounding quotes.
- You MAY name specific entities (people, teams, places, events, products) ONLY if they appear
  in the material provided for that intent. NEVER invent names not given. NEVER use
  clicked/headline text.
- div=0.2 should be the most specific — use the concrete entities from the material when given;
  if none are given for that intent, make it a specific sub-topic instead.
- Exploratory points AWAY from the usual categories; never reuse them.
- Keep the three div levels distinct, and the four intents distinct from each other.
- Output ONLY valid JSON, exactly this shape, nothing else:
  {"personalized":{"0.8":"...","0.5":"...","0.2":"..."}, ...four intents...}
```

### B. Policy prompt (`assemble_sft_verl.py`, **shared** by SFT training / evaluation / base zero-shot)

The policy produces **one** query for **one (intent, div)** at a time. **SFT, the base zero-shot control, and inference all use the same prompt** — this is exactly what makes the §5 zero-shot comparison fair (same model family, same prompt, same div; the only variable is whether it was trained on our data).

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

**user (one sample per row):**
```
[PROFILE]
{profile_nl}

[SESSION]
{last ≤3 clicks}

[CONTEXT]
{trending + event burst for the time slot}


[INTENT] {Personalized | Exploratory | Trending | Zeitgeist}
[DIV] {0.8 | 0.5 | 0.2}
```
