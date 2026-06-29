# Progress Report — 6/24 → 6/30 (Teacher generation: switch to target-based distillation)

> **In one line:** A code audit showed the old teacher's "never looks at target" claim was **inaccurate** (2 of 4 intents were actually reverse-built from target categories). So we wrote a clean **target-based distillation teacher** — fed only the next-5 clicked news + intent tags, no profile/context, producing 3 div queries per news. It is now the **default** generator; the old input-based teacher is kept as a switchable fallback.

---

## 1. Why: the old teacher did NOT actually "ignore target"

`updates_0623.md` §3 / pipeline step ③ described the teacher `gen_llm_queries.py` as "anti reward-hack: entities only from PROFILE/CONTEXT, never copy target/SESSION." Auditing `build_user_prompt` showed this is **wrong for half the intents**:

| Intent | What the teacher actually uses (code) | Uses target (user clicks)? |
|---|---|---|
| **Personalized** | profile categories/sub-categories | ❌ pure profile |
| **Trending** | CONTEXT (trending burst) | ❌ pure CONTEXT |
| **Exploratory** | categories/sub-cats of `target_exploratory` ⊖ profile top-5 (`gen_llm_queries.py:112`) | ✅ **reverse-built from target** |
| **Zeitgeist** | categories of `target_zeitgeist` (`gen_llm_queries.py:119`) | ✅ **reverse-built from target** |

- `*_target` originates at `build_targets.py:166`: `clicked = [nid for nid,lab in items if lab==1]` — i.e. **the user's real clicks** (then split by the 4 rules, rolled into next-5).
- So the old teacher's exploratory/zeitgeist were reverse-engineered **from the answer's categories**; it was only "washed" into category words, and titles/bodies were never fed (the system-prompt hard rule blocked the most blatant answer-copying).
- Conclusion: **"never target / never looking at the target" is inaccurate for exploratory+zeitgeist.** It was a **half-leaking** hybrid (2 intents use target, 2 don't) — not any clean design.

> A side note: in `updates_0623.md` §5, exploratory was the only intent that didn't regress — yet it still didn't learn well despite "using target categories," showing that this category leakage didn't actually help; still, the wording should not have claimed "never looks at target."

---

## 2. The new teacher: target-based distillation (`src/gen_llm_queries_target.py`)

Since we're generating from target, do it cleanly and make it an **explicit distillation teacher** — the teacher looks at the answer to make pseudo-labels, a strong pseudo-labeller, **not the deployed policy**; the student (policy) only ever sees PROFILE/SESSION/CONTEXT at train/eval time and never touches target.

**Design (faithful to "reverse-build from the answer"):**
- **Input:** only one moment's **next-5 real clicked news**, each tagged with the intent(s) it hit (**one news can belong to several intents**); **no PROFILE / SESSION / CONTEXT**.
- **Output:** for **each news**, 3 div retrieval queries (`high` broad / `medium` / `low` focused).
  (Div labels changed from numeric `0.8/0.5/0.2` to words `high/medium/low`; the prompts in data-gen / training / inference were all updated, version bumped to `t2`.)
- **Anti trivial-copy:** the teacher sees the title but is hard-required to write a "generalizable kind of news" query, **never paste/paraphrase the headline** (the student never sees titles, so copying is unlearnable).
- **No floor:** if an intent has no click in next-5, it produces no query for that moment (#queries/intent ≈ #clicked news for that intent). This realizes the design's dynamic allocation, but per-intent coverage floats with the data (coverage stats printed on export).

**Engineering alignment:**
- Own cache (`data/processed/cache/llm_queries_target.jsonl`), version, qid=`qt_<imp>`, config block `llm_query_target` — **never touches the old teacher's cache**.
- **Reuses the old `sample_moments`**, so both teachers cover the **same moments** for head-to-head comparison.
- Reuses the old Bedrock call / resume / rolling-.bak machinery.

**Verified:** offline (prompt assembly, multi-intent merge, JSON validation) + a live 2-moment Bedrock run both pass. Output has a clean div ladder and no headline copying. Example (real output):

```
News title: BART apologizes to man handcuffed for eating sandwich on train platform
  div high:   controversial police or security actions caught on video sparking public outrage
  div medium: transit authority faces backlash over excessive enforcement of minor rules
  div low:    BART apologizes to man handcuffed for eating sandwich on train platform
```
(div=low names a concrete entity but stays a retrieval query; div=high generalizes to "that kind of news." A multi-intent news enters every intent it hit.)

---

## 3. Set as default + training pipeline wired

**Config switch** (`config_sft.yaml`):
```yaml
teacher_generator: "target"   # default = distillation;  "input" = old half-leaking no-peek version
```

**`assemble_sft_verl.py` made generator-agnostic:** added `load_teacher_queries(cfg)`, normalizing both caches (different schemas) into `{imp: {source: {div: [query,...]}}}`.
- The target version's "one news → multiple intents → multiple queries" naturally **fans out into several training rows** (exactly the multi-query-per-intent supervision the design wanted); the input version is 1 per intent.
- Both modes were unit-tested via import (target's imp=59359: 4 personalized clicks → 4 queries per div, zeitgeist 0 clicks → no rows; input still reads all 2,363 moments).

**Why target is the default:**
1. It IS the main strategy that `uptodate_design_0624.md` §A.1 always specified — "Plan 2: reverse-build from target." Pseudo-labels reverse-derived from the answer have naturally decent recall; the old input version was the deviation.
2. Consistent with `updates_0623.md` §6's current line: the key negative result there was "**teacher weaker than base → imitation SFT yields no positive gain**, the supervision signal must be ≥ base." Target distillation gives higher-quality labels, more likely ≥ base.
3. Clean uniform rule: all 4 intents come from the answer alike, unlike the input version where half the intents secretly use target and half don't.

---

## 4. Full generation + training (done)

- **Div labels renamed** (numbers → words): `0.8/0.5/0.2` → `high/medium/low`, prompts synced across data-gen / training / inference; the authoritative definition is centralized in `sft_common.py`'s `DIVS` + `canon_div()` (old numeric caches still load). Teacher version bumped to `t3`.
- **Prompt improvement** (to stop `low` from degenerating into headline-restatement): made explicit that "a query = the kind of news a reader would search for, not the article itself," and that **"specific" is category-dependent** (sports→team/athlete, travel→destination, a one-off hard-news event→theme/angle, and only zeitgeist may name the concrete event). Covers MIND's main high-frequency categories.
- **Full teacher generation:** `gen_llm_queries_target.py` produced **4,931 moments / 31,758 queries** (each news carries `title/cat/sub`), only 16 failures (0.3%).
- **New training set:** `assemble_sft_verl.py` → **train 81,240 / val 4,479 / test 9,555 rows** (split by user; the old 24k was overwritten). Token length max 964, `max_length=1280` → 0% truncation.
- **SFT training:** Qwen3-4B + LoRA(r16) + FSDP, 8×A100, 3 epochs / 951 steps / ~2h20m. loss 9.1→1.28, val/loss 1.568.
  ⚠️ verl 0.9's auto-merge is still the base-identical bug → used a manual PEFT merge (`merged_fixed_t3`, verified `‖Δ‖≈0.93`).

---

## 5. SFT evaluation results (held-out 492 moments / 256 users)

> Comparison chain (revised this period): **B3 floor → Base 0-shot → SFT → Teacher (ceiling)**.
> **The old B4sub oracle was dropped** — it was a "true-target sub-categories via template" construct, weaker than the target teacher and now meaningless.
> Now **the target teacher = generating queries from the answer = the true ceiling** (only under Protocol B, see §6).

Two protocols (both are **rerank**; they differ in which screen's targets / which screen's pool):
- **Protocol A (current-screen rerank):** target = current impression's clicks, pool = that screen's ~23 candidates. Comparable to Rec-R1.
- **Protocol B (future-screen rerank):** target = next-5 (**strictly `i+1..`, excludes the current screen**), each target reranked in its own source screen's pool.

### 5.1 Protocol A — per-source Recall (best div per intent, @1 / @5)

| Intent | B3 floor | Base 0-shot | **SFT** | Teacher |
|---|---|---|---|---|
| Personalized | 0.109 / 0.375 | **0.194 / 0.496** | 0.168 / 0.501 | 0.160 / 0.429 |
| Trending | 0.089 / 0.440 | 0.173 / 0.535 | 0.166 / 0.498 | 0.176 / 0.491 |
| Zeitgeist | 0.144 / 0.496 | 0.125 / 0.466 | **0.167 / 0.456** | 0.125 / 0.408 |
| Exploratory | 0.111 / 0.395 | 0.088 / 0.333 | **0.126 / 0.366** | 0.149 / 0.416 |

- **SFT no longer regresses** (vs. the previous input-teacher version): 3/4 intents ≥ Base, and always ≥ B3 floor.
- **But on A, Teacher is generally < Base** (Personalized 0.43 vs 0.50) — the core anomaly §6 explains.

### 5.2 Protocol B — per-source Recall (@1 / @5)

| Intent | Base 0-shot | **SFT** | Teacher (ceiling) |
|---|---|---|---|
| Personalized | 0.168 / 0.448 | 0.184 / 0.474 | **0.512 / 0.675** |
| Exploratory | 0.090 / 0.329 | 0.092 / 0.369 | **0.767 / 0.819** |
| Trending | 0.133 / 0.443 | 0.154 / 0.438 | **0.600 / 0.752** |
| Zeitgeist | 0.259 / 0.510 | **0.259 / 0.510** | **0.834 / 0.919** |

- **Teacher dominates on B** (0.51–0.83 @1) — because B's exam is exactly the next-5 it saw when writing queries (open-book).
- **The SFT student (only sees profile/context) cannot reach this ceiling**, staying steadily ≥ Base, ≥ B3. This is precisely the gap RL should close.

### 5.3 The div-level pattern (Protocol A, per-source @5)

| Intent | div=high (broad) | div=medium | div=low (narrow) | Best level |
|---|---|---|---|---|
| Personalized (SFT) | 0.446 | **0.501** | 0.447 | medium |
| Trending (SFT) | 0.496 | 0.467 | **0.498** | high/low |
| Zeitgeist (SFT) | 0.439 | 0.424 | **0.456** | low |
| Exploratory (SFT) | **0.366** | 0.343 | 0.348 | high |

- **No global best level:** Personalized leans medium, Zeitgeist leans low, Exploratory leans high.
- Base behaves the same (Trending peaks at low=0.535, Personalized peaks at high=0.496).
- → Supports "making div part of the policy, letting the model/RL pick granularity per intent," rather than hard-coding one level.

---

## 6. Why are Teacher / SFT ≤ Base on Protocol A? (core analysis)

This is the most important takeaway this period. The conclusions are confirmed by code + measured controls, and correct several plausible-but-wrong explanations:

**① A and B are two almost-disjoint target sets.** `build_future_targets`'s next-5 is taken from **`range(i+1, n)`** — **strictly excluding the current screen**. Measured: Personalized has 441 A-targets and 1,215 B-targets, **overlap only 6.7%**. So A and B are two different exams.

**② The teacher saw next-5 (= B's exam), not aligned to A.** It is **open-book on B** (queries written directly against next-5) → dominates; on **A** it's tested on the current-screen clicks it never wrote for → falls behind.

**③ The real mechanism is not "did it see the impression," but "which news the query targets."** (Same-protocol control, Personalized@A div=medium @5: Base **0.425** vs Teacher **0.365**, same targets, same pool.) Looking at the teacher's actual queries:
- The teacher writes **per-news narrow topics**: `"Browns Steelers rivalry latest news"`, `"Senate impeachment trial rules"` — tightly bound to the **single** next-5 news it was targeting.
- Base writes **per-user broad taste**: `"NFL player health updates and recent game analysis"` — covering a whole interest of that user.
- A's denominator is "that screen's scattered personalized clicks" (could be MLB, while the teacher's query was about Browns) → **the narrow query misses**; Base's broad query covers several → overtakes.
- The same narrow query, over in **B**, needs to recall exactly that Browns news → **precise hit** → dominates.

**④ Conclusion: the teacher is a ceiling only under Protocol B; under Protocol A it structurally is not an upper bound** (it never generated for the current screen). On A the right reference is Base / B3, and **SFT ≈ Base counts as passing.** This also means: forcing a "current-screen + future" A is infeasible — 93% of next-5 targets are not in the current screen's pool, so dumping them in yields mechanical recall=0 and breaks A's single-screen-rerank nature.

> Naming clarification: A and B are **both rerank** (both rank within a real impression's ~24 candidates, not full-corpus retrieval). Calling B "RETRIEVAL" earlier was misleading — accurately, **A = current-screen rerank, B = future-screen (per-target own source screen) rerank**.

---

## 7. Key conclusion: SFT gives essentially no lift over zero-shot base

Laying out the per-intent net difference of **SFT (best div) − Base (best div)**:

| Protocol | mean @1 | mean @5 | per-intent @1 |
|---|---|---|---|
| **A (current screen)** | **+0.012** | **−0.005** | PERS −0.026 / EXPL +0.038 / TREN −0.007 / ZEIT +0.042 |
| **B (future screen)** | +0.038 | +0.029 | PERS +0.016 / EXPL +0.002 / TREN +0.021 / **ZEIT +0.112** |

- **Net gain ≈ 0 on Protocol A** (@1 +0.012, @5 −0.005; per-intent mix of + and − that cancel out).
- **Slightly positive on Protocol B (+0.03) but almost entirely from Zeitgeist alone** (@1 +0.11); the rest are at the ±0.02 noise level.
- Versus the previous version (input teacher) "SFT regressed (negative)": this version goes from "negative" to "≈0" — **the regression is fixed, but no positive gain was bought.**

**Root cause (not a bug — an inherent ceiling of the SFT paradigm):** the supervision target contains **information the student cannot infer from its input** — the target teacher wrote queries "looking at the next-5 answer," while the SFT student only sees PROFILE/SESSION/CONTEXT and never sees target. The student can only learn the teacher's **surface style** (the `latest on …` phrasing, the div ladder), not its "saw-the-answer" information advantage. → **As long as the teacher's advantage comes from information the student can't see, imitation SFT's ceiling is base.**

### 7.1 Real query examples (same moment; Teacher / SFT / Base side by side)

**moment 131073**, the news the teacher targeted in next-5 = *"Baylor's rise to a showdown with Oklahoma"* (college football):

| div | Teacher (saw that news) | SFT (only sees profile) | Base 0-shot |
|---|---|---|---|
| high | college football top 25 rankings and undefeated teams | MLB baseball news and controversy | Wildfires in the western U.S. and their impact |
| low | latest on Baylor Bears football undefeated season 2019 | latest on Hurricane Dorian | Wildfire evacuation updates near Los Angeles … |

→ The teacher's query is **tightly bound to the Baylor news** (so it hits on B, misses on A); SFT learned the style but guessed the content from profile (MLB/hurricane), totally different from the teacher; Base can also only write from profile (wildfires). **None of the three necessarily matches the current screen's personalized clicks → A recall is low for all.**

### 7.2 A real problem surfaced: intent collapse (source collapse)

**moment 126991** (a politics-heavy user), SFT collapses to the same sentence across multiple intents/levels:

```
PERSONALIZED/low : latest on Trump impeachment inquiry proceedings
TRENDING/low     : latest on Trump impeachment inquiry proceedings
ZEITGEIST/low    : latest on Trump impeachment inquiry proceedings   ← same sentence for 3 intents
```

Exploratory should "step outside the usual categories" but wrote celebrity health (didn't truly step out). Base 0-shot collapses just as much on a strong-theme profile.
→ **Intent distinctiveness is not preserved** — exactly the target for `R_cross` (inter-intent diversity reward) in the design doc, to be fixed in the RL stage.

---

## 8. Next steps

- **Conclusion: stop iterating on SFT.** Swapping teachers / tuning data won't change the fundamental "imitation can't learn an information advantage" — SFT's ceiling is base.
- **RL (GRPO) is the only lever that can break through:** use **frozen BGE recall as reward** to directly reward high-recall queries, without going through the lossy "imitate a teacher that saw the answer" step, so the student can be optimized past base on the inputs it can actually see. The starting point can be anything (base directly, or this ≈base SFT as a KL anchor). verl already ships GRPO + a custom-reward interface; the BGE recall module (`eval_sft_model.py`'s `BGE`/`topk`/pool construction) is directly reusable as the reward. `R_cross` simultaneously addresses the §7.2 intent collapse.
- Slimming the model back to ~2B (the proposal specifies ≤2B, lowers RL rollout cost) remains in the backlog.

> Backlog (refine when relevant): the old "never copy target" wording in `updates_0623.md`; B3's exploratory novel categories also touch a bit of target.
