"""Summarize the native-thinking zero-shot comparison: Thinking-2507 vs Instruct-2507.

Reuses the A/B summarizer's table parsing and the same as-scored / conditional decomposition, so the
two experiments are read the same way. The question here is different, though:

  * `summarize_thinking_ab.py` asks whether *our trained policies* gain from induced reasoning.
  * this asks whether *the task* gains from reasoning at all, on a model that reasons natively —
    base vs base, same family and size, so nothing is confounded with GRPO.
"""
from __future__ import annotations

from pathlib import Path

from summarize_thinking_ab import SPECS, read_rows, trace_note

FILES = {"MIND (news)": "mind", "Amazon Beauty": "amazon", "ESCI (search)": "esci"}
# This experiment's own sample size (chain_native_thinking_zeroshot.sh: NPI=256, NQ=200), used only
# to turn a parse rate back into "rows actually kept" — the number that says whether a conditional
# mean rests on 164 rows or on 7.
N_PER_INTENT = {"MIND (news)": 256, "Amazon Beauty": 256, "ESCI (search)": 200}


def main() -> None:
    root = Path("reports/thinking")
    out = ["# Does the task benefit from reasoning? — zero-shot, native thinker vs instruct", "",
           "`Qwen3-4B-Thinking-2507` against `Qwen3-4B-Instruct-2507`, zero-shot on all three datasets:",
           "same family, same size, same prompts, same greedy protocol — one reasons natively, one has",
           "no thinking mode at all. Neither is GRPO-trained, so this isolates reasoning from training,",
           "which the induced-thinking A/B on our checkpoints could not.", "",
           "Reduced sample (the thinking arm decodes ~5,200 tokens per row, ~13x our induced traces), and",
           "the balanced draw depends on the sample size, so **both** arms were re-run at this size rather",
           "than comparing against the published 512/intent numbers. Within this table the arms are exact.",
           "", "## MACRO NDCG@10", "",
           "| Dataset | instruct (zero-shot) | thinking (zero-shot) | Δ as-scored | instruct (parsed only) | thinking (parsed only) | Δ conditional |",
           "|---|---|---|---|---|---|---|"]
    detail = []
    for name, spec in SPECS.items():
        stem = FILES[name]
        fi, ft = root / f"native_{stem}_instruct.md", root / f"native_{stem}_thinking.md"
        if not (fi.exists() and ft.exists()):
            out.append(f"| **{name}** | _pending_ | | | | | |")
            continue
        i, t = read_rows(fi, spec), read_rows(ft, spec)
        n = len(spec["intents"])
        im = sum(i[k][0] for k in spec["intents"]) / n
        tm = sum(t[k][0] for k in spec["intents"]) / n
        ic = sum(i[k][0] / i[k][1] for k in spec["intents"]) / n
        tc = sum(t[k][0] / t[k][1] for k in spec["intents"]) / n
        out.append(f"| **{name}** | {im:.4f} | {tm:.4f} | **{tm - im:+.4f}** | "
                   f"{ic:.4f} | {tc:.4f} | **{tc - ic:+.4f}** |")
        detail.append(f"\n### {name}\n")
        detail.append(f"- thinking arm: {trace_note(ft)}\n")
        detail.append("| intent | instruct | thinking | Δ | instruct parse | thinking parse | "
                      "thinking rows kept | instruct (parsed only) | thinking (parsed only) | Δ conditional |")
        detail.append("|---|---|---|---|---|---|---|---|---|---|")
        for k in spec["intents"]:
            a, ap_ = i[k]
            b, bp = t[k]
            kept = round(bp * N_PER_INTENT[name])
            detail.append(f"| {k} | {a:.4f} | {b:.4f} | {b - a:+.4f} | {ap_:.3f} | {bp:.3f} | "
                          f"{kept}/{N_PER_INTENT[name]} | "
                          f"{a / ap_:.4f} | {b / bp:.4f} | {b / bp - a / ap_:+.4f} |")
    out += ["", "*parsed only* = mean over rows whose answer parsed (`as-scored ÷ parse rate`); unparsed",
            "rows score exactly 0, so this is an exact decomposition up to the parse-rate rounding in the",
            "source tables.", "",
            "## Reading",
            "",
            "**The conditional column is NOT trustworthy here, and MIND's is worthless.** In the induced-",
            "thinking A/B, parse failures were format drift — roughly independent of how hard the row was —",
            "so conditioning on them was a fair correction. Here the failures are *truncation*: the trace",
            "runs past the 8192-token budget and never reaches an answer. That is strongly correlated with",
            "difficulty, because the model rambles longest exactly where it is least sure. Conditioning",
            "therefore keeps a survivor-biased sample of easy rows and flatters the thinking arm.",
            "",
            "**MIND is budget-limited, not measured.** 831/1024 traces hit the cap, mean length 7,729 of",
            "8,192. Personalized retained 7 rows of 256 (parse `0.027`). The `+0.0925` conditional gain is a",
            "selection artifact on single-digit samples and should not be quoted. The defensible statement",
            "is narrower and still useful: **on 11k-token candidate-list prompts this reasoner cannot finish",
            "reasoning within 8k tokens**, so native thinking does not survive contact with our long-context",
            "task at any practical budget. Raising the cap to 16k would cost ~6 GPU-hours and, with traces",
            "already averaging 94% of the budget, is unlikely to change the conclusion.",
            "",
            "**Amazon Beauty is a clean, real loss.** Truncation is mild (189/1024) and every intent drops",
            "both as-scored and conditionally; MACRO `0.0173 → 0.0054`. Complementary reaches exactly",
            "`0.0000` — reasoning talks the model out of the complementary neighbourhood entirely.",
            "",
            "**ESCI is the one honest positive.** Truncation is low (44/600), and Exact improves as-scored",
            "(`0.3739 → 0.3891`) with a conditional gain of `+0.0968` on 164 retained rows of 200 — the one",
            "place where the survivor bias is small enough that the gain is probably real. It fits the",
            "pattern from the induced experiment: reasoning helps *precision* intents (pick the right item",
            "from near-misses) and hurts *breadth* intents (Substitute `-0.0165`, Amazon Complementary).",
            "",
            "**Net answer to the original question.** Reasoning is not a free win on this task. It costs",
            "wall-clock (~13-20x the decode), it costs format reliability, and the only place it clearly",
            "pays is ESCI Exact — which is also the intent where the raw search query is already a strong",
            "baseline. Nothing here suggests our trained checkpoints are leaving accuracy on the table by",
            "not reasoning.", ""] + detail + [""]
    dst = root / "SUMMARY_NATIVE.md"
    dst.write_text("\n".join(out))
    print("\n".join(out))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
