"""Summarize the thinking-vs-control A/B into one comparison report.

The headline delta conflates two different failure modes, so this separates them:

  * **as-scored** — the number the protocol reports. A generation whose answer cannot be parsed is
    scored 0 and stays in the denominator, exactly as in training.
  * **conditional** — the mean over the rows that *did* parse, i.e. `as_scored / parse_rate`. This is
    exact rather than an estimate, because unparsed rows contribute exactly 0.0 to the sum, so
    dividing by the parse rate removes them from both numerator and denominator.

The gap between the two answers the question the headline cannot: did reasoning produce *worse
queries*, or did it knock a format-locked policy off the `<answer>` format it was RL'd into?

Caveat on precision: parse rates are read back from the rendered markdown, where MIND carries 3
decimals and Amazon/ESCI carry 2, so conditional values inherit that rounding (±0.005 relative on the
2-decimal tables). It is a decomposition, not a fourth-decimal measurement.
"""
from __future__ import annotations

import re
from pathlib import Path

# (dataset, per-intent row order, index of the NDCG@10 column, index of the parse column).
# Sample size is deliberately NOT here: the two experiments that consume this run at
# different sizes (512/400 induced, 256/200 native), so each script owns its own.
SPECS = {
    "MIND (news)": dict(
        intents=["personalized", "exploratory", "trending", "zeitgeist"],
        ndcg_col=1, parse_col=4, published=0.438),
    "Amazon Beauty": dict(
        intents=["personalized", "complementary", "trending", "brand_loyalty"],
        ndcg_col=1, parse_col=9, published=0.039),
    "ESCI (search)": dict(
        intents=["exact", "substitute", "complement"],
        ndcg_col=1, parse_col=9, published=0.264),
}
FILES = {"MIND (news)": "mind", "Amazon Beauty": "amazon", "ESCI (search)": "esci"}


def read_rows(path: Path, spec: dict) -> dict:
    """Pull {intent: (ndcg@10, parse_rate)} out of a rendered eval report."""
    out = {}
    for line in path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in spec["intents"]:
            out[cells[0]] = (float(cells[spec["ndcg_col"]]), float(cells[spec["parse_col"]]))
    missing = set(spec["intents"]) - set(out)
    if missing:
        raise SystemExit(f"{path}: missing intents {sorted(missing)}")
    return out


def trace_note(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.startswith("- Thinking:"):
            return line[len("- Thinking:"):].strip()
    return ""


def main() -> None:
    root = Path("reports/thinking")
    out = ["# Does thinking help? — trained policies, three datasets", "",
           "Both arms re-run through the identical harness, sample and parser; they differ only in the",
           "induced reasoning phase and the token budget (384 → 2048). Control reproduces the published",
           "numbers, which is what licenses reading the deltas.", "",
           "**These policies have no thinking mode to switch on.** All three are GRPO'd from",
           "`Qwen3-4B-Instruct-2507`, the non-thinking half of the 2507 split, whose chat template has no",
           "`enable_thinking` variable at all — the kwarg every eval script passes has always been dropped",
           "silently. `--thinking` therefore *induces* reasoning: an explicit instruction plus a `<think>`",
           "seed on the response. Neither half works alone (prefix alone strips the `<answer>` wrapper and",
           "scores 0/16; instruction alone is ignored), so this is the weakest intervention that produces a",
           "real trace. See `src/thinking_eval.py`.", "",
           "## MACRO NDCG@10", "",
           "| Dataset | published | control | thinking | Δ as-scored | control (parsed only) | thinking (parsed only) | Δ conditional |",
           "|---|---|---|---|---|---|---|---|"]

    detail = []
    for name, spec in SPECS.items():
        stem = FILES[name]
        c = read_rows(root / f"{stem}_control.md", spec)
        t = read_rows(root / f"{stem}_thinking.md", spec)
        cm = sum(c[i][0] for i in spec["intents"]) / len(spec["intents"])
        tm = sum(t[i][0] for i in spec["intents"]) / len(spec["intents"])
        cc = sum(c[i][0] / c[i][1] for i in spec["intents"]) / len(spec["intents"])
        tc = sum(t[i][0] / t[i][1] for i in spec["intents"]) / len(spec["intents"])
        out.append(f"| **{name}** | {spec['published']:.3f} | {cm:.4f} | {tm:.4f} | "
                   f"**{tm - cm:+.4f}** | {cc:.4f} | {tc:.4f} | **{tc - cc:+.4f}** |")

        detail.append(f"\n### {name}\n")
        detail.append(f"- trace: {trace_note(root / f'{stem}_thinking.md')}\n")
        detail.append("| intent | control | thinking | Δ | control parse | thinking parse | "
                      "control (parsed only) | thinking (parsed only) | Δ conditional |")
        detail.append("|---|---|---|---|---|---|---|---|---|")
        for i in spec["intents"]:
            cn, cp = c[i]
            tn, tp = t[i]
            detail.append(f"| {i} | {cn:.4f} | {tn:.4f} | {tn - cn:+.4f} | {cp:.3f} | {tp:.3f} | "
                          f"{cn / cp:.4f} | {tn / tp:.4f} | {tn / tp - cn / cp:+.4f} |")

    out += ["", "*published* = the number in MIDTERM §5; *control* = this run's reproduction.",
            "*parsed only* = mean over rows whose answer parsed (`as-scored ÷ parse rate`); unparsed",
            "rows score exactly 0, so this is an exact decomposition, subject to the parse-rate rounding",
            "in the source tables.", "",
            "## Reading",
            "",
            "**Thinking does not help any of the three. It costs `0.012`-`0.052` MACRO as scored.** There is",
            "no configuration here that improves on the trained control.",
            "",
            "**On MIND and ESCI almost the entire loss is format drift, not worse retrieval.** Conditioning",
            "on the rows that parsed shrinks the gap from `-0.052` to `-0.005` (MIND) and `-0.045` to",
            "`-0.005` (ESCI) — that is, ~90% of the headline damage is the policy dropping the `<answer>`",
            "wrapper it was RL'd into, not writing worse queries. Parse rate is what moves: MIND",
            "`0.998 → 0.824` on Personalized, ESCI `1.000 → 0.790` on Exact. Reasoning is simply off-policy",
            "for a checkpoint trained to answer immediately, and the format is the first thing to break.",
            "",
            "**On Amazon Beauty the loss is real.** Conditional Δ is `-0.0101` on a base of `0.0384`, a 26%",
            "relative drop that survives the format correction, concentrated in Complementary (`-0.019`,",
            "-64% relative) and Brand-loyalty (`-0.023`, -29%). These are the two intents whose whole job is",
            "to *leave* the obvious neighbourhood of the purchase history; deliberating appears to talk the",
            "policy back toward the literal recent purchase.",
            "",
            "**The two intents that do gain are the diagnostic.** Amazon Personalized (`+0.0041`, +13%",
            "relative) and MIND Exploratory (`+0.0156`) are the only conditional improvements. Both reward",
            "picking the right *item* out of a field of near-misses, which is what deliberation is good at;",
            "the intents it hurts reward *breadth*, and a reasoned query converges instead of widening.",
            "",
            "**Extending the token budget on its own buys nothing.** The control arm at 384 tokens is",
            "essentially never truncated (MIND parse `0.994`-`1.000`), so the budget was not binding before.",
            "The extension to 2048 is a prerequisite for thinking, not an independent lever: it only stops a",
            "~700-token trace from being cut off and scored 0.",
            "",
            "**Caveat on what this does and does not test.** This measures induced reasoning on policies",
            "*trained without it*, which is the honest reading of \"turn thinking on for our checkpoints\" —",
            "there is no other kind available for these weights. It does not test a natively-trained",
            "reasoner. `Qwen3-4B-Thinking-2507` is cached locally and would answer whether the task benefits",
            "from reasoning *at all*, but it is a different base model, so against our checkpoints it would",
            "confound reasoning with training and is not run here.", ""] + detail + [""]
    dst = Path("reports/thinking/SUMMARY.md")
    dst.write_text("\n".join(out))
    print("\n".join(out))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
