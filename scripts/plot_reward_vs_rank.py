#!/usr/bin/env python3
"""Reward as a function of the target's rank — the figure behind H3 (§4.1).

Plots our full-catalog reward `0.6·NDCG@k + 0.4·global_rank` against the rank of a single positive
in a catalog of N, next to the pure-NDCG@k reward it replaces. The point of the figure is the region
past the cutoff: pure NDCG@k is identically zero for every rank > k, so a rollout that lands at rank
501 is indistinguishable from one at rank 100,000 and there is no gradient — which is the regime that
dominates large-catalog cold-start. The global-rank term stays continuous over the whole pool.

Emits light and dark PNG + SVG, and the underlying numbers as CSV (the table view).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots 1-3 of the reference palette, in fixed order (validated all-pairs, both modes).
THEME = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e6e5e1",
                  s1="#2a78d6", s2="#eb6834", s3="#1baf7a"),
    "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", grid="#33322f",
                 s1="#3987e5", s2="#d95926", s3="#199e70"),
}

NDCG_W, RANK_W = 0.6, 0.4


def curves(n: int, k: int, ranks: np.ndarray) -> dict[str, np.ndarray]:
    ndcg = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
    grank = 1.0 - (ranks - 1.0) / (n - 1.0)
    return {"ndcg": ndcg, "grank": grank,
            "ours": NDCG_W * ndcg + RANK_W * grank,
            "pure": ndcg}


def draw(mode: str, n: int, k: int, out_stem: Path, domain: str = "", fmt_w: float = 0.02) -> None:
    c = THEME[mode]
    ranks = np.unique(np.concatenate([
        np.arange(1, 1001), np.geomspace(1, n, 4000).astype(np.int64), [k, k + 1, n]]))
    ranks = ranks[(ranks >= 1) & (ranks <= n)].astype(np.float64)
    cv = curves(n, k, ranks)

    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=220)
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])

    ax.grid(True, which="major", color=c["grid"], linewidth=0.8, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["grid"])
        ax.spines[side].set_linewidth(0.8)

    # The cutoff, drawn as recessive context rather than a fourth series.
    ax.axvline(k, color=c["ink2"], linewidth=0.8, linestyle=(0, (4, 3)), alpha=0.55, zorder=1)
    ax.axvspan(k, n, color=c["ink2"], alpha=0.045, lw=0, zorder=0)

    # Two series only. A third line for the global-rank term alone would sit exactly under `ours`
    # everywhere past the cutoff (there they are the same function) and read as a vanishing series;
    # the label below says it instead.
    ax.plot(ranks, cv["pure"], color=c["s2"], lw=2.0, solid_joinstyle="round",
            solid_capstyle="round", zorder=3, label=f"pure NDCG@{k}  (what we replaced)")
    ax.plot(ranks, cv["ours"], color=c["s1"], lw=2.0, solid_joinstyle="round",
            solid_capstyle="round", zorder=4, label=f"ours:  0.6·NDCG@{k} + 0.4·global-rank")

    ax.set_xscale("log")
    ax.set_xlim(1, n)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xlabel("rank of the target in the catalog  (log scale)", color=c["ink2"], fontsize=10)
    ax.set_ylabel("reward", color=c["ink2"], fontsize=10)
    ax.tick_params(colors=c["ink2"], labelsize=9, length=0)
    # Ticks are decades that fit the actual pool, plus the cutoff, so this works for MIND's 23-item
    # pool as well as ESCI's 205k catalog.
    decades = [d for d in (1, 10, 100, 1_000, 10_000, 100_000) if d <= n]
    ticks = sorted({*decades, k, n})
    # Drop any decade that would sit under the k or N label. N's label is the widest on the axis
    # ("205,594"), so it needs a wider exclusion zone than k's.
    ticks = [t for t in ticks
             if t in (1, k, n)
             or (abs(math.log10(t / k)) > 0.22 and abs(math.log10(t / n)) > 0.45)]
    fmt = lambda v: (f"{v // 1000}k" if v >= 10_000 and v % 1000 == 0 else f"{v:,}")
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt(int(t)) for t in ticks])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Selective direct labels: the cliff, and the floor that kills pure NDCG.
    cliff_hi = NDCG_W * (1.0 / math.log2(k + 1)) + RANK_W * (1 - (k - 1) / (n - 1))
    cliff_lo = RANK_W * (1 - (k + 1 - 1) / (n - 1))
    ax.plot([k, k], [cliff_lo, cliff_hi], color=c["s1"], lw=2.0, zorder=4)
    for y in (cliff_hi, cliff_lo):
        ax.plot([k], [y], "o", ms=5.5, color=c["s1"], mec=c["surface"], mew=2.0, zorder=5)
    # Callouts are placed as log-space fractions of the post-cutoff region. When that region is too
    # narrow to hold a sentence (MIND: k=10 of N=23, barely a third of a decade) the on-plot prose
    # would sit on top of the curves, so it moves to the caption instead and only the cliff is
    # labelled in place.
    span = math.log10(n / k)
    at = lambda frac: k * 10 ** (span * frac)
    roomy = span >= 1.0
    ax.annotate(f"cutoff cliff  −{cliff_hi - cliff_lo:.3f}", xy=(k, cliff_hi),
                xytext=(at(0.17 if roomy else 0.12), min(0.62, cliff_hi + 0.15)), color=c["ink"],
                fontsize=8.5, va="center",
                arrowprops=dict(arrowstyle="-", color=c["ink2"], lw=0.8, alpha=0.7,
                                shrinkA=2, shrinkB=3))
    if roomy:
        # Both prose blocks start just right of the cutoff line, positioned in *axes* fractions. A
        # data-coordinate fraction of the post-cutoff region is not portable: the same rank lands
        # further right on a narrower log axis, which overflowed the right spine on Beauty (4.6
        # decades) while fitting on ESCI (5.3). Right-aligning instead put the text on the blue tail.
        x0 = math.log10(k) / math.log10(n) + 0.025
        ay = lambda y: (y - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
        # Short, no leader: inside the shaded band the orange curve is flat at zero and is the only
        # thing there, so sitting the label just above it identifies it. The two-line version of this
        # ran into the descending blue tail on Beauty (only 4.6 decades past the cutoff) and, moved
        # left of the cutoff, overflowed the left spine — the numeric comparison is in the caption.
        ax.text(x0, ay(0.035), "pure NDCG is flat zero here — no gradient",
                transform=ax.transAxes, color=c["ink"], fontsize=8.5, ha="left", va="bottom")
        # No leader needed: inside the shaded post-cutoff region `ours` is the only curve, so sitting
        # the label just above its plateau identifies it without a line crossing the plot.
        ax.text(x0, ay(RANK_W + 0.037), transform=ax.transAxes,
                s="past the cutoff this is the global-rank term alone —\n"
                  "still informative all the way down the catalog",
                color=c["ink"], fontsize=8.5, ha="left", va="bottom")

    ax.set_title("A dense reward keeps a gradient where truncated NDCG has none",
                 color=c["ink"], fontsize=11.5, loc="left", pad=26)
    where = f"{domain}: " if domain else ""
    sub = (f"{where}single positive, catalog N = {n:,}, cutoff k = {k}   ·   "
           f"the +{fmt_w:g} format term is omitted")
    if roomy:
        sub += (f"\nunder pure NDCG@{k} a rollout at rank {k + 1} scores exactly what one at rank "
                f"{int(round(at(0.72))):,} scores: zero")
    else:
        sub += (f"\nshaded: past the cutoff, pure NDCG@{k} is flat zero for every rank > {k} while "
                f"ours keeps falling with the global-rank term")
    ax.text(0, 1.015, sub, transform=ax.transAxes, color=c["ink2"], fontsize=8.5, va="bottom")

    leg = ax.legend(loc="upper right", frameon=False, fontsize=9, handlelength=1.8,
                    labelcolor=c["ink2"], borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_color(c["ink2"])

    fig.tight_layout()
    for ext in ("png", "svg"):
        p = out_stem.with_name(f"{out_stem.name}{'' if mode == 'light' else '_dark'}.{ext}")
        fig.savefig(p, facecolor=c["surface"], bbox_inches="tight")
        print(f"wrote {p}")
    plt.close(fig)


def write_csv(n: int, k: int, out: Path) -> None:
    rows = sorted({r for r in [1, 2, 3, 5, 10, 20, 50, 100, 200, k, k + 1, 1000, 2000, 5000,
                               10_000, 20_000, 50_000, 100_000, n] if 1 <= r <= n})
    cv = curves(n, k, np.asarray(rows, dtype=np.float64))
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", f"ndcg@{k}", "global_rank", "reward_ours", "reward_pure_ndcg"])
        for i, r in enumerate(rows):
            w.writerow([r, f"{cv['ndcg'][i]:.4f}", f"{cv['grank'][i]:.4f}",
                        f"{cv['ours'][i]:.4f}", f"{cv['pure'][i]:.4f}"])
    print(f"wrote {out}")


# The three domains as actually configured, so the figures cannot drift from the reward code:
#   MIND      src/compute_mind_*_reward.py       NDCG@10,  ~23-candidate impression pool, format 0.01
#   Beauty    src/compute_amazon_multi_intent_reward.py   NDCG@500, 43,982 items,  format 0.02
#   ESCI      src/compute_esci_multi_intent_reward.py     NDCG@500, 205,594 items, format 0.02
DOMAINS = {
    "mind": dict(n=23, k=10, fmt_w=0.01, label="MIND (news)",
                 out="reports/figures/reward_vs_rank_mind"),
    "beauty": dict(n=43_982, k=500, fmt_w=0.02, label="Amazon Beauty",
                   out="reports/figures/reward_vs_rank_beauty"),
    "esci": dict(n=205_594, k=500, fmt_w=0.02, label="Amazon ESCI",
                 out="reports/figures/reward_vs_rank"),
}


def render(n: int, k: int, out: str, label: str = "", fmt_w: float = 0.02) -> None:
    stem = Path(out)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        draw(mode, n, k, stem, domain=label, fmt_w=fmt_w)
    write_csv(n, k, stem.with_name(stem.name + ".csv"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=sorted(DOMAINS), help="render one configured domain")
    ap.add_argument("--all", action="store_true", help="render all three domains")
    ap.add_argument("-n", "--catalog", type=int, default=205_594, help="catalog size (ESCI default)")
    ap.add_argument("-k", "--cutoff", type=int, default=500)
    ap.add_argument("--format-weight", type=float, default=0.02)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="reports/figures/reward_vs_rank")
    args = ap.parse_args()

    if args.all or args.domain:
        keys = sorted(DOMAINS) if args.all else [args.domain]
        for key in keys:
            d = DOMAINS[key]
            render(d["n"], d["k"], d["out"], d["label"], d["fmt_w"])
        return
    render(args.catalog, args.cutoff, args.out, args.label, args.format_weight)


if __name__ == "__main__":
    main()
