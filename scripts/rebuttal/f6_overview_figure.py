"""F6 — the Figure 1 the submission references three times and does not contain.

Draws `paper/figs/overview.pdf` (and .png) to the caption already written in `paper/main.tex`:
(a) single-query retrieval collapsing coexisting intents into one embedding and one ranking;
(b) INTENT-Q issuing one query, one retrieval and one reward per intent from shared weights.

Two full-width rows rather than two half-width panels: both rows run the same left-to-right
pipeline (context -> policy -> query -> frozen retriever -> embedding space -> ranked list), so the
only visual difference between them is the one the paper is about — how many paths there are. The
prose lives in the caption, not on the canvas.

The catalogue scatter is a 2D stand-in with four separated regions; the point of it is that in (a)
one star lands in one region and the whole ranked list is that colour, while in (b) four stars land
in four regions and each list is its own.

Colours: categorical slots 1-4 of the reference palette, validated for CVD separation (worst
adjacent pair dE 9.1 protan / 22.9 normal). Every lane is also directly labelled, so identity never
rests on colour alone — the relief the palette's contrast WARN requires.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path("/home/ubuntu/Project")
OUT = ROOT / "paper/figs"

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]      # categorical slots 1-4
INK, INK2, MUTED, GREY, SURF = "#0b0b0b", "#52514e", "#9a9892", "#dcdbd6", "#ffffff"
INTENTS = ["Personalized", "Complementary", "Trending", "Brand-loyal"]

# shared column geometry, so both rows line up
X_CTX, W_CTX = 0.030, 0.082
X_PI, W_PI = 0.186, 0.062
X_Q, W_Q = 0.268, 0.080
X_E, W_E = 0.392, 0.036
X_SP, W_SP = 0.470, 0.190
X_LIST = 0.700


def box(ax, x, y, w, h, label, *, fc=SURF, ec=INK2, fs=7.4, lw=0.9, tc=INK, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010", fc=fc, ec=ec, lw=lw,
                                zorder=3))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=tc,
            zorder=4, weight=weight, linespacing=1.3)


def arrow(ax, p, q, *, c=INK2, lw=1.0, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_width=0.30,head_length=0.50",
                                 mutation_scale=8.0, color=c, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2,
                                 shrinkA=1.0, shrinkB=1.0))


def catalog_cloud(seed=3, n=460):
    rng = np.random.default_rng(seed)
    bg = rng.normal(0, 1.05, size=(n, 2))
    centres = np.array([[-0.98, 0.66], [1.00, 0.72], [1.04, -0.74], [-0.94, -0.70]])
    return bg, centres, [rng.normal(c, 0.29, size=(40, 2)) for c in centres]


def draw_space(ax, x0, y0, w, h, *, lanes):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.003", fc="#fbfbfa",
                                ec=GREY, lw=0.8, zorder=1))
    bg, centres, regions = catalog_cloud()

    def T(p):
        p = np.asarray(p, dtype=float)
        return np.stack([x0 + w * (0.5 + 0.205 * p[..., 0]),
                         y0 + h * (0.5 + 0.205 * p[..., 1])], axis=-1)

    pts = T(bg)
    ax.scatter(pts[:, 0], pts[:, 1], s=1.2, c=MUTED, alpha=0.42, lw=0, zorder=2)
    for k, (reg, col) in enumerate(zip(regions, C)):
        rp = T(reg)
        ax.scatter(rp[:, 0], rp[:, 1], s=2.2, c=col, alpha=0.5, lw=0, zorder=2)
        ax.add_patch(Circle(T(centres[k]), 0.062 * w, fc="none", ec=col, lw=0.75,
                            ls=(0, (2.6, 2.0)), zorder=3))
    for k in lanes:
        ax.scatter(*T(centres[k]), s=44, marker="*", c=C[k], edgecolors=SURF, linewidths=0.7,
                   zorder=5)
    return T, centres


def ranked_list(ax, x, ytop, w, rowh, colors):
    for i, col in enumerate(colors):
        ax.add_patch(FancyBboxPatch((x, ytop - (i + 1) * rowh + 0.16 * rowh), w, rowh * 0.66,
                                    boxstyle="round,pad=0.0015", fc=col, ec="none", alpha=0.9,
                                    zorder=3))
    ax.add_patch(FancyBboxPatch((x - 0.005, ytop - len(colors) * rowh - 0.005), w + 0.010,
                                len(colors) * rowh + 0.010, boxstyle="round,pad=0.003",
                                fc="none", ec=GREY, lw=0.7, zorder=2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.9, 3.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =============================================================== row (a)
    ya = 0.775                                                  # row centre line
    ax.text(0.012, 0.965, "(a)  Single-query retrieval", fontsize=8.4, color=INK, weight="bold",
            va="center")
    box(ax, X_CTX, ya - 0.062, W_CTX, 0.124, "context\n$c$", fs=7.2)
    box(ax, X_PI, ya - 0.062, W_PI, 0.124, "$\\pi$", fs=10, fc="#eff5fd", ec=C[0])
    ax.text(X_PI + W_PI / 2, ya - 0.078, "policy", ha="center", va="top", fontsize=6.4, color=INK2)
    box(ax, X_Q, ya - 0.047, W_Q, 0.094, "query $q$", fs=7.2)
    ax.add_patch(FancyBboxPatch((X_E, ya - 0.047), W_E, 0.094, boxstyle="round,pad=0.006",
                                fc="#f3f3f1", ec=INK2, lw=0.9, zorder=3))
    ax.text(X_E + W_E / 2, ya, "$E$", ha="center", va="center", fontsize=8, zorder=4)
    ax.text(X_E + W_E / 2, ya - 0.062, "frozen", ha="center", va="top", fontsize=6.4, color=INK2)

    for p, q in ((X_CTX + W_CTX, X_PI), (X_PI + W_PI, X_Q), (X_Q + W_Q, X_E),
                 (X_E + W_E, X_SP)):
        arrow(ax, (p, ya), (q, ya))

    draw_space(ax, X_SP, ya - 0.105, W_SP, 0.210, lanes=[0])
    ax.text(X_SP + W_SP / 2, ya + 0.117, "one point in embedding space", ha="center", va="bottom",
            fontsize=6.5, color=INK2)
    arrow(ax, (X_SP + W_SP, ya), (X_LIST, ya))
    ranked_list(ax, X_LIST, ya + 0.098, 0.050, 0.0335, [C[0]] * 6)
    ax.text(X_LIST + 0.025, ya + 0.117, "one ranked list", ha="center", va="bottom", fontsize=6.5,
            color=INK2)
    ax.text(X_LIST + 0.075, ya, "the dominant intent\ncontrols the neighbourhood", fontsize=6.5,
            color=MUTED, va="center", ha="left", linespacing=1.45)

    ax.plot([0.012, 0.988], [0.612, 0.612], color=GREY, lw=0.9, zorder=1)

    # =============================================================== row (b)
    yb = 0.335
    ax.text(0.012, 0.575, "(b)  INTENT-Q", fontsize=8.4, color=INK, weight="bold", va="center")
    box(ax, X_CTX, yb - 0.052, W_CTX, 0.104, "context\n$c$", fs=7.2)

    lane_y = [yb + 0.150 - k * 0.100 for k in range(4)]          # one row per intent

    # intent chips, stacked to the right of the context box
    for k, col in enumerate(C):
        cx = X_CTX + W_CTX + 0.016
        ax.add_patch(FancyBboxPatch((cx, lane_y[k] - 0.024), 0.030, 0.048,
                                    boxstyle="round,pad=0.003", fc=col, ec="none", alpha=0.20,
                                    zorder=3))
        ax.text(cx + 0.015, lane_y[k], f"$i_{k+1}$", ha="center", va="center",
                fontsize=6.8, color=col, weight="bold", zorder=4)
        arrow(ax, (X_CTX + W_CTX, yb), (cx, lane_y[k]), c=MUTED, lw=0.7, rad=0.10)
        arrow(ax, (cx + 0.030, lane_y[k]), (X_PI, lane_y[k]), c=col, lw=0.9)


    box(ax, X_PI, lane_y[3] - 0.036, W_PI, (lane_y[0] - lane_y[3]) + 0.072, "$\\pi$", fs=10,
        fc="#eff5fd", ec=C[0])
    ax.text(X_PI + W_PI / 2, lane_y[0] + 0.044, "shared weights  ·  $m$ forward passes",
            ha="center", va="bottom", fontsize=6.4, color=INK2)

    for k, col in enumerate(C):
        box(ax, X_Q, lane_y[k] - 0.030, W_Q, 0.060, f"$q_{k+1}$", fs=7.0, ec=col, lw=1.0)
        arrow(ax, (X_PI + W_PI, lane_y[k]), (X_Q, lane_y[k]), c=col, lw=0.9)
        arrow(ax, (X_Q + W_Q, lane_y[k]), (X_E, lane_y[k]), c=col, lw=0.9)

    ax.add_patch(FancyBboxPatch((X_E, lane_y[3] - 0.030), W_E, (lane_y[0] - lane_y[3]) + 0.060,
                                boxstyle="round,pad=0.006", fc="#f3f3f1", ec=INK2, lw=0.9,
                                zorder=3))
    ax.text(X_E + W_E / 2, yb, "$E$", ha="center", va="center", fontsize=8, zorder=4)
    ax.text(X_E + W_E / 2, lane_y[3] - 0.038, "frozen", ha="center", va="top", fontsize=6.4,
            color=INK2)

    T, centres = draw_space(ax, X_SP, yb - 0.150, W_SP, 0.300, lanes=[0, 1, 2, 3])
    ax.text(X_SP + W_SP / 2, yb + 0.162, "$m$ points, $m$ regions", ha="center", va="bottom",
            fontsize=6.5, color=INK2)
    arrow(ax, (X_E + W_E, yb), (X_SP, yb))

    # m ranked lists, one per lane, each fed from its own region
    for k, col in enumerate(C):
        yt = lane_y[k] + 0.030
        ranked_list(ax, X_LIST, yt, 0.042, 0.0175, [col] * 3)
        arrow(ax, (X_SP + W_SP, yb + (0.10 - k * 0.055)), (X_LIST, lane_y[k]), c=col, lw=0.8,
              rad=0.10)
        ax.text(X_LIST + 0.052, lane_y[k], f"list {k+1}   $\\rightarrow$   reward $R_{k+1}$",
                fontsize=6.5, color=col, va="center", ha="left")

    # reward -> policy update loop, routed under the row so it crosses nothing
    y_loop = 0.108
    x_from, x_to = X_LIST + 0.150, X_PI + W_PI / 2
    ax.plot([x_from, x_from, x_to], [lane_y[3] - 0.034, y_loop, y_loop],
            color=INK2, lw=0.9, ls=(0, (3.2, 2.2)), zorder=2, solid_capstyle="round")
    arrow(ax, (x_to, y_loop), (x_to, lane_y[3] - 0.036), c=INK2, lw=0.9, ls=(0, (3.2, 2.2)))
    ax.text((x_from + x_to) / 2, y_loop - 0.030,
            "GRPO update — only $\\pi$ is trained; $E$ stays frozen",
            fontsize=6.5, color=INK2, ha="center", va="center")

    # shared legend
    for k, (name, col) in enumerate(zip(INTENTS, C)):
        x = 0.030 + k * 0.150
        ax.add_patch(FancyBboxPatch((x, 0.024), 0.011, 0.026, boxstyle="round,pad=0.002",
                                    fc=col, ec="none", zorder=3))
        ax.text(x + 0.019, 0.037, name, fontsize=6.5, color=INK2, va="center")

    fig.savefig(OUT / "overview.pdf", dpi=600, facecolor=SURF)
    fig.savefig(OUT / "overview.png", dpi=270, facecolor=SURF)
    plt.close(fig)
    print(f"wrote {OUT}/overview.pdf and overview.png")


if __name__ == "__main__":
    main()
