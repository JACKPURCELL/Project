"""Anchored Rank Utility (ARU) — the rank -> reward map shared by the three GRPO rewards.

The reward it replaces is `w_ndcg * NDCG@k + w_auc * (1 - (rank-1)/(N-1))`, which has two defects
that pull in opposite directions and cannot both be fixed by tuning `k`:

  * the cutoff makes the reward jump by `w_ndcg / log2(k+1)` the instant a target crosses `k`. On
    MIND that jump is worth 16 ordinary ranks inside a 39-item pool -- 41% of the whole pool.
  * the linear term is linear in *rank*, so on a log axis it spends 77% (Amazon) to 95% (ESCI) of
    its range inside the final decade, where improvement is worthless. The middle of the curve,
    where the policy actually lives, is nearly flat.

ARU replaces both with a single utility phi(r). Instead of composing terms and tuning weights, the
utility is *specified* at a few reference ranks and interpolated in between:

    u(r)  = log r / log N                 rank on a log axis, 0 at rank 1, 1 at rank N
    phi   pinned at (1, 1.0), the caller's anchors, and (N, 0.0)
    phi   interpolated with a monotone cubic (Fritsch-Carlson) in u

Monotonicity is the load-bearing property: a worse rank must never earn more. Fritsch-Carlson gives
it on the interior knots via the weighted harmonic mean, but only if the *endpoint* slopes are
bounded as well -- without that clamp the outermost span overshoots and wiggles back upward.

Aggregation over multiple positives is unchanged from NDCG: `sum phi(rank_t) / sum phi(i)`.

The reported metric stays NDCG@10 and is computed separately, so reward and metric never share code.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable, Iterable, Sequence

# Anchors derived from each policy's own rank quantiles (p10/p25/p50/p75/p90 of the v7 checkpoint's
# target ranks -> utilities 0.90/0.75/0.50/0.25/0.10). Spreading the budget over the quantiles puts
# the gradient where the policy actually stands instead of where we guess it should be, and it is
# why the three datasets get different anchors without anyone hand-tuning three sets of numbers.
DEFAULT_ANCHORS: dict[str, tuple[tuple[int, float], ...]] = {
    "mind":   ((2, 0.75), (5, 0.50), (16, 0.25), (35, 0.10)),
    "esci":   ((3, 0.90), (10, 0.75), (40, 0.50), (213, 0.25), (1086, 0.10)),
    "amazon": ((25, 0.90), (221, 0.75), (2163, 0.50), (12409, 0.25), (28883, 0.10)),
}


def parse_anchors(spec: object) -> tuple[tuple[int, float], ...]:
    """Accept a dataset name, a `"rank:value,rank:value"` string, or a sequence of pairs."""
    if spec is None:
        raise ValueError("anchors must be given (dataset name, 'r:v,r:v' string, or pairs)")
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in DEFAULT_ANCHORS:
            return DEFAULT_ANCHORS[key]
        pairs = []
        for chunk in spec.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            rank, _, value = chunk.partition(":")
            pairs.append((int(float(rank)), float(value)))
        if not pairs:
            raise ValueError(f"could not parse anchors from {spec!r}")
        return tuple(pairs)
    return tuple((int(r), float(v)) for r, v in spec)  # type: ignore[misc]


def _pchip(u: Sequence[float], y: Sequence[float]) -> Callable[[float], float]:
    """Fritsch-Carlson monotone cubic Hermite through (u, y), with the endpoint slopes clamped."""
    n = len(u)
    if n == 1:
        return lambda _t: y[0]
    h = [u[i + 1] - u[i] for i in range(n - 1)]
    d = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return lambda t: y[0] + d[0] * (min(max(t, u[0]), u[1]) - u[0])

    m = [0.0] * n
    m[0], m[n - 1] = d[0], d[n - 2]
    for idx, slope in ((0, d[0]), (n - 1, d[n - 2])):
        if slope * m[idx] <= 0:
            m[idx] = 0.0
        elif abs(m[idx]) > 3 * abs(slope):
            m[idx] = 3 * slope
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            continue  # a local extremum: flat here, or the curve would overshoot
        w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def phi(t: float) -> float:
        if t <= u[0]:
            return y[0]
        if t >= u[-1]:
            return y[-1]
        i = 0
        while t > u[i + 1]:
            i += 1
        s = (t - u[i]) / h[i]
        s2, s3 = s * s, s * s * s
        return ((2 * s3 - 3 * s2 + 1) * y[i] + (s3 - 2 * s2 + s) * h[i] * m[i]
                + (-2 * s3 + 3 * s2) * y[i + 1] + (s3 - s2) * h[i] * m[i + 1])

    return phi


@lru_cache(maxsize=4096)
def utility_fn(anchors: tuple[tuple[int, float], ...], n_pool: int) -> Callable[[int], float]:
    """phi(rank) for a pool of `n_pool` items. Cached: MIND's pool size varies row to row."""
    n_pool = max(int(n_pool), 2)
    log_n = math.log(n_pool)
    knots_u, knots_y = [0.0], [1.0]
    for rank, value in sorted(anchors):
        if rank <= 1 or rank >= n_pool:
            continue  # anchor past the end of this pool (MIND has no rank 1000) -- drop it
        t = math.log(rank) / log_n
        if t <= knots_u[-1] + 1e-9:
            continue
        knots_u.append(t)
        knots_y.append(min(float(value), knots_y[-1]))  # never let a later anchor sit higher
    if 1.0 > knots_u[-1] + 1e-9:
        knots_u.append(1.0)
        knots_y.append(min(0.0, knots_y[-1]))
    curve = _pchip(knots_u, knots_y)

    def phi(rank: int) -> float:
        if rank <= 1:
            return 1.0
        if rank >= n_pool:
            return 0.0
        return max(0.0, min(1.0, curve(math.log(rank) / log_n)))

    return phi


def aru(ranks: Iterable[int], n_pool: int, anchors: tuple[tuple[int, float], ...]) -> float:
    """Normalised ARU: `sum phi(rank_t) / sum phi(i)`, the same normalisation NDCG uses."""
    ranks = [int(r) for r in ranks]
    if not ranks:
        return 0.0
    phi = utility_fn(anchors, n_pool)
    ideal = sum(phi(i) for i in range(1, len(ranks) + 1))
    return (sum(phi(r) for r in ranks) / ideal) if ideal > 0 else 0.0
