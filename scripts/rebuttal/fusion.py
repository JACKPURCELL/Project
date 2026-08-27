"""Loading, fusion and paired bootstrap over the §0 artefacts. Pure offline — no GPU, no model.

Everything the A, C, G groups need is built on the three primitives here:
`Arm` (an arm's per-(row,lane) ranked evidence), `fuse` (the four strategies), and
`paired_bootstrap`.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rebuttal"))
import common as C  # noqa: E402

RAW = ROOT / "results/rebuttal/raw"
FUSIONS = ["rrf60", "rrf10", "interleave", "zmax", "budget_split", "advance"]


# --------------------------------------------------------------------------------------
# no-oracle target sets
# --------------------------------------------------------------------------------------

_MIND_CLICKS: dict[str, set[str]] | None = None


def mind_clicked_sets() -> dict[str, set[str]]:
    """Every article actually clicked in each impression.

    MIND's per-intent target lists are *subsets* of the clicks (`target_by_intent[source]`), so
    the gold label narrows the target set as well as routing. A no-oracle evaluation must not
    inherit that narrowing, so the union is taken from the raw behaviour log instead of from any
    lane's ground truth.
    """
    global _MIND_CLICKS
    if _MIND_CLICKS is None:
        import pandas as pd
        b = pd.read_parquet(ROOT / "data/processed/behaviors.parquet",
                            columns=["impression_id", "impressions"])
        out = {}
        for imp_id, s in zip(b["impression_id"].astype(str), b["impressions"].astype(str)):
            out[imp_id] = {tok.rsplit("-", 1)[0] for tok in s.split()
                           if tok.rsplit("-", 1)[-1] == "1"}
        _MIND_CLICKS = out
    return _MIND_CLICKS


def observed_targets(arm: "Arm", row_id: str) -> list[str]:
    """The targets a system with no access to intent labels is judged against.

    Amazon: the one held-out purchase. ESCI: the union of the query's E/S/C positives. MIND: every
    article actually clicked in that impression, intersected with the pool that was ranked.
    """
    fam = C.family(arm.task)
    any_n = next(iter(arm.by_key[row_id].values()))
    if fam == "amazon":
        return list(arm.recs[any_n]["target_ids"])
    if fam == "esci":
        u: list[str] = []
        for (rid, _gold), lanes in arm.by_row.items():
            if rid != row_id:
                continue
            for t in arm.recs[next(iter(lanes.values()))]["target_ids"]:
                if t not in u:
                    u.append(t)
        return u
    clicks = mind_clicked_sets().get(row_id, set())
    pool = set(arm.recs[any_n].get("pool_ranked") or [])
    return sorted(clicks & pool) if pool else sorted(clicks)


# --------------------------------------------------------------------------------------
# arm loading
# --------------------------------------------------------------------------------------

class Arm:
    """One dumped arm: per (row_id, lane) a ranked list, plus the row's gold stratum labels."""

    def __init__(self, task: str, name: str, stem: str | None = None):
        self.task = task
        self.name = name
        stem = stem or str(RAW / f"{task}__{name}")
        self.recs = [json.loads(l) for l in Path(stem + ".jsonl").read_text().splitlines() if l]
        z = np.load(stem + ".npz")
        self.qemb = z["qemb"]
        self.pool_task = C.family(task) == "mind"
        if not self.pool_task:
            self.topk_idx = z["topk_idx"]
            self.topk_score = z["topk_score"].astype(np.float32)
            ids, _ = C.load_catalog(task)
            self.cat_ids = ids
            self.cat_index = {v: k for k, v in enumerate(ids.tolist())}
        # A "row" is one (sample, gold_intent) stratum entry — the unit the published protocol
        # averages over. A sample that fires several rules appears in several strata with the
        # *same* lane rankings but (on MIND/ESCI) a different gold target subset, so the index
        # has to keep the stratum, not just the sample.
        self.by_row: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
        self.by_key: dict[str, dict[str, int]] = defaultdict(dict)
        for n, r in enumerate(self.recs):
            self.by_row[(r["row_id"], r["gold_intent"])][r["intent"]] = n
            self.by_key[r["row_id"]][r["intent"]] = n
        self.rows = sorted(self.by_row)
        self.lanes = sorted({r["intent"] for r in self.recs})

    def ranked(self, n: int, k: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        """Ranked ids (as ints for catalogue tasks, strings for MIND) and their scores.

        A lane whose generation did not parse contributes **nothing** — not an unordered list. The
        MIND dump stores `pool_ranked = candidate_items` for such rows (there is no ranking to
        store), and handing that to RRF would let an arbitrary candidate order act like a ranking
        and score above chance. That would quietly reward arms with *lower* parse rates.
        """
        if not self.recs[n]["parsed"]:
            return (np.zeros(0, dtype=object) if self.pool_task else np.zeros(0, dtype=np.int64),
                    np.zeros(0, dtype=np.float32))
        if self.pool_task:
            r = self.recs[n]
            return np.asarray(r["pool_ranked"][:k]), np.asarray(r["pool_scores"][:k], dtype=np.float32)
        return self.topk_idx[n][:k].astype(np.int64), self.topk_score[n][:k]

    def target_keys(self, n: int, ids: list[str]):
        """Map target ids into the same space `ranked` returns."""
        if self.pool_task:
            return list(ids)
        return [self.cat_index[i] for i in ids if i in self.cat_index]


def best_of_two(a1: "Arm", a2: "Arm") -> "Arm":
    """One Arm holding, per (row, lane), whichever of two generation passes ranked a target higher.

    Built by concatenating both dumps and repointing the index, so every consumer of `Arm` —
    `ranked`, `qemb`, `recs`, `by_row` — keeps working and sees exactly the lane the main tables
    report. A lane the second pass does not cover falls back to the first.
    """
    out = Arm.__new__(Arm)
    out.task, out.name = a1.task, f"{a1.name}+{a2.name}"
    out.pool_task = a1.pool_task
    out.recs = a1.recs + a2.recs
    out.qemb = np.concatenate([a1.qemb, a2.qemb])
    off = len(a1.recs)
    if not out.pool_task:
        out.topk_idx = np.concatenate([a1.topk_idx, a2.topk_idx])
        out.topk_score = np.concatenate([a1.topk_score, a2.topk_score])
        out.cat_ids, out.cat_index = a1.cat_ids, a1.cat_index

    def rank_of(arm, n):
        tr = [int(x) for x in (arm.recs[n].get("target_global_ranks") or []) if x]
        return min(tr) if tr else 10 ** 9

    out.by_row = defaultdict(dict)
    out.by_key = defaultdict(dict)
    for key, lanes in a1.by_row.items():
        for lane, n1 in lanes.items():
            n2 = a2.by_row.get(key, {}).get(lane)
            pick = n1 if n2 is None or rank_of(a1, n1) <= rank_of(a2, n2) else off + n2
            out.by_row[key][lane] = pick
            out.by_key[key[0]][lane] = pick
    out.rows = sorted(out.by_row)
    out.lanes = sorted({r["intent"] for r in a1.recs})
    return out


# --------------------------------------------------------------------------------------
# fusion
# --------------------------------------------------------------------------------------

def fuse(lists: list[tuple[np.ndarray, np.ndarray]], how: str, k_out: int = 1000):
    """Fuse m ranked lists into one. Each input is (ids, scores), best-first.

    `zmax` z-normalizes within the *retrieved prefix* of each lane, not over the whole catalogue —
    a truncated estimate of the lane's score distribution, which is all a top-k dump can support.
    """
    lists = [(i, s) for i, s in lists if len(i)]
    if not lists:
        return np.zeros(0, dtype=object)
    if len(lists) == 1:
        return lists[0][0][:k_out]

    if how.startswith("rrf"):
        kk = int(how[3:])
        acc: dict = defaultdict(float)
        for ids, _ in lists:
            for r, x in enumerate(ids.tolist(), 1):
                acc[x] += 1.0 / (kk + r)
        order = sorted(acc.items(), key=lambda kv: -kv[1])
        return np.asarray([x for x, _ in order[:k_out]])

    if how == "zmax":
        acc: dict = {}
        for ids, sc in lists:
            mu, sd = float(sc.mean()), float(sc.std()) or 1e-6
            z = (sc - mu) / sd
            for x, v in zip(ids.tolist(), z.tolist()):
                if v > acc.get(x, -1e9):
                    acc[x] = v
        order = sorted(acc.items(), key=lambda kv: -kv[1])
        return np.asarray([x for x, _ in order[:k_out]])

    if how == "interleave":
        out, seen = [], set()
        depth = max(len(i) for i, _ in lists)
        for d in range(depth):
            for ids, _ in lists:
                if d < len(ids):
                    x = ids[d].item() if hasattr(ids[d], "item") else ids[d]
                    if x not in seen:
                        seen.add(x)
                        out.append(x)
                        if len(out) >= k_out:
                            return np.asarray(out)
        return np.asarray(out)

    if how == "advance":
        # Round-robin, but each lane keeps its own cursor and walks past anything already taken,
        # so every lane contributes one *new* item per round. Plain `interleave` asks each lane for
        # the item at a fixed depth and drops it when that item is a duplicate, which costs the
        # lane its slot: on Beauty the four lanes' top-1 holds only 2.80 distinct items, so a fifth
        # of the first round is spent on nothing and the duplicating lanes' own material is pushed
        # deeper. Advancing the cursor gives every lane an equal share of the head, which is what
        # a per-intent presentation would show.
        ptr = [0] * len(lists)
        out: list = []
        seen: set = set()
        while len(out) < k_out:
            progressed = False
            for j, (ids, _) in enumerate(lists):
                while ptr[j] < len(ids):
                    x = ids[ptr[j]]
                    x = x.item() if hasattr(x, "item") else x
                    ptr[j] += 1
                    if x not in seen:
                        seen.add(x)
                        out.append(x)
                        progressed = True
                        break
                if len(out) >= k_out:
                    break
            if not progressed:            # every lane exhausted
                break
        return np.asarray(out[:k_out])

    if how == "budget_split":
        m = len(lists)
        per = -(-k_out // m)
        out, seen = [], set()
        for ids, _ in lists:                      # each lane's top-ceil(K/m), in lane order
            for x in ids[:per].tolist():
                if x not in seen:
                    seen.add(x)
                    out.append(x)
        for ids, _ in lists:                      # then top up to K from what is left
            if len(out) >= k_out:
                break
            for x in ids.tolist():
                if x not in seen:
                    seen.add(x)
                    out.append(x)
                    if len(out) >= k_out:
                        break
        return np.asarray(out[:k_out])

    raise ValueError(how)


def ranks_in(fused: np.ndarray, targets: list, fallback: int) -> np.ndarray:
    """1-based ranks of `targets` in `fused`; anything not retrieved gets `fallback`."""
    pos = {x: r for r, x in enumerate(fused.tolist(), 1)}
    return np.asarray([pos.get(t, fallback) for t in targets], dtype=np.float64)


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------

def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0):
    """Paired bootstrap over rows for mean(a) - mean(b).

    Returns the observed difference, its 95% CI, a two-sided p value, and the up/down/**tied**
    counts. The tie count is not decoration: a shift carried by a handful of rows reads
    identically to a broad one until you count them.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, "paired bootstrap needs identical rows"
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boot = d[idx].mean(axis=1)
    obs = float(d.mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    return dict(diff=obs, ci_lo=float(lo), ci_hi=float(hi), p=float(min(1.0, p)),
                se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0,
                up=int((d > 0).sum()), down=int((d < 0).sum()), tied=int((d == 0).sum()),
                n=len(d))


def mean_ci(x: np.ndarray, n: int = 10000, seed: int = 0):
    """Bootstrap 95% CI for a single arm's mean."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def macro_and_natfreq(task: str, per_row: np.ndarray, gold: list[str]) -> tuple[float, float]:
    """A2: the two averaging conventions, on the same per-row values.

    MACRO is the unweighted mean of the per-intent means (what the paper's tables report).
    Nat.-freq weights those means by Table 1's shares, so a rare-but-valuable intent
    (ESCI Complement, 2.3%) stops dominating the headline number.
    """
    per_row = np.asarray(per_row, dtype=np.float64)
    gold = np.asarray(gold)
    intents = C.TASKS[task]["intents"]
    means, w = [], []
    nat = C.TASKS[task]["nat_freq"]
    for it in intents:
        m = gold == it
        if not m.any():
            continue
        means.append(per_row[m].mean())
        w.append((nat or {}).get(it, m.sum()))
    means = np.asarray(means)
    w = np.asarray(w, dtype=np.float64)
    return float(means.mean()), float((means * w).sum() / w.sum())
