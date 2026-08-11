"""History-keyword extraction, shared by the offline concat study and the online rollout hook.

This is the *measurement* code lifted verbatim out of `scripts/explore_concat_mind.py`, which is the
point: the held-out +0.0254 macro NDCG@10 from appending these keywords to the policy's own query was
measured with exactly these tokens. If the trainer extracted keywords even slightly differently --
a different stopword list, a different tie-break, a truncated source block -- the offline number
would not transfer, and we would have no way to tell that from the training curve.

Two details are load-bearing and easy to get wrong:

  * keywords come from the **untruncated** history block. The 512-token cap on the embedding server
    applies to text that becomes a vector; a K-word keyword list is far under it. `personalized`'s
    history is a median 1492 words and the top word appears 34 times in it -- inside a 150-word
    window nothing repeats, so frequency ranking silently degenerates into document order.
  * the stopword list includes the prompt's own scaffolding ("entities clicked excluding older
    session"), or those words dominate the frequency count on every row.
"""
from __future__ import annotations

import re
from collections import Counter

BLOCKS = ["[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]", "[TRENDING CONTEXT]",
          "[ZEITGEIST CONTEXT]", "[CURRENT IMPRESSION CANDIDATES]",
          "[RETRIEVAL DESCRIPTION REQUIREMENTS]", "[OUTPUT]"]

# Which prompt blocks carry the history signal for each intent.
AUX_BLOCKS = {
    "personalized": ["[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]"],
    "exploratory": ["[CURRENT SESSION]"],
    "trending": ["[TRENDING CONTEXT]"],
    "zeitgeist": ["[ZEITGEIST CONTEXT]"],
}

STOP = set("""a an the and or but if then than that this these those of in on at to for from with by
about into over after before between out against during without within along across behind beyond up
entities clicked excluding older session
down off above below is are was were be been being am do does did doing have has had having will
would shall should can could may might must it its it's he she they them his her their our your my
me we you i as so such no not nor only own same too very s t just don now here there when where why
how what which who whom all any both each few more most other some new news say says said one two get
gets got make makes made go goes going see sees seen take takes taken back after year years day days
time times week month first last long way well also like still even much many""".split())

_WORD = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?")


def block(user_text: str, name: str) -> str:
    """The text of one named block of the prompt, up to whichever block starts next."""
    i = user_text.find(name)
    if i < 0:
        return ""
    i += len(name)
    ends = [user_text.find(b, i) for b in BLOCKS if user_text.find(b, i) > 0]
    return user_text[i:min(ends)].strip() if ends else user_text[i:].strip()


def keywords(text: str, k: int, exclude: set[str] | None = None) -> str:
    """Top-k content words by frequency, ties broken by first appearance, surface form preserved."""
    exclude = exclude or set()
    words = _WORD.findall(text)
    counts: Counter[str] = Counter()
    surface: dict[str, str] = {}
    order: dict[str, int] = {}
    for i, w in enumerate(words):
        lw = w.lower()
        if len(lw) < 3 or lw in STOP or lw.isdigit() or lw in exclude:
            continue
        counts[lw] += 1
        surface.setdefault(lw, w)
        order.setdefault(lw, i)
    ranked = sorted(counts, key=lambda w: (-counts[w], order[w]))[:k]
    return " ".join(surface[w] for w in sorted(ranked, key=lambda w: order[w]))


def head_words(text: str, k: int) -> str:
    return " ".join(_WORD.findall(text)[:k])


def history_keywords(user_text: str, intent: str, k: int) -> str:
    """The K history keywords for one row: concatenate the intent's blocks, then rank words."""
    blocks = AUX_BLOCKS.get(intent, [])
    raw = " ".join(x for x in (block(user_text, name) for name in blocks) if x)
    return keywords(raw, k) if raw else ""
