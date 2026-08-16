"""Yelp intent prompts: three carried over from Amazon, one replaced.

`personalized`, `complementary` and `trending` are imported unchanged — their rules key on the
item's fine category, and a business category behaves like a product category, so keeping the
prompts byte-identical is what makes the Yelp column comparable to the Amazon ones.

`brand_loyalty` is dropped and `locality` takes its place. Yelp has no brand field. The two things
people reach for instead are both wrong: chain name covers a small minority of businesses, and
revisiting the same business is repeat consumption rather than brand loyalty — and it is such a
strong signal here that a lane built on it would inflate the whole table without testing anything.

`locality` is chosen not because it is the only rule left but because of what it makes the model
write. The three carried-over lanes all describe a *category*; locality has to describe *where* —
neighbourhood, city, the area a person actually moves through. That lands on a different part of
the business document (City / Name) than the category lanes do, and our C1 measurement is that
lanes whose optimal action coincides collapse into one another. A lane earns its place by being
forced to write something the others cannot.
"""
from __future__ import annotations

from amazon_multi_intent_prompt import (  # noqa: F401
    INTENT_LABELS as _AMZ_LABELS,
)
from amazon_multi_intent_prompt import (
    INTENT_OBJECTIVES as _AMZ_OBJ,
)
from amazon_multi_intent_prompt import (
    SYSTEM_PROMPTS as _AMZ_SYS,
)
from amazon_multi_intent_prompt import (
    build_messages as _amz_build,
)

INTENTS = ["personalized", "complementary", "trending", "locality"]

LOCALITY_LABEL = "Local"

LOCALITY_SYSTEM = """You generate an internal business-retrieval description for local recommendation.

The person moves through a particular part of a city (see VISIT HISTORY: each line carries the city
and neighbourhood of a place they went to). They are looking for somewhere in that same area — the
places they can actually reach on an ordinary day, not the best place in the metro.

Describe the business to retrieve with the LOCATION doing the work: the city and the neighbourhood
or district that the history points at, said the way a listing states where it is. Name the area
explicitly; do not write "nearby" or "close to them", which matches nothing. Carry over the kind of
place they go to only as much as is needed for the description to be about a real business.

A frozen dense embedding retriever encodes your description and ranks a catalogue of businesses by
similarity, so write what a business listing would say about itself — category, name, city, area.
Do not describe the person, do not output ids, rankings, or reasoning.
Return only one valid JSON object inside <answer> tags."""

LOCALITY_OBJECTIVE = (
    "Read the VISIT HISTORY and work out the area this person actually moves through — the city "
    "and the neighbourhood or district that most of their visits sit in. Describe a business in "
    "that same area, stating the city and area explicitly, of a kind that fits what they go to."
)

INTENT_LABELS = {k: _AMZ_LABELS[k] for k in ("personalized", "complementary", "trending")}
INTENT_LABELS["locality"] = LOCALITY_LABEL

SYSTEM_PROMPTS = {k: _AMZ_SYS[k] for k in ("personalized", "complementary", "trending")}
SYSTEM_PROMPTS["locality"] = LOCALITY_SYSTEM

INTENT_OBJECTIVES = {k: _AMZ_OBJ[k] for k in ("personalized", "complementary", "trending")}
INTENT_OBJECTIVES["locality"] = LOCALITY_OBJECTIVE


def build_messages(*, intent: str, purchase_history: str, recent_purchases: str,
                   trending_context: str):
    """Same template as Amazon's, so the three carried-over lanes are byte-identical."""
    if intent not in INTENT_LABELS:
        raise ValueError(f"unknown intent: {intent}")
    if intent != "locality":
        return _amz_build(intent=intent, purchase_history=purchase_history,
                          recent_purchases=recent_purchases, trending_context=trending_context)
    # For locality, reuse the shared template by swapping the intent-specific blocks only, exactly
    # as the A1 protocol does when it regenerates lanes over one fixed context.
    base = _amz_build(intent="personalized", purchase_history=purchase_history,
                      recent_purchases=recent_purchases, trending_context=trending_context)
    user = base[1]["content"]
    user = user.replace(f"[INTENT]\n{_AMZ_LABELS['personalized']}",
                        f"[INTENT]\n{LOCALITY_LABEL}", 1)
    user = user.replace(f"[INTENT OBJECTIVE]\n{_AMZ_OBJ['personalized']}",
                        f"[INTENT OBJECTIVE]\n{LOCALITY_OBJECTIVE}", 1)
    return [{"role": "system", "content": LOCALITY_SYSTEM}, {"role": "user", "content": user}]
