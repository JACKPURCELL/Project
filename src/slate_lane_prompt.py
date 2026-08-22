"""Prompt for the slate pipeline: one call, m named products, one per intent.

Why one call instead of m. The credit has to land on the slate, not on a lane in isolation, and the
measurements say so. Under the per-lane reward each lane independently maximises the target's rank for
its own query, and copying a title out of the history does that well: the next purchase shares the
previous one's brand 14.8% of the time and its fine category 17.5%, the same effect that puts Last Item
Search at 0.0420 Recall@5 against our trained descriptive pipeline's 0.0371. So every lane discovers the
same trick - the naming SFT copied on 58.3% of generations and GRPO pushed that to 0.65-0.81 over 44
steps, with four lanes collapsing to 1.82 distinct strings.

verl's reward loop dispatches one row at a time across eight workers, so a cross-row group reward means
either patching verl or recomputing the whole batch inside `assemble_rm_scores`. Making one row carry
the whole slate reaches the same objective with no plumbing: the reward is the target's rank in the
fused list, which is exactly the label-free number we report, and a lane that repeats another wastes a
slot and lowers it. GRPO then compares whole slates across its rollouts.

The intents stay as they are, byte-identical to the published rules, and each still gets its own named
guess - what changes is that one generation produces all of them, so the policy can see what it has
already committed to while writing the rest.
"""
from __future__ import annotations

import json

from amazon_multi_intent_prompt import INTENT_LABELS, INTENT_OBJECTIVES

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]

SYSTEM = (
    "You name the products a shopper buys next, one guess per stated intent.\n\n"
    "A frozen dense embedding retriever encodes each of your guesses, retrieves against the products' "
    "titles, and merges the results into one ranked list that is shown to the shopper. So each guess "
    "should be written as a real catalog title - brand, product line, product type, and the variant or "
    "size that identifies it - and the guesses should point at different products. Two guesses naming "
    "the same product waste a slot, because they retrieve the same neighbourhood. Never name a product "
    "the shopper has already bought: the next purchase is always a new product. Do not describe the "
    "shopper, do not explain, do not output product ids or rankings. Return only one valid JSON object "
    "inside <answer> tags."
)

_OBJ = "\n".join(f"- {INTENT_LABELS[i]}: {INTENT_OBJECTIVES[i]}" for i in INTENTS)
_SKEL = json.dumps({i: f"catalog-style title for the {INTENT_LABELS[i].lower()} guess" for i in INTENTS},
                   indent=None)

_SKEL = _SKEL.replace("{", "{{").replace("}", "}}")   # str.format would read the JSON braces as fields

USER_TEMPLATE = """Name one catalog product per intent for this shopper's next purchase.

[INTENTS]
""" + _OBJ + """

[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
{purchase_history}

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
{recent_purchases}

[TRENDING CONTEXT]
Product types selling heavily in the recent window before this purchase.
{trending_context}

[PRODUCT NAMING REQUIREMENTS]
- One product title per intent, the way it appears in a catalog: brand, product line, product type, and the identifying variant, colour, count, or size. Normally 8-30 words each.
- The four guesses must name four different products. Cover different plausible next purchases rather than restating one.
- Never name a product that appears in the history; repeating a past purchase is always wrong here.
- Ground each guess in the history, recent purchases, or trending context. No reasoning, no ids, rankings, scores, or bullet lists.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with these four string fields:

<answer>
""" + _SKEL + """
</answer>"""


def build_messages(
    *,
    purchase_history: str,
    recent_purchases: str,
    trending_context: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(
            purchase_history=purchase_history or "none",
            recent_purchases=recent_purchases or "none",
            trending_context=trending_context or "none",
        )},
    ]
