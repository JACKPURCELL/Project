"""Prompt for the point-at pipeline: name the product, do not describe it.

This is a parallel pipeline, not an edit of `amazon_multi_intent_prompt.py`. That module backs every
published number, and the two tasks are genuinely different: there the target is a retrieval
description matched against full item documents, here it is the catalogue title of the next item
matched against a title-only index. Mixing them would make it impossible to say which prompt produced
which table.

What is reused verbatim, so the only variable is the requested output: the intent labels, the intent
objectives, and the three context blocks (purchase history, recent purchases, trending context). What
changes is the requirements section and the output description.

On the no-repeat instruction: the first naming SFT run collapsed onto copying, emitting a title
already in the prompt for 58.3% of generations (17.9% the last purchase) and naming the held-out
target 0.0% of the time, with the four lanes producing only 1.82 distinct strings. Copying is a
degenerate optimum of the supervised objective and it can never be right here, since the target
repeats a purchase for 0.03% of rows. The instruction states that fact, and the retrieval reward
punishes the behaviour directly: a copied title ranks its own item, not the target.

On why the wording permits deviation from an exact title: the SFT target is the true title, but the
reward at the RL stage is the target's retrieval rank, not string equality. A policy that only ever
copies a memorised title cannot recover when its guess is wrong, and GLoSS's own numbers show that
regime clearly - on the 94.21% of users where it does not name the target exactly its Recall@5 is
0.0113. So the instruction asks for title form while allowing the policy to generalise the wording,
and lets the rollouts decide which behaviour scores.
"""
from __future__ import annotations

from amazon_multi_intent_prompt import INTENT_LABELS, INTENT_OBJECTIVES

_TITLE_TAIL = (
    "A frozen dense embedding retriever encodes your answer and ranks every catalog product by "
    "similarity against the products' titles, so write the answer in the form of a real catalog "
    "title: brand, product line, product type, and the variant or size that identifies it. Naming "
    "the exact product is the strongest possible answer; where you are unsure of the exact wording, "
    "write the closest title-shaped string, since near titles still retrieve their neighbours. Do not "
    "describe the shopper, do not explain, do not output product ids or rankings. Return only one "
    "valid JSON object inside <answer> tags."
)

SYSTEM_PROMPTS = {
    intent: (
        "You name the specific catalog product a shopper buys next, for one stated intent.\n\n"
        f"{INTENT_OBJECTIVES[intent].split('.')[0]}.\n\n" + _TITLE_TAIL
    )
    for intent in INTENT_LABELS
}

USER_TEMPLATE = """Name the one catalog product this shopper buys next for the stated intent.

[INTENT]
{intent_label}

[INTENT OBJECTIVE]
{intent_objective}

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
- Write one product title, the way it appears in a catalog: brand, product line, product type, and the identifying variant, colour, count, or size. Normally 8-30 words and never more than 60.
- Name the single product this intent points at. Ground the brand and product type in the history, recent purchases, or trending context.
- Prefer the exact title when the evidence identifies one specific product. Otherwise write the closest title-shaped string for the product you mean; do not hedge with alternatives and do not list several products.
- Never output a title that already appears in the history. This shopper does not repurchase: the next purchase is a product they have not bought before, so repeating a history title is always wrong. Name a different product, however similar.
- No sentences about the shopper, no reasoning, no ids, rankings, scores, bullet lists, or Boolean syntax.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "one catalog-style product title"}}
</answer>"""


def build_messages(
    *,
    intent: str,
    purchase_history: str,
    recent_purchases: str,
    trending_context: str,
) -> list[dict[str, str]]:
    if intent not in INTENT_LABELS:
        raise ValueError(f"unknown intent: {intent}")
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[intent]},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                intent_label=INTENT_LABELS[intent],
                intent_objective=INTENT_OBJECTIVES[intent],
                purchase_history=purchase_history or "none",
                recent_purchases=recent_purchases or "none",
                trending_context=trending_context or "none",
            ),
        },
    ]
