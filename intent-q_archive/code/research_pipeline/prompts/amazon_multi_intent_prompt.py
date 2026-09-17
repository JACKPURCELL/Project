"""Prompts for Amazon Beauty multi-intent sequential retrieval (GRPO).

Four intents, each a distinct retrieval strategy over the full ~44k product catalog (no
candidate list is shown — this is full-catalog generative retrieval). The model reads the
shopper's purchase history + light per-intent context and writes ONE natural-language
product-retrieval description; a frozen Qwen3-Embedding-4B ranks the whole catalog.

Intents (all data-verified to have signal on Beauty):
  personalized  — continue a durable, repeatedly-purchased fine-category interest
  complementary — the next-step product the most recent purchases lead to (cross-category
                  sequential follow-on; ~5x category-transition lift in the data)
  trending      — a currently top-selling product in the recent window
  brand_loyalty — a product from a brand the shopper already trusts (often a new category
                  under that same brand)
"""
from __future__ import annotations

INTENT_LABELS = {
    "personalized": "Personalized",
    "complementary": "Complementary",
    "trending": "Trending",
    "brand_loyalty": "Brand-Loyal",
    "category_shift": "Category-Shift",
}

# Per-intent system prompts. All share the same retriever/format tail.
_RETRIEVER_TAIL = (
    "A frozen dense embedding retriever encodes your description and ranks the entire product "
    "catalog by similarity, so describe the target product's content itself — its category, type, "
    "attributes, ingredients/materials, use case, and brand where appropriate. Write it like a product "
    "listing, not like a description of the shopper. Do not output product ids, rankings, or reasoning. "
    "Return only one valid JSON object inside <answer> tags."
)

SYSTEM_PROMPTS = {
    "personalized": (
        "You generate an internal product-retrieval description for personalized sequential recommendation.\n\n"
        "The shopper has one or more durable, repeatedly-purchased interests visible in their PURCHASE HISTORY "
        "(the fine product categories they return to). Identify the strongest recurring category interest and "
        "describe the specific next product that continues it — the kind of item this shopper reliably buys again "
        "in that category. Ground it in the brands, attributes, and product types already present in their history.\n\n"
        + _RETRIEVER_TAIL
    ),
    "complementary": (
        "You generate an internal product-retrieval description for complementary next-purchase recommendation.\n\n"
        "The shopper's MOST RECENT purchases lead naturally to a follow-on product — often in a DIFFERENT category "
        "that completes a routine or use case (e.g. after a hair dryer, a heat-protectant or styling product; after "
        "a foundation, a setting powder or brush). Look at the RECENT PURCHASES and describe the single most likely "
        "complementary next product they set up. Favor the cross-category follow-on the recent items imply, not a "
        "repeat of a long-standing habit.\n\n"
        + _RETRIEVER_TAIL
    ),
    "trending": (
        "You generate an internal product-retrieval description for trending-product recommendation.\n\n"
        "The shopper is likely to buy a product that is broadly popular right now — but the popular product that fits "
        "their own interests. Use the TRENDING CONTEXT (product types selling heavily in the recent window) to see "
        "what is hot, then use the PURCHASE HISTORY to pick the trending product this shopper would actually buy. "
        "Popularity narrows the field; the shopper's tastes choose within it.\n\n"
        + _RETRIEVER_TAIL
    ),
    "brand_loyalty": (
        "You generate an internal product-retrieval description for brand-loyal recommendation.\n\n"
        "The shopper trusts specific brands they have bought before (see PURCHASE HISTORY). They are likely to buy "
        "again from one of those trusted brands — sometimes the same category, often a NEW category under that same "
        "brand. Identify the brand the shopper is most committed to and describe the specific product from that brand "
        "they would buy next, naming the brand and the product type concretely.\n\n"
        + _RETRIEVER_TAIL
    ),
    "category_shift": (
        "You generate an internal product-retrieval description for category-shift recommendation.\n\n"
        "The shopper is stepping OUTSIDE every product category in their PURCHASE HISTORY — the next purchase is in "
        "a fine category they have never bought from before. Do not continue any existing category interest and do "
        "not repeat a trusted brand's usual aisle. Instead read the history for what it says about the shopper "
        "themselves — price tier, quality expectations, skin/hair type and concerns, aesthetic, routine complexity, "
        "the life stage or use cases implied — and describe the specific product in a NEW category that this "
        "particular shopper would plausibly try next.\n\n"
        + _RETRIEVER_TAIL
    ),
}

INTENT_OBJECTIVES = {
    "personalized": (
        "Read the PURCHASE HISTORY and find the fine product category the shopper buys most repeatedly. Describe the "
        "one product that continues that durable interest, using its concrete type, attributes, and brands from the "
        "history. Do not drift to a category the shopper has not shown a lasting interest in."
    ),
    "complementary": (
        "Read the RECENT PURCHASES and identify the follow-on product they most naturally lead to — the complementary, "
        "often cross-category, next step in the routine or use case. Describe that one product concretely. Anchor it in "
        "the recent items, not in the shopper's oldest long-term habits."
    ),
    "trending": (
        "Read the TRENDING CONTEXT (currently top-selling product types) together with the shopper's PURCHASE HISTORY. "
        "Pick the trending product this shopper would buy and describe it with concrete type, attributes, and brand. "
        "Use popularity to narrow the field and the shopper's tastes to choose within it."
    ),
    "brand_loyalty": (
        "Read the PURCHASE HISTORY and identify the brand the shopper is most loyal to. Describe the specific product "
        "from that brand the shopper would buy next — it may be a new category for them, but keep it under that trusted "
        "brand. Name the brand and product type concretely."
    ),
    "category_shift": (
        "Read the PURCHASE HISTORY for the shopper's profile rather than their categories: price tier, quality bar, "
        "concerns and attributes they favour, and the routine their purchases imply. Then describe one concrete "
        "product in a category they have NEVER bought from, chosen to fit that profile. The category must be new to "
        "this shopper; the taste must not be."
    ),
}

USER_TEMPLATE = """Generate one intent-specific internal product-retrieval description for this shopper's next purchase.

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

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write one coherent natural-language description of the product to retrieve, normally 80-180 tokens and never more than 220 tokens.
- Write it the way a product listing reads: state the actual category, product type, attributes, ingredients/materials, use case, and brand to look for. Do NOT describe the shopper and do NOT open with "This shopper...".
- Describe the single most likely target product for this intent in concrete depth. Ground every detail in the history, recent purchases, or trending context.
- Do not enumerate many alternatives, and do not output product ids, rankings, scores, percentages, bullet lists, Boolean syntax, explanations, or unsupported specifics.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "one intent-specific natural-language product-retrieval description"}}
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


# --- single-query baseline (no intent decomposition) ---
SINGLE_SYSTEM = (
    "You generate an internal product-retrieval description for sequential recommendation.\n\n"
    "Predict the single product this shopper is most likely to purchase next and describe that product. Use every "
    "signal: their PURCHASE HISTORY and RECENT PURCHASES for their durable and emerging interests, and the TRENDING "
    "CONTEXT for what is selling now. Weigh these together.\n\n" + _RETRIEVER_TAIL
)
SINGLE_OBJECTIVE = (
    "Read the shopper's PURCHASE HISTORY, RECENT PURCHASES, and the TRENDING CONTEXT. Decide the single product the "
    "shopper is most likely to buy next — it may continue a durable interest, follow on from a recent purchase, "
    "reflect a trend, or come from a trusted brand. Describe that one product concretely (category, type, "
    "attributes, brand)."
)


def build_single_messages(*, purchase_history: str, recent_purchases: str, trending_context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SINGLE_SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(
            intent_label="Next-purchase", intent_objective=SINGLE_OBJECTIVE,
            purchase_history=purchase_history or "none", recent_purchases=recent_purchases or "none",
            trending_context=trending_context or "none")},
    ]


# --- single-query MULTI-INTENT-AWARE baseline (the H1 ablation) ---
# Same intent knowledge as the four per-intent prompts, folded into ONE paragraph and
# retrieved with ONE query. Isolates "4 retrievals vs 1 blended retrieval"; intent
# INFORMATION is held constant, only the decomposition is removed.
SINGLE_MULTI_SYSTEM = (
    "You generate one internal product-retrieval description for sequential recommendation.\n\n"
    "This shopper's next purchase could be driven by any of several coexisting intents, and you must weigh all of "
    "them in a single description:\n"
    "- Personalized: continue a durable, repeatedly-purchased fine category from the PURCHASE HISTORY.\n"
    "- Complementary: a follow-on product (often a different category) that the RECENT PURCHASES naturally lead to.\n"
    "- Trending: a currently top-selling product type (TRENDING CONTEXT) that fits this shopper.\n"
    "- Brand-loyal: a product from a brand the shopper already trusts, possibly in a new category.\n\n"
    "Judge which of these intents this next purchase is most likely about — it may be one or a blend — and write a "
    "single retrieval description that best matches the product this shopper will actually buy. Fold the relevant "
    "intents into one coherent product listing; do not emit separate queries and do not label the intents.\n\n"
    + _RETRIEVER_TAIL
)
SINGLE_MULTI_OBJECTIVE = (
    "Weigh all four coexisting intents at once: Personalized (a durable repeatedly-purchased category from the "
    "PURCHASE HISTORY), Complementary (a follow-on, often cross-category, product the RECENT PURCHASES lead to), "
    "Trending (a top-selling type from the TRENDING CONTEXT that fits this shopper), and Brand-loyal (a product from "
    "a brand already in the history). Decide which intent(s) this purchase is most likely about and write ONE "
    "product-retrieval description that best matches what the shopper will buy, folding the relevant intents into a "
    "single coherent listing with concrete category, type, attributes, and brand."
)


def build_single_multi_messages(*, purchase_history: str, recent_purchases: str, trending_context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SINGLE_MULTI_SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(
            intent_label="Next-purchase (weigh all intents)", intent_objective=SINGLE_MULTI_OBJECTIVE,
            purchase_history=purchase_history or "none", recent_purchases=recent_purchases or "none",
            trending_context=trending_context or "none")},
    ]
