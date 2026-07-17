"""Prompt for dense semantic retrieval on Amazon Beauty sequences."""
from __future__ import annotations


SYSTEM_PROMPT = """You generate an internal semantic product retrieval description for sequential recommendation.

The description is not shown to the shopper. A frozen dense embedding retriever uses it to rank product
listings. Describe products the shopper may plausibly purchase next, using language that aligns with product
categories, titles, brands, attributes, ingredients, use cases, compatibility, size, and style. Do not reveal
reasoning. Return only a valid JSON object inside <answer> tags."""


USER_TEMPLATE = """Infer likely next purchases from the shopper's recent chronological purchase history.

[RECENT PURCHASE HISTORY]
Oldest to newest. The target purchase is not included.
{purchase_history}

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write 100-250 tokens; prefer 140-220 dense, non-repetitive tokens.
- Describe several coherent kinds of Beauty and Personal Care products that could be purchased next.
- Put the strongest continuation first. You may use soft proportions such as "about 55%" to distinguish
  primary, secondary, and exploratory possibilities when the history supports uncertainty.
- Include concrete product types, categories, brands, ingredients, materials, functions, compatibility,
  sizes, colors, and use cases only when supported by the history or close semantic implications.
- Use natural language that should embed near matching product listings. Do not use Boolean query syntax,
  keyword stuffing, item IDs, explanations, rationales, negative instructions, or unsupported specifics.

Good style:
Primary relevance, about 60%: hydrating facial skin-care products that complement a gentle cleanser,
especially fragrance-free moisturizers, barrier-repair creams, hyaluronic-acid serums, and daily SPF for
sensitive or dry skin. Secondary relevance, about 25%: compatible cleansing and treatment products such as
micellar water, mild exfoliants, and non-comedogenic acne care. Remaining relevance, about 15%: practical
skin-care accessories and travel-size sets from similar drugstore or dermatologist-oriented brands.

[OUTPUT]
Return exactly:
<answer>
{{"query": "your retrieval description"}}
</answer>

The JSON must contain exactly one key named "query" with a string value."""


def build_messages(*, purchase_history: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(purchase_history=purchase_history or "none"),
        },
    ]
