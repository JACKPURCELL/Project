"""Prompt utilities for Amazon Beauty direct-RL query generation."""
from __future__ import annotations

SOURCE_KEYS = {
    "personalized": "Personalized",
    "exploratory": "Exploratory",
    "trending": "Trending",
}

AMAZON_SOURCES = ["personalized", "exploratory", "trending"]
JSON_KEYS = [SOURCE_KEYS[s] for s in AMAZON_SOURCES]

SYSTEM_PROMPT = (
    "You generate internal retrieval queries for personalized product recommendation.\n\n"
    "You may think internally. After any thinking content, the final answer must be only "
    "a valid JSON object inside <answer> tags. Keep any thinking brief."
)

USER_TEMPLATE = """Given a user's purchase profile, recent session, and current shopping context, generate internal retrieval queries for multiple intent sources.

These queries are used by a frozen retriever to find relevant Amazon Beauty products. They are not user-facing search queries. Each query can be longer than a normal search query and should be retrieval-oriented.

Use useful retrieval terms such as:
- product categories and subcategories
- brands
- product types
- ingredients or materials
- use cases and beauty concerns
- colors, sizes, hair/skin types, or style attributes
- aliases or closely related phrases
- Boolean-style AND / OR groups when helpful

Each query should be compact but specific. Target 15-35 meaningful retrieval terms when useful. Prefer concrete product/category/brand/attribute terms over generic words such as best, popular, good, product, or item. Avoid full-sentence explanations and avoid unrelated keyword stuffing.

Good query style:
(\"hair care\" OR \"conditioner\" OR \"leave-in conditioner\" OR \"detangler\" OR \"curly hair\") AND (\"The Honest Company\" OR \"hypoallergenic\" OR \"citrus vanilla\" OR \"tear-free\")

Bad query style:
The user is interested in beauty products.

[USER PROFILE]
Previously purchased or positively rated products.
{user_profile}

[CURRENT SESSION]
Recent positive interactions close to the target moment, if any.
{current_session}

[TRENDING CONTEXT]
Globally popular product categories before this moment.
{trending_context}

[INTENT SOURCES]
Personalized, Exploratory, Trending

[SOURCE GUIDE]
Personalized: generate a query matching the user's stable long-term product interests.
Exploratory: generate a query outside the user's dominant historical product categories but still plausibly useful.
Trending: generate a query for currently popular beauty products that this user may buy.

[OUTPUT REQUIREMENTS]
Return exactly one JSON object inside <answer> tags.
The JSON must contain exactly these three keys:
"Personalized", "Exploratory", "Trending".

Each value must be a single retrieval query string.
Do not include explanations, scores, rationales, nested objects, or extra keys.

Example output format:
<answer>
{{
  "Personalized": "(\\"skin care\\" OR \\"face moisturizer\\" OR \\"eye cream\\" OR \\"sunscreen\\") AND (\\"DHC\\" OR \\"Australian Gold\\" OR \\"hydrating\\" OR \\"SPF 50\\")",
  "Exploratory": "(\\"hair care\\" OR \\"conditioner\\" OR \\"leave-in conditioner\\" OR \\"detangler\\") AND (\\"hypoallergenic\\" OR \\"tear-free\\" OR \\"citrus vanilla\\" OR \\"dry hair\\")",
  "Trending": "(\\"nail polish\\" OR \\"press-on nails\\" OR \\"gel manicure\\" OR \\"top coat\\") AND (\\"long lasting\\" OR \\"glossy\\" OR \\"salon\\" OR \\"UV gel\\")"
}}
</answer>

After any thinking content, write the final answer starting with <answer> and ending with </answer>."""


def build_joint_messages(
    *,
    user_profile: str,
    current_session: str,
    trending_context: str,
) -> list[dict[str, str]]:
    user = USER_TEMPLATE.format(
        user_profile=user_profile or "none",
        current_session=current_session or "none",
        trending_context=trending_context or "none",
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
