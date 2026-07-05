"""Prompt utilities for Amazon Beauty sequential query generation."""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You generate internal retrieval queries for sequential product recommendation.\n\n"
    "The query is used by a frozen product retriever. It is not shown to users. "
    "Return only a valid JSON object inside <answer> tags."
)

USER_TEMPLATE = """Given a user's recent Amazon Beauty purchase history, generate one internal retrieval query for the next product the user may buy.

The query is used by a frozen BM25 retriever to find relevant products. It should be retrieval-oriented, not a user-facing sentence.

Build the query mostly from exact lexical evidence in the purchase history:
- categories and subcategories shown in square brackets
- brand names shown before the vertical bar
- product types and distinctive title terms
- ingredients, materials, hair type, skin type, color, size, or style attributes
- repeated categories, brands, or attributes across the recent history

Prefer exact terms copied from the user's history over invented guesses. You may add close synonyms only when they are directly supported by the history.

The query can be longer than a normal search query. Target 25-60 meaningful retrieval terms when useful. Avoid generic words such as best, popular, good, product, or item.

[RECENT PURCHASE HISTORY]
Recent positive purchases listed from oldest to newest.
{recent_history}

[OUTPUT REQUIREMENTS]
Return exactly one JSON object inside <answer> tags.
The JSON must contain exactly this key:
"query"

The value must be a single retrieval query string.
Do not include explanations, scores, rationales, nested objects, item ids, or extra keys.

Output format:
<answer>{{"query":"..."}}</answer>

Do not copy any example terms from the instructions. Use the user's purchase history terms."""


def build_messages(*, recent_history: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(recent_history=recent_history or "none")},
    ]
