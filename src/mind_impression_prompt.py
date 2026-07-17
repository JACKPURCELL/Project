"""Prompt utilities for MIND impression-level Rec-R1-style retrieval."""
from __future__ import annotations


SYSTEM_PROMPT = (
    "You generate internal retrieval queries for personalized news recommendation.\n\n"
    "The query is used by a frozen BM25 retriever. It is not shown to the user. "
    "The final response must be only a valid JSON object inside <answer> tags."
)


USER_TEMPLATE = """Given a user's recent clicked news history, generate one internal retrieval query to find the news article the user is most likely to click in the current impression.

The retriever will search only the current impression's candidate news pool, but you cannot see the candidate list or candidate ids.

Use useful retrieval terms such as:
- news categories and subcategories
- named entities
- people, organizations, and locations
- event names
- topic keywords
- aliases or closely related phrases
- Boolean-style AND / OR groups when helpful

The query should be compact but specific. Target 12-40 meaningful retrieval terms when useful. Prefer concrete retrieval terms over generic words such as latest, update, news, or story. Avoid full-sentence explanations and unrelated keyword stuffing.

Good query style:
("sports" OR "NBA" OR "Los Angeles Lakers" OR "LeBron James" OR "Anthony Davis") AND ("playoffs" OR "trade rumors" OR "injury report" OR "season preview")

Bad query style:
The user is interested in basketball news.

[RECENT CLICK HISTORY]
Each item is a previously clicked news article. Most recent items are last.
{recent_click_history}

[OUTPUT REQUIREMENTS]
Return exactly one JSON object inside <answer> tags.
The JSON must contain exactly one key: "query".
The value must be a single retrieval query string.
The value of "query" must be a JSON string; do not output a bare Boolean expression outside quotes.
Do not include explanations, scores, rationales, nested objects, candidate ids, or extra keys.

Example output format:
<answer>
{{ "query": "(\\"sports\\" OR \\"NBA\\" OR \\"Los Angeles Lakers\\" OR \\"LeBron James\\") AND (\\"playoffs\\" OR \\"trade rumors\\" OR \\"injury report\\")" }}
</answer>"""


def build_messages(*, recent_click_history: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(recent_click_history=recent_click_history or "none")},
    ]
