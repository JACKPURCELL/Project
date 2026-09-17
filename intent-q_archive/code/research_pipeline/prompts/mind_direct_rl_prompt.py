"""Prompt utilities for the MIND direct-RL / no-warmup branch."""
from __future__ import annotations

from sft_common import SOURCES

SOURCE_KEYS = {
    "personalized": "Personalized",
    "exploratory": "Exploratory",
    "trending": "Trending",
    "zeitgeist": "Zeitgeist",
}

JSON_KEYS = [SOURCE_KEYS[s] for s in SOURCES]

SYSTEM_PROMPT = (
    "You generate internal retrieval queries for personalized news recommendation.\n\n"
    "You may think internally. After any thinking content, the final answer must be only "
    "a valid JSON object inside <answer> tags. Keep any thinking brief and do not analyze "
    "clicked articles one by one."
)

USER_TEMPLATE = """Given a user's profile, recent clicked news, current session, and current news context, generate internal retrieval queries for multiple intent sources.

These queries are used by a frozen retriever to find relevant news articles. They are not user-facing search queries. Each query can be longer than a normal search query and should be retrieval-oriented.

Use useful retrieval terms such as:
- news categories and subcategories
- named entities
- event names
- people, organizations, and locations
- topic keywords
- aliases or closely related phrases
- Boolean-style AND / OR groups when helpful

Each query should be compact but specific. Target 20-35 meaningful retrieval terms when useful. Include category/subcategory terms, 2-5 named entities or aliases, and discriminative event/topic words. Prefer concrete retrieval terms over generic words such as latest, update, news, or story. Avoid full-sentence explanations and avoid unrelated keyword stuffing.

Good query style:
(\"sports\" OR \"basketball\" OR \"NBA\" OR \"Los Angeles Lakers\" OR \"LeBron James\" OR \"Anthony Davis\" OR \"Western Conference\") AND (\"playoffs\" OR \"trade rumors\" OR \"injury report\" OR \"season preview\" OR \"coach interview\" OR \"roster changes\" OR \"game recap\")

Bad query style:
The user is interested in basketball news.

[USER PROFILE]
{user_profile}

[RECENT CLICK HISTORY]
Each item is a previously clicked news article.
{recent_click_history}

[CURRENT SESSION]
Recent clicks in the current session, if any.
{current_session}

[TRENDING CONTEXT]
Current globally trending topics, entities, or news before this moment.
{trending_context}

[ZEITGEIST CONTEXT]
Current burst events or entities before this moment.
{zeitgeist_context}

[INTENT SOURCES]
Personalized, Exploratory, Trending, Zeitgeist

[SOURCE GUIDE]
Personalized: generate a query matching the user's stable long-term interests.
Exploratory: generate a query outside the user's dominant historical interests but still plausibly interesting.
Trending: generate a query for currently popular news that this user may click.
Zeitgeist: generate a query for current burst events or entities that this user may care about.

[OUTPUT REQUIREMENTS]
Return exactly one JSON object inside <answer> tags.
The JSON must contain exactly these four keys:
"Personalized", "Exploratory", "Trending", "Zeitgeist".

Each value must be a single retrieval query string.
Do not include explanations, scores, rationales, nested objects, or extra keys.

Example output format:
<answer>
{{
  "Personalized": "(\\"sports\\" OR \\"basketball\\" OR \\"NBA\\" OR \\"Los Angeles Lakers\\" OR \\"LeBron James\\" OR \\"Anthony Davis\\" OR \\"Western Conference\\") AND (\\"playoffs\\" OR \\"trade rumors\\" OR \\"injury report\\" OR \\"season preview\\" OR \\"coach interview\\" OR \\"roster changes\\")",
  "Exploratory": "(\\"entertainment\\" OR \\"streaming television\\" OR \\"new movie release\\" OR \\"Netflix\\" OR \\"HBO\\" OR \\"celebrity interview\\" OR \\"film festival\\") AND (\\"review\\" OR \\"trailer\\" OR \\"box office\\" OR \\"behind the scenes\\" OR \\"cast announcement\\" OR \\"award nomination\\")",
  "Trending": "(\\"politics\\" OR \\"Washington\\" OR \\"White House\\" OR \\"Congress\\" OR \\"Senate\\" OR \\"House hearing\\" OR \\"Supreme Court\\") AND (\\"impeachment\\" OR \\"election campaign\\" OR \\"policy vote\\" OR \\"investigation\\" OR \\"press conference\\" OR \\"public reaction\\")",
  "Zeitgeist": "(\\"weather\\" OR \\"California wildfire\\" OR \\"Pacific Gas and Electric\\" OR \\"power outage\\" OR \\"evacuation order\\" OR \\"Los Angeles County\\" OR \\"emergency services\\") AND (\\"damage assessment\\" OR \\"rescue operations\\" OR \\"air quality\\" OR \\"road closure\\" OR \\"shelter locations\\" OR \\"state emergency\\")"
}}
</answer>

After any thinking content, write the final answer starting with <answer> and ending with </answer>."""


def split_context(context_text: str) -> tuple[str, str]:
    """Split the merged CONTEXT field into trending and zeitgeist blocks."""
    trending, zeitgeist = [], []
    for line in (context_text or "").splitlines():
        low = line.lower()
        if low.startswith("trending:"):
            trending.append(line.split(":", 1)[1].strip())
        elif low.startswith("zeitgeist:"):
            zeitgeist.append(line.split(":", 1)[1].strip())
        elif trending and not zeitgeist:
            trending.append(line.strip())
        elif zeitgeist:
            zeitgeist.append(line.strip())
    return "\n".join(x for x in trending if x) or "none", "\n".join(x for x in zeitgeist if x) or "none"


def build_joint_messages(
    *,
    user_profile: str,
    recent_click_history: str,
    current_session: str,
    trending_context: str,
    zeitgeist_context: str,
) -> list[dict[str, str]]:
    user = USER_TEMPLATE.format(
        user_profile=user_profile or "none",
        recent_click_history=recent_click_history or "none",
        current_session=current_session or "none",
        trending_context=trending_context or "none",
        zeitgeist_context=zeitgeist_context or "none",
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
