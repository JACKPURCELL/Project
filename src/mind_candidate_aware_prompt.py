"""Joint four-intent prompt for candidate-aware MIND query generation."""
from __future__ import annotations


SOURCES = ("Personalized", "Exploratory", "Trending", "Zeitgeist")

SYSTEM_PROMPT = """You generate candidate-aware internal retrieval descriptions for personalized news recommendation.

The current impression's candidate news is visible so that each description can focus on content that is actually available now. A frozen dense embedding retriever uses each description to rank those candidates. You generate retrieval descriptions, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning."""


USER_TEMPLATE = """Generate four distinct internal retrieval descriptions for this user's current news impression.

[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
{long_term_history}

[CURRENT SESSION]
The most recent clicks before this impression. The current clicked news is never shown as clicked.
{current_session}

[TRENDING CONTEXT]
Popular topics available before this impression.
{trending_context}

[ZEITGEIST CONTEXT]
Burst events and entities available before this impression.
{zeitgeist_context}

[CURRENT IMPRESSION CANDIDATES]
These are all news articles available for ranking in this impression. Their display numbers are reading aids only, not stable ids. No click labels are shown.
{candidate_news}

[INTENT OBJECTIVES]
Personalized: Focus on available candidate content that matches stable, repeatedly demonstrated interests. Use the current session only to refine those interests.

Exploratory: Focus on a concrete adjacent or emerging direction supported by the available candidates and a weaker historical signal, current-session signal, or clear semantic bridge. It must be meaningfully different from the dominant Personalized direction.

Trending: Focus on specific available candidate stories that connect currently popular topics to this user's demonstrated interests. Do not summarize every trend.

Zeitgeist: Focus on specific available candidate stories about rapidly developing events, entities, locations, or organizations that this user may care about now. Emphasize likely follow-up coverage, not a general profile.

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Each value must be one coherent natural-language retrieval description, normally 100-200 tokens and never more than 220 tokens.
- Describe the desired news content directly, for example: "This user may be interested in coverage of..."
- Concentrate on one to three coherent candidate-supported themes per intent. Do not summarize the whole candidate list.
- Include concrete retrievable topics, named entities, events, locations, organizations, and reporting angles when supported by the input.
- Keep the four intents distinct. In particular, Exploratory must not restate Personalized, and Trending/Zeitgeist must use their corresponding context when relevant.
- Do not output candidate numbers, candidate ids, rankings, scores, percentages, bullet lists, Boolean syntax, explanations, rationales, or unsupported facts.

[OUTPUT]
Return exactly one flat JSON object inside <answer> tags with exactly these four keys and string values:

<answer>
{{
  "Personalized": "one natural-language retrieval description",
  "Exploratory": "one natural-language retrieval description",
  "Trending": "one natural-language retrieval description",
  "Zeitgeist": "one natural-language retrieval description"
}}
</answer>"""


def build_messages(
    *,
    long_term_history: str,
    current_session: str,
    trending_context: str,
    zeitgeist_context: str,
    candidate_news: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                long_term_history=long_term_history or "none",
                current_session=current_session or "none",
                trending_context=trending_context or "none",
                zeitgeist_context=zeitgeist_context or "none",
                candidate_news=candidate_news or "none",
            ),
        },
    ]

