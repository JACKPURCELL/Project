"""Source-specific prompt for MIND semantic-retrieval GRPO."""
from __future__ import annotations

INTENT_LABELS = {
    "personalized": "Personalized",
    "exploratory": "Exploratory",
    "trending": "Trending",
    "zeitgeist": "Zeitgeist",
}

INTENT_GUIDES = {
    "personalized": (
        "Describe news matching the reader's stable, repeatedly observed long-term interests. "
        "Prioritize recurring topics, subtopics, entities, event types, and preferred reporting angles."
    ),
    "exploratory": (
        "Describe a positive news direction outside the reader's dominant historical interests but "
        "still plausibly attractive from adjacent interests or current-session behavior. Do not define "
        "it only by negating the reader's usual topics."
    ),
    "trending": (
        "Describe currently popular news most likely to interest this reader. Connect the pre-moment "
        "trending context to the reader's history instead of summarizing every global trend."
    ),
    "zeitgeist": (
        "Describe fast-developing burst events or entities this reader may care about, including the "
        "event type, public impact, locations, organizations, and useful reporting angles."
    ),
}

SYSTEM_PROMPT = """You generate an internal semantic retrieval description for personalized news recommendation.

The description is not shown to the user. A frozen dense embedding retriever uses it to rank news articles.
Write what relevant news articles should be about, using language likely to align with article categories,
titles, abstracts, entities, events, and reporting angles. Do not write a user-facing search query or explain
your reasoning. Return only a valid JSON object inside <answer> tags."""

USER_TEMPLATE = """Generate one intent-specific internal retrieval description.

[INTENT]
{intent_label}

[INTENT OBJECTIVE]
{intent_guide}

[LONG-TERM CLICK HISTORY]
Older clicked articles, excluding the current session.
{long_term_history}

[CURRENT SESSION]
The most recent clicks before the current impression. The current clicked target is not included.
{current_session}

[TRENDING CONTEXT]
Global trends available before the current impression.
{trending_context}

[ZEITGEIST CONTEXT]
Burst events and entities available before the current impression.
{zeitgeist_context}

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write 100-250 tokens; prefer 140-220 dense, non-repetitive tokens.
- Describe the content that relevant target news articles should contain.
- Cover several coherent relevance facets when supported by the input.
- You may express soft proportions such as "about 55%" to distinguish primary and secondary interests.
- Include concrete topics, event types, people, organizations, teams, locations, and article angles only
  when grounded in the input or its close semantic implications.
- Natural language is preferred. Do not use Boolean query syntax or keyword stuffing.
- Avoid generic text such as "the user likes news", unsupported entities, candidate IDs, explanations,
  rationales, and repeated filler.
- Avoid negative retrieval instructions such as "not sports"; state the desired direction positively.

Good style:
Primary relevance, about 55%: substantive reporting on professional basketball, including team performance,
playoff positioning, roster changes, player injuries, trades, coaching decisions, and post-game analysis.
Secondary relevance, about 30%: broader US professional sports stories involving major games, athlete health,
season previews, and tactical analysis. Remaining relevance, about 15%: consequential league-policy and
sports-business developments. Prefer reporting, analysis, previews, and interviews over generic summaries.

[OUTPUT]
Return exactly:
<answer>
{{"query": "your retrieval description"}}
</answer>

The JSON must contain exactly one key named "query" with a string value."""


def build_messages(
    *,
    intent: str,
    long_term_history: str,
    current_session: str,
    trending_context: str,
    zeitgeist_context: str,
) -> list[dict[str, str]]:
    if intent not in INTENT_LABELS:
        raise ValueError(f"unknown intent: {intent}")
    user = USER_TEMPLATE.format(
        intent_label=INTENT_LABELS[intent],
        intent_guide=INTENT_GUIDES[intent],
        long_term_history=long_term_history or "none",
        current_session=current_session or "none",
        trending_context=trending_context or "none",
        zeitgeist_context=zeitgeist_context or "none",
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
