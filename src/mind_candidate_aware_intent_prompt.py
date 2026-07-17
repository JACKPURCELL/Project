"""Per-intent candidate-aware prompts for current-impression MIND retrieval."""
from __future__ import annotations


INTENT_LABELS = {
    "personalized": "Personalized",
    "exploratory": "Exploratory",
    "trending": "Trending",
    "zeitgeist": "Zeitgeist",
}

SYSTEM_PROMPTS = {
    "personalized": """You generate an internal retrieval description for personalized news recommendation.

Predict which content in the current impression the user is likely to click because it matches stable, repeatedly
demonstrated interests. A frozen dense embedding retriever uses the description to rank the visible candidates.
Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
    "exploratory": """You generate an internal retrieval description for exploratory news recommendation.

Predict an adjacent or emerging direction in the current impression that the user could plausibly click beyond
their dominant historical interests. A frozen dense embedding retriever uses the description to rank the visible
candidates. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
    "trending": """You generate an internal retrieval description for trending news recommendation.

Predict which currently popular content in the current impression this user is likely to click now. Connect the
available trending context to demonstrated interests. A frozen dense embedding retriever uses the description to
rank the visible candidates. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
    "zeitgeist": """You generate an internal retrieval description for zeitgeist news recommendation.

Predict which rapidly developing event or entity in the current impression this user is likely to click now.
Connect the available burst context to demonstrated interests. A frozen dense embedding retriever uses the
description to rank the visible candidates. Generate a retrieval description, not candidate ids and not a direct
ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
}

INTENT_OBJECTIVES = {
    "personalized": (
        "Focus on candidate content matching stable topics, entities, event types, and reporting angles that recur "
        "in the long-term history. Use the current session to refine, rather than replace, those stable interests."
    ),
    "exploratory": (
        "Focus on one concrete candidate-supported adjacent or emerging direction. Ground it in a weaker history "
        "signal, the current session, or a clear semantic bridge, and keep it meaningfully different from the "
        "dominant Personalized direction."
    ),
    "trending": (
        "Focus on one to three specific candidate stories connected to the current Trending context and the user's "
        "demonstrated interests. Prefer exact topics and entities over a summary of every trend."
    ),
    "zeitgeist": (
        "Focus on one to three specific candidate stories connected to current burst events, entities, locations, "
        "or organizations that this user may care about now. Emphasize timely developments and follow-up coverage."
    ),
}

USER_TEMPLATE = """Generate one intent-specific internal retrieval description for this user's current news impression.

[INTENT]
{intent_label}

[INTENT OBJECTIVE]
{intent_objective}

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
These are all news articles available for ranking in this impression. Their display numbers are reading aids only,
not stable ids. No click labels are shown.
{candidate_news}

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write one coherent natural-language retrieval description, normally 100-200 tokens and never more than 220 tokens.
- Describe the desired candidate news content directly, for example: "This user may be interested in coverage of..."
- Concentrate on one to three coherent candidate-supported themes for the specified intent.
- Include concrete retrievable topics, named entities, events, locations, organizations, and reporting angles when supported.
- Do not summarize the whole candidate list or infer abstract personality traits.
- Do not output candidate numbers, candidate ids, rankings, scores, percentages, bullet lists, Boolean syntax,
  explanations, rationales, or unsupported facts.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "one intent-specific natural-language retrieval description"}}
</answer>"""


def build_messages(
    *,
    intent: str,
    long_term_history: str,
    current_session: str,
    trending_context: str,
    zeitgeist_context: str,
    candidate_news: str,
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
                long_term_history=long_term_history or "none",
                current_session=current_session or "none",
                trending_context=trending_context or "none",
                zeitgeist_context=zeitgeist_context or "none",
                candidate_news=candidate_news or "none",
            ),
        },
    ]
