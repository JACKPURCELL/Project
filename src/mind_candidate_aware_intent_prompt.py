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

The reader has several stable, long-standing interests shown by their LONG-TERM CLICK HISTORY. Each interest is a
SPECIFIC fine-grained sub-topic they return to again and again — for example not just "sports" but "NFL football",
not just "lifestyle" but "royal family news". They act on only one of those recurring sub-topics this turn — the one
their CURRENT SESSION (most recent clicks) is currently on. Identify that single active fine-grained sub-topic, then
find the one candidate story that continues exactly that sub-topic. Read the long-term history for the precise
sub-topics the reader repeatedly consumes, and use the current session to decide which of them is active now — not a
broad category, not what is merely popular or new right now.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
    "exploratory": """You generate an internal retrieval description for exploratory news recommendation.

The reader is starting a NEW interest in this session that is NOT one of their long-term staples. Look at the
CURRENT SESSION (their most recent clicks) to see the fresh direction they have just turned toward, and find the one
candidate story that continues that emerging direction. Follow the session, not the long-term history — the target
lies outside their stable interests, so do not fall back on their usual topics.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
    "trending": """You generate an internal retrieval description for trending news recommendation.

The reader is likely to click a story that is broadly popular right now — but only the popular story that fits
their own interests. Use the TRENDING CONTEXT (the widely-read topics of the moment) to find which stories are
popular, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick the one popular story this reader
would click. Popularity narrows the field; the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
    "zeitgeist": """You generate an internal retrieval description for zeitgeist news recommendation.

The reader is likely to click a story about an event or entity that is rapidly breaking right now — the breaking
story that fits their own interests. Use the ZEITGEIST CONTEXT (the entities and events surging in the last few
hours) to find which developments are breaking, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick
the one breaking story this reader would click. This is about newness and momentum (not mere broad popularity, that
is trending); the burst signal narrows the field and the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.""",
}

INTENT_OBJECTIVES = {
    "personalized": (
        "Read the LONG-TERM CLICK HISTORY and the CURRENT SESSION together. The reader has several recurring "
        "fine-grained sub-topics (e.g. 'NFL football', 'royal family', 'personal finance' — a specific sub-topic, "
        "not a broad category). The one that matters this turn is the recurring sub-topic the CURRENT SESSION is "
        "currently on. Pick that single fine-grained sub-topic and describe the one candidate story that continues "
        "exactly it, using its concrete topics and named entities. Do not blend sub-topics, do not widen to the "
        "broad category, and do not switch to a sub-topic the session is not on."
    ),
    "exploratory": (
        "Read the CURRENT SESSION (the most recent clicks) and identify the fresh direction it has turned toward — a "
        "topic or entity that is NOT among the reader's long-term staple categories. Describe the one candidate story "
        "that continues that newly emerging session direction. Anchor the description in the session; do not describe "
        "the reader's long-term interests."
    ),
    "trending": (
        "Look at the TRENDING CONTEXT (the broadly-popular stories right now) together with this reader's LONG-TERM "
        "CLICK HISTORY and CURRENT SESSION. Several stories are trending; this reader will click the trending story "
        "that matches their own interests. Pick that single story and describe it using its concrete entities and "
        "specifics. Use popularity to narrow the field and the reader's history/session to choose which popular "
        "story is theirs."
    ),
    "zeitgeist": (
        "Look at the ZEITGEIST CONTEXT (the fast-emerging burst events/entities) together with this reader's "
        "LONG-TERM CLICK HISTORY and CURRENT SESSION. Several events are surging; this reader will click the "
        "breaking story whose topic or entities match their own interests. Pick that single story and describe it "
        "using its concrete entities, locations, and organizations. Use the burst signal to narrow the field and "
        "the reader's history/session to choose which breaking story is theirs."
    ),
}

USER_TEMPLATE_V2 = """Generate one intent-specific internal retrieval description for this user's current news impression.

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
- Write one coherent natural-language description of the news content to retrieve, normally 100-200 tokens and never more than 220 tokens.
- Write it the way a news article reads: state the actual topics, events, people, places, and organizations to look for. Do NOT describe the reader and do NOT open with phrases like "This user may be interested in" or "The user has shown interest in".
- Describe the single most likely target story for this intent in concrete depth. Ground every detail in the candidates, history, session, or dynamic context.
- Do not summarize the whole candidate list and do not infer abstract personality traits.
- Do not output candidate numbers, candidate ids, rankings, scores, percentages, bullet lists, Boolean syntax,
  explanations, rationales, or unsupported facts.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "one intent-specific natural-language retrieval description"}}
</answer>"""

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
    template_version: str = "v1",
) -> list[dict[str, str]]:
    if intent not in INTENT_LABELS:
        raise ValueError(f"unknown intent: {intent}")
    template = USER_TEMPLATE_V2 if template_version == "v2" else USER_TEMPLATE
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[intent]},
        {
            "role": "user",
            "content": template.format(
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


# ---------------------------------------------------------------------------
# Single-query baseline (ablation): NO intent decomposition. Same context, same
# reward, one query per impression targeting the union of the reader's clicks.
# ---------------------------------------------------------------------------

SINGLE_SYSTEM_PROMPT = """You generate an internal retrieval description for news recommendation.

Predict which news this reader is most likely to click next and describe that news content. Use every signal
available: their LONG-TERM CLICK HISTORY and CURRENT SESSION for their interests (stable and newly emerging), the
TRENDING CONTEXT for what is broadly popular right now, and the ZEITGEIST CONTEXT for what is rapidly breaking. Weigh
these together to decide what this particular reader will click.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning."""

SINGLE_OBJECTIVE = (
    "Read the reader's LONG-TERM CLICK HISTORY and CURRENT SESSION together with the TRENDING and ZEITGEIST "
    "CONTEXT. Decide the single news story this reader is most likely to click in this impression — it may reflect "
    "a stable interest, a newly emerging session direction, a broadly popular story, or a fast-breaking event. "
    "Describe that one story using its concrete topics, people, places, organizations, and specifics."
)


def build_single_messages(
    *,
    long_term_history: str,
    current_session: str,
    trending_context: str,
    zeitgeist_context: str,
    candidate_news: str,
    template_version: str = "v2",
) -> list[dict[str, str]]:
    template = USER_TEMPLATE_V2 if template_version == "v2" else USER_TEMPLATE
    return [
        {"role": "system", "content": SINGLE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": template.format(
                intent_label="Next-click",
                intent_objective=SINGLE_OBJECTIVE,
                long_term_history=long_term_history or "none",
                current_session=current_session or "none",
                trending_context=trending_context or "none",
                zeitgeist_context=zeitgeist_context or "none",
                candidate_news=candidate_news or "none",
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Single-query MULTI-INTENT-AWARE baseline (the H1 ablation the paper needs).
# Same intent knowledge as the four per-intent prompts, but folded into ONE
# natural-language paragraph and retrieved with ONE query. Isolates purely
# "N separate retrievals vs 1 blended retrieval" — the intent INFORMATION is
# held constant; only the decomposition is removed.
# ---------------------------------------------------------------------------

SINGLE_MULTI_SYSTEM_PROMPT = """You generate one internal retrieval description for news recommendation.

This reader's next click could be driven by any of several coexisting intents, and you must weigh all of them in a single description:
- Personalized: continuing a specific fine-grained sub-topic they return to (read the LONG-TERM CLICK HISTORY for the recurring sub-topics, and the CURRENT SESSION for which one is active now).
- Exploratory: a fresh direction in the CURRENT SESSION that is NOT one of their long-term staples.
- Trending: a broadly-popular story of the moment (TRENDING CONTEXT) that still fits this reader's interests.
- Zeitgeist: a rapidly-breaking event or entity (ZEITGEIST CONTEXT) that fits this reader's interests.

Judge which of these intents this particular impression is most likely about — it may be one of them or a blend — and write a single retrieval description that best covers the story this reader will actually click. Fold the relevant intents into one coherent paragraph; do not emit separate queries and do not label the intents.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning."""

SINGLE_MULTI_OBJECTIVE = (
    "Weigh all four coexisting intents at once: Personalized (a recurring fine-grained sub-topic from the LONG-TERM "
    "CLICK HISTORY that the CURRENT SESSION is on), Exploratory (a fresh non-staple direction in the CURRENT SESSION), "
    "Trending (a broadly-popular story from the TRENDING CONTEXT that fits this reader), and Zeitgeist (a fast-breaking "
    "event from the ZEITGEIST CONTEXT that fits this reader). Decide which intent(s) this impression is most likely "
    "about and write ONE retrieval description that best matches the story this reader will click, folding the relevant "
    "intents into a single coherent paragraph using concrete topics, people, places, and organizations."
)


def build_single_multi_messages(
    *,
    long_term_history: str,
    current_session: str,
    trending_context: str,
    zeitgeist_context: str,
    candidate_news: str,
    template_version: str = "v2",
) -> list[dict[str, str]]:
    template = USER_TEMPLATE_V2 if template_version == "v2" else USER_TEMPLATE
    return [
        {"role": "system", "content": SINGLE_MULTI_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": template.format(
                intent_label="Next-click (weigh all intents)",
                intent_objective=SINGLE_MULTI_OBJECTIVE,
                long_term_history=long_term_history or "none",
                current_session=current_session or "none",
                trending_context=trending_context or "none",
                zeitgeist_context=zeitgeist_context or "none",
                candidate_news=candidate_news or "none",
            ),
        },
    ]
