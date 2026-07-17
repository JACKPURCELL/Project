"""Candidate MIND prompt that represents the reader rather than target articles."""
from __future__ import annotations

import re

INTENT_LABELS = {
    "personalized": "Personalized",
    "exploratory": "Exploratory",
    "trending": "Trending",
    "zeitgeist": "Zeitgeist",
}

SYSTEM_PROMPT = """You generate an internal natural-language description of a reader's likely interests for personalized news recommendation.

The description is not shown to the reader. A frozen dense embedding retriever uses it to rank news articles.
Describe the reader, not a list of entities and not instructions for what articles to retrieve. Ground the
description in the supplied history and pre-moment context. Return only a valid JSON object inside <answer> tags."""

INTENT_OBJECTIVES = {
    "personalized": (
        "Describe this reader's stable and repeatedly observed long-term interests, including stronger and "
        "weaker preferences that are supported by recurring behavior."
    ),
    "exploratory": (
        "Describe plausible adjacent or emerging interests this reader could enjoy that are meaningfully "
        "different from their dominant historical interests. Use weaker signals, the current session, or a "
        "clear semantic bridge from known interests as evidence. Do not make the dominant historical topics "
        "the main focus, merely paraphrase them, or define exploration only by negation. Describe the reader's "
        "positive openness to the new direction in natural language."
    ),
    "trending": (
        "Describe which currently popular developments this reader is most likely to care about, connecting "
        "current trends to the reader's demonstrated interests without summarizing every global trend."
    ),
    "zeitgeist": (
        "Describe which rapidly developing burst events or themes this reader is most likely to care about "
        "right now, based on the reader's history, current session, and the available pre-moment context."
    ),
}

REQUIREMENTS = """[USER DESCRIPTION REQUIREMENTS]
- Write 100-250 tokens as one coherent natural-language paragraph.
- Describe this reader's likely interests under the specified intent.
- Express stronger, weaker, stable, adjacent, or current interests naturally when supported by the input.
- Remain centered on the reader rather than listing topics or instructing what articles to retrieve.
- Ground every topic, person, organization, event, location, and preference in the supplied input or a close
  semantic implication.
- Do not use labeled percentage sections, bullet lists, Boolean syntax, keyword or entity lists, candidate IDs,
  explanations, rationales, unsupported specifics, or a fixed content template.

[OUTPUT]
Return exactly:
<answer>
{"query": "your natural-language reader description"}
</answer>

The JSON must contain exactly one key named "query" with a string value."""

USER_TEMPLATE = """Generate one intent-specific internal reader description.

[INTENT]
{intent_label}

[INTENT OBJECTIVE]
{intent_objective}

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

{requirements}"""


def build_user_description_messages(
    *,
    intent: str,
    long_term_history: str,
    current_session: str,
    trending_context: str,
    zeitgeist_context: str,
) -> list[dict[str, str]]:
    if intent not in INTENT_OBJECTIVES:
        raise ValueError(f"unknown intent: {intent}")
    user = USER_TEMPLATE.format(
        intent_label=INTENT_LABELS[intent],
        intent_objective=INTENT_OBJECTIVES[intent],
        long_term_history=long_term_history or "none",
        current_session=current_session or "none",
        trending_context=trending_context or "none",
        zeitgeist_context=zeitgeist_context or "none",
        requirements=REQUIREMENTS,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def apply_user_description_prompt(
    messages: list[dict[str, str]], intent: str
) -> list[dict[str, str]]:
    if intent not in INTENT_OBJECTIVES:
        raise ValueError(f"unknown intent: {intent}")
    user = next(str(message["content"]) for message in messages if message["role"] == "user")
    marker = "[RETRIEVAL DESCRIPTION REQUIREMENTS]"
    if marker not in user:
        raise ValueError("MIND prompt has no retrieval-requirements marker")
    context = user.split(marker, 1)[0].rstrip()
    context, replacements = re.subn(
        r"(?s)(\[INTENT OBJECTIVE\]\n).*?(\n\n\[LONG-TERM CLICK HISTORY\])",
        lambda match: (
            f"{match.group(1)}{INTENT_OBJECTIVES[intent]}{match.group(2)}"
        ),
        context,
        count=1,
    )
    if replacements != 1:
        raise ValueError("MIND prompt has no intent-objective block")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{context}\n\n{REQUIREMENTS}"},
    ]
