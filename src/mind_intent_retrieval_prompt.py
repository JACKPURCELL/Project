"""Intent-specific natural-language retrieval prompts for MIND."""
from __future__ import annotations

import re

INTENT_LABELS = {
    "personalized": "Personalized",
    "exploratory": "Exploratory",
    "trending": "Trending",
    "zeitgeist": "Zeitgeist",
}

SYSTEM_PROMPTS = {
    "personalized": """You predict the news content a user is likely to click because it matches their stable interests.

Write an internal natural-language retrieval description. A frozen dense embedding retriever compares it with
candidate news titles, abstracts, categories, and entities. The text is not user-facing. Return only a valid JSON
object inside <answer> tags.""",
    "exploratory": """You predict adjacent or emerging news interests a user could plausibly click beyond their dominant history.

Write an internal natural-language retrieval description. A frozen dense embedding retriever compares it with
candidate news titles, abstracts, categories, and entities. The text is not user-facing. Return only a valid JSON
object inside <answer> tags.""",
    "trending": """You predict which news from the currently available trending context a user is likely to click now.

Write an internal natural-language retrieval description. A frozen dense embedding retriever compares it with
candidate news titles, abstracts, categories, and entities. The text is not user-facing. Return only a valid JSON
object inside <answer> tags.""",
    "zeitgeist": """You predict which currently bursting events or entities a user is likely to click now.

Write an internal natural-language retrieval description. A frozen dense embedding retriever compares it with
candidate news titles, abstracts, categories, and entities. The text is not user-facing. Return only a valid JSON
object inside <answer> tags.""",
}

INTENT_OBJECTIVES = {
    "personalized": (
        "Describe the concrete news topics, entities, event types, and reporting angles this user is likely to "
        "prefer because they recur in the long-term history. Use the current session only to refine these stable "
        "interests. State likely interests directly; do not infer personality traits."
    ),
    "exploratory": (
        "Describe a concrete adjacent or emerging news direction this user may be interested in that is "
        "meaningfully different from the dominant long-term interests. Ground it in weaker historical signals, "
        "the current session, or a clear semantic bridge. Focus positively on the new direction rather than "
        "repeating the dominant history or defining exploration by negation."
    ),
    "trending": (
        "Select the specific currently trending stories, entities, topics, and related reporting angles this user "
        "may be interested in now. Connect them to demonstrated interests in the history or current session. "
        "Use exact names from the trending context when useful, but do not summarize every trend or write an "
        "abstract profile of the user."
    ),
    "zeitgeist": (
        "Select the specific burst events, entities, locations, organizations, and related developments this user "
        "may be interested in now. Prioritize exact names from the zeitgeist context and connect them to the "
        "user's demonstrated interests. Emphasize timely event coverage and likely follow-up developments, not "
        "personality traits or broad cultural commentary."
    ),
}

REQUIREMENTS = """[INTENT-SPECIFIC RETRIEVAL REQUIREMENTS]
- Write 100-250 tokens as one coherent natural-language paragraph.
- State what news this user may be interested in under the specified intent.
- Keep concrete retrievable content dense: topics, entities, events, locations, organizations, and reporting angles.
- Ground every detail in the supplied input or a close semantic implication.
- Prefer direct wording such as "This user may be interested in..." over abstract psychological interpretation.
- Do not use percentage sections, bullet lists, Boolean syntax, keyword lists, candidate IDs, explanations,
  rationales, unsupported specifics, or a fixed content template.

[OUTPUT]
Return exactly:
<answer>
{"query": "your intent-specific natural-language retrieval description"}
</answer>

The JSON must contain exactly one key named "query" with a string value."""

USER_TEMPLATE = """Generate one intent-specific internal retrieval description.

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

{intent_context}
{requirements}"""


def _intent_context(intent: str, trending_context: str, zeitgeist_context: str) -> str:
    if intent == "trending":
        return (
            "[TRENDING CONTEXT]\n"
            "Global trends available before the current impression.\n"
            f"{trending_context or 'none'}\n\n"
        )
    if intent == "zeitgeist":
        return (
            "[ZEITGEIST CONTEXT]\n"
            "Burst events and entities available before the current impression.\n"
            f"{zeitgeist_context or 'none'}\n\n"
        )
    return ""


def _drop_context_block(text: str, header: str) -> str:
    return re.sub(
        rf"\n\n\[{re.escape(header)}\]\n.*?(?=\n\n\[[A-Z][A-Z -]+\]\n|\Z)",
        "",
        text,
        flags=re.DOTALL,
    )


def build_intent_retrieval_messages(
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
        intent_context=_intent_context(intent, trending_context, zeitgeist_context),
        requirements=REQUIREMENTS,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[intent]},
        {"role": "user", "content": user},
    ]


def apply_intent_retrieval_prompt(
    messages: list[dict[str, str]], intent: str
) -> list[dict[str, str]]:
    if intent not in INTENT_OBJECTIVES:
        raise ValueError(f"unknown intent: {intent}")
    user = next(str(message["content"]) for message in messages if message["role"] == "user")
    marker = "[RETRIEVAL DESCRIPTION REQUIREMENTS]"
    if marker not in user:
        marker = "[USER DESCRIPTION REQUIREMENTS]"
    if marker not in user:
        marker = "[INTENT-SPECIFIC RETRIEVAL REQUIREMENTS]"
    if marker not in user:
        raise ValueError("MIND prompt has no requirements marker")
    context = user.split(marker, 1)[0].rstrip()
    context, replacements = re.subn(
        r"(?s)(\[INTENT OBJECTIVE\]\n).*?(\n\n\[LONG-TERM CLICK HISTORY\])",
        lambda match: f"{match.group(1)}{INTENT_OBJECTIVES[intent]}{match.group(2)}",
        context,
        count=1,
    )
    if replacements != 1:
        raise ValueError("MIND prompt has no intent-objective block")
    if intent != "trending":
        context = _drop_context_block(context, "TRENDING CONTEXT")
    if intent != "zeitgeist":
        context = _drop_context_block(context, "ZEITGEIST CONTEXT")
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[intent]},
        {"role": "user", "content": f"{context}\n\n{REQUIREMENTS}"},
    ]
