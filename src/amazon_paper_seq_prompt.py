"""Rec-R1-style prompt for Amazon Beauty sequential recommendation."""
from __future__ import annotations

import os

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. You first think about the reasoning process "
    "in the mind and then provide the user with the answer."
)

USER_TEMPLATE = """You are an intelligent shopping assistant that helps predict what users may want to purchase next. Below is a list of items a user has purchased recently. Your task is to infer one or multiple kinds of products they may want to buy next, and generate relevant query terms that can be used to search for these potential products.

Below is the user purchase history:
``` {purchase_history} ```

Show your work in <think> </think> tags. Your final response must be in JSON format within <answer> </answer> tags. The generated query should use Boolean operators (AND, OR) to structure your query logically. For example,
<answer>
{{ "query": xxx }}
</answer>."""

CONCISE_USER_TEMPLATE = """You are an intelligent shopping assistant that helps predict what users may want to purchase next. Below is a list of items a user has purchased recently. Your task is to infer one or multiple kinds of products they may want to buy next, and generate relevant query terms that can be used to search for these potential products.

Below is the user purchase history:
``` {purchase_history} ```

Think briefly if needed, then immediately output the final answer. The final answer must be exactly one JSON object within <answer> </answer> tags:
<answer>
{{ "query": "..." }}
</answer>

The query should be compact search terms for BM25 retrieval. Use product types, attributes, brands, ingredients, use cases, and Boolean operators (AND, OR) when helpful. Do not include explanations after </answer>."""


def build_messages(*, purchase_history: str) -> list[dict[str, str]]:
    style = os.environ.get("AMAZON_PAPER_SEQ_PROMPT_STYLE", "paper").strip().lower()
    template = CONCISE_USER_TEMPLATE if style == "concise" else USER_TEMPLATE
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": template.format(purchase_history=purchase_history or "none")},
    ]
