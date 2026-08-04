"""Prompts for ESCI (Amazon Shopping Queries) multi-intent generative retrieval.

Why ESCI matters for this paper: on MIND and Amazon Beauty the intents are *mined by our own
rules*, so a reviewer can ask whether the decomposition is an artifact of those rules. ESCI ships
HUMAN annotations of exactly the relation between a shopper's search query and a product:

  Exact       (E) — satisfies every specification in the query
  Substitute  (S) — does not satisfy all specifications but is a functional substitute
  Complement  (C) — does not satisfy the query, but is used together with an exact item

These three coexist for one and the same query and they compete: Exact dominates by volume
(~11.4 judged Exact vs ~2.9 Complement per query), so a single blended retrieval is structurally
pulled toward Exact and dilutes Complement. That is our thesis, now testable against third-party
human labels rather than our own heuristics.

Setting mirrors Amazon Beauty: FULL-CATALOG generative retrieval. The policy sees only the search
query (no candidate list — showing the judged pool would leak the labelled positives) and writes one
natural-language product description per intent; a frozen Qwen3-Embedding-4B ranks the whole
205k-product ESCI catalog.
"""
from __future__ import annotations

INTENTS = ("exact", "substitute", "complement")

INTENT_LABELS = {
    "exact": "Exact",
    "substitute": "Substitute",
    "complement": "Complement",
}

_RETRIEVER_TAIL = (
    "A frozen dense embedding retriever encodes your description and ranks the entire product "
    "catalog by similarity, so describe the target product listing itself — its category, product "
    "type, attributes, materials/ingredients, size/quantity, compatibility, and brand where the query "
    "implies one. Write it the way a product listing reads, not as a comment about the query or the "
    "shopper. Do not output product ids, rankings, or reasoning. Return only one valid JSON object "
    "inside <answer> tags."
)

SYSTEM_PROMPTS = {
    "exact": (
        "You generate an internal product-retrieval description for the EXACT intent of a shopping "
        "search query.\n\n"
        "An exact product satisfies EVERY specification stated or clearly implied by the query: the "
        "product type, and each qualifier the shopper attached to it (brand, model or compatibility, "
        "size or quantity, color, material, flavor, capacity, intended user, form factor). Describe the "
        "listing that a shopper would consider a direct, fully-specified match. Keep every constraint in "
        "the query and do not relax any of them, do not broaden to a related product type, and do not "
        "add specifications the query does not support.\n\n"
        + _RETRIEVER_TAIL
    ),
    "substitute": (
        "You generate an internal product-retrieval description for the SUBSTITUTE intent of a shopping "
        "search query.\n\n"
        "A substitute product does NOT satisfy every specification of the query, yet the shopper could "
        "still use it for the same purpose — it is a functional alternative. Typical substitutions relax "
        "exactly one or two of the query's qualifiers while preserving the underlying need: a different "
        "brand of the same item, a different size, count, capacity, color, flavor, or material, a "
        "different model or generation, or an adjacent product type that serves the same function. "
        "Describe one concrete alternative listing of this kind. Keep the shopper's purpose intact and "
        "state which specification is different, but do not describe an accessory or add-on product, and "
        "do not describe the exact match itself.\n\n"
        + _RETRIEVER_TAIL
    ),
    "complement": (
        "You generate an internal product-retrieval description for the COMPLEMENT intent of a shopping "
        "search query.\n\n"
        "A complement product does NOT fulfill the query at all, but is used TOGETHER WITH the product "
        "the query asks for: an accessory, refill, consumable, replacement part, protective case, mount "
        "or bracket, cable or adapter, cleaning or maintenance item, or a companion product the same task "
        "requires (for example, for a printer: ink cartridges and paper; for a bicycle: a helmet, pump, or "
        "lock; for a hair dryer: a heat-protectant spray or diffuser attachment). Decide the single most "
        "likely companion item for this query and describe that listing, keeping it compatible with the "
        "product and brand the query implies. Do not describe the queried product itself and do not "
        "describe a substitute for it — the item you describe must be a different product that is bought "
        "alongside it.\n\n"
        + _RETRIEVER_TAIL
    ),
}

INTENT_OBJECTIVES = {
    "exact": (
        "Read the SEARCH QUERY, make every specification in it explicit, and describe the one product "
        "listing that satisfies all of them. Preserve the product type and every qualifier the shopper "
        "gave; add only detail that the query itself supports."
    ),
    "substitute": (
        "Read the SEARCH QUERY, identify the shopper's underlying purpose, and describe one product "
        "listing that serves that purpose while differing from the query on one or two specifications "
        "(brand, size, count, model, color, material, or an adjacent product type). It must remain "
        "usable in place of what was asked for, not alongside it."
    ),
    "complement": (
        "Read the SEARCH QUERY, infer what the shopper will need in order to use the queried product, "
        "and describe one companion listing — an accessory, refill, part, or paired item bought together "
        "with it. It must be compatible with the queried product but must not be the product itself or a "
        "replacement for it."
    ),
}

USER_TEMPLATE = """Generate one intent-specific internal product-retrieval description for this shopping search query.

[SEARCH QUERY]
{query}

[INTENT]
{intent_label}

[INTENT OBJECTIVE]
{intent_objective}

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write one coherent natural-language description of the product listing to retrieve, normally 60-140 tokens and never more than 220 tokens.
- Write it the way a product listing reads: state the actual category, product type, attributes, materials or ingredients, size or quantity, compatibility, and brand when the query implies one. Do NOT describe the shopper and do NOT open with "The shopper...".
- Describe the single most likely target product for THIS intent in concrete depth, and keep it clearly distinct from what the other two intents (exact match, functional substitute, companion item) would retrieve.
- Do not enumerate many alternatives, and do not output product ids, rankings, scores, percentages, bullet lists, Boolean syntax, explanations, or unsupported specifics.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "one intent-specific natural-language product-retrieval description"}}
</answer>"""


def build_messages(*, intent: str, query: str) -> list[dict[str, str]]:
    if intent not in INTENT_LABELS:
        raise ValueError(f"unknown intent: {intent}")
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[intent]},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                query=query.strip() or "none",
                intent_label=INTENT_LABELS[intent],
                intent_objective=INTENT_OBJECTIVES[intent],
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Single-query ablation (H1): the SAME three-intent knowledge folded into ONE
# blended description, one retrieval instead of three.
# ---------------------------------------------------------------------------

SINGLE_MULTI_SYSTEM = """You generate one internal product-retrieval description for a shopping search query.

A shopper issuing this query may be served by products standing in any of three coexisting relations to it, and you must weigh all three in a single description:
- Exact: a listing that satisfies every specification stated or implied by the query.
- Substitute: a listing that relaxes one or two of those specifications but is still a functional alternative for the same purpose.
- Complement: a listing that does not fulfill the query but is bought and used together with it (accessory, refill, part, paired item).

Judge which of these relations this particular query is most likely to be satisfied by, and fold the relevant ones into one coherent paragraph. Do not emit separate descriptions and do not label the relations.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so describe product content itself: category, product type, attributes, materials or ingredients, size or quantity, compatibility, and brand where the query implies one. Do not output product ids, rankings, or reasoning.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning."""

SINGLE_MULTI_OBJECTIVE = (
    "Read the SEARCH QUERY and decide which products would satisfy this shopper: the exact match, a "
    "functional substitute that differs on one or two specifications, and/or a companion item bought "
    "alongside it. Fold the relations that apply into ONE description of the product content to retrieve."
)


def build_single_multi_messages(*, query: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SINGLE_MULTI_SYSTEM},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                query=query.strip() or "none",
                intent_label="All relations (weigh exact, substitute, and complement)",
                intent_objective=SINGLE_MULTI_OBJECTIVE,
            ),
        },
    ]
