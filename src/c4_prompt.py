"""Prompts for Amazon-C4 complex product search.

C4 is structurally unlike the other three tasks and the intent set has to answer to that. Measured
on the 21,223 test queries:

* The query is a **first-person experience narrative** (mean 43.5 words, ~3 sentences) that
  ChatGPT paraphrased from a real review, so it is written in review register while the catalogue
  is written in listing register.
* **The query almost never names the product.** Content-word overlap with the target's title is
  0.100 mean / 0.071 median; **20.3% of queries share no content word at all** with it, and only
  **6.7%** contain the target's coarse category word.
* **There is no user history.** 20,838 distinct users over 21,223 queries (1.7% repeat), and no
  timestamps — so none of Beauty's four behavioural intents is even definable here:
  `personalized` / `brand_loyalty` need purchase history, `trending` needs time, and
  `complementary` would actively retrieve the wrong thing because C4's single ground truth *is*
  the queried object.

So the lanes are not behavioural modes and not paraphrase registers — they are four different
**inferences** to run on one under-specified narrative, each landing on a different part of a
product listing. Coverage of the signal each lane feeds on, measured by pattern match over the
test queries:

    object      always applicable — this is the inference the task is built around
    function    always applicable
    persona     26.8% carry user/situation cues (self-description, audience, body/size, prior kit)
    constraint  17.8% carry negations, 12.5% compatibility, 5.1% material

`persona` and `constraint` are therefore *conditionally* active, which is a real difference from
Beauty/MIND where every lane is always on, and the reason the gating analysis matters here.
"""
from __future__ import annotations

INTENT_LABELS = {
    "object": "Object identity",
    "function": "Function",
    "constraint": "Constraints",
    "persona": "User and situation",
}

_RETRIEVER_TAIL = (
    "A frozen dense embedding retriever encodes your description and ranks a catalogue of about "
    "1.06 million products by similarity, so describe the product itself the way its listing would "
    "read — category, product type, attributes, materials, size, compatibility, and brand where "
    "the request implies one. Do not describe the shopper's feelings, do not repeat their praise "
    "or complaints, and do not output ids, rankings, or reasoning. "
    "Return only one valid JSON object inside <answer> tags."
)

SYSTEM_PROMPTS = {
    "object": (
        "You infer WHAT PRODUCT a shopper is describing.\n\n"
        "The request is written as a personal experience and usually never names the product. Your "
        "job is the leap the shopper did not make for you: commit to a concrete product type — the "
        "noun a seller would put in the listing title — and describe that product. Name a specific "
        "category and type, not a vague 'device' or 'item'. Commit even when the request is "
        "ambiguous; a specific wrong guess is more useful here than a vague right one.\n\n"
        + _RETRIEVER_TAIL
    ),
    "function": (
        "You state WHAT PROBLEM a product solves, in the language a listing uses.\n\n"
        "Strip the request down to the job the product does and the outcome it produces, discarding "
        "praise, complaints, delivery issues and every other feeling. Then write that job the way a "
        "product listing's feature and benefit copy states it. Stay close to what the request "
        "actually asserts; do not invent capabilities it never mentions.\n\n"
        + _RETRIEVER_TAIL
    ),
    "constraint": (
        "You extract the PHYSICAL AND COMPATIBILITY REQUIREMENTS a product must satisfy.\n\n"
        "Look for material, size, capacity, weight, mechanism, power, fit and what it must work "
        "with or attach to. Where the request states a requirement negatively — something the "
        "product must not be, must not do, or must avoid — restate it as the positive property a "
        "listing would advertise instead, using the vocabulary of that product's own category. "
        "Describe the object by its specifications, and state only requirements this particular "
        "request supports; if it gives no physical or compatibility requirement at all, describe "
        "the product's ordinary specifications rather than inventing a restriction. Do not guess a "
        "product category that the requirements do not support.\n\n"
        + _RETRIEVER_TAIL
    ),
    "persona": (
        "You infer WHO is using the product and IN WHAT SITUATION, and what that implies about it.\n\n"
        "Read the request for the user and the setting: who they are, who it is for, their body or "
        "ability, where and when it is used, what they already own and what they are comparing it "
        "against. Then describe the product a listing would target at exactly that person and "
        "setting, stating the audience and use context the way listing copy does. If the request "
        "carries no cue about the user or the situation, say so by describing the most likely "
        "everyday use setting rather than inventing a persona.\n\n"
        + _RETRIEVER_TAIL
    ),
}

INTENT_OBJECTIVES = {
    "object": (
        "Decide what product this actually is and name it concretely — the category and product "
        "type a seller would use in the title — then describe that product with its typical "
        "attributes. Commit to one specific type rather than hedging across several."
    ),
    "function": (
        "State the job this product does and the outcome it produces, in listing feature/benefit "
        "language, with the shopper's feelings and any delivery or service complaints removed."
    ),
    "constraint": (
        "List the physical and compatibility requirements the product must meet — material, size, "
        "capacity, mechanism, fit, what it attaches to or works with — restating anything phrased "
        "as a 'must not' as the positive property a listing would advertise, in the vocabulary of "
        "this product's own category."
    ),
    "persona": (
        "Identify the user and the situation from the request, then describe the product aimed at "
        "that audience and that use context, in the way a listing states who a product is for."
    ),
}

USER_TEMPLATE = """Generate one internal product-retrieval description for this shopping request.

[SHOPPER'S REQUEST]
{query}

[WHAT TO INFER]
{intent_label}

[OBJECTIVE]
{intent_objective}

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write one coherent natural-language description of the product listing to retrieve, normally 40-100 tokens and never more than 220 tokens.
- Write it the way a product listing reads. Do NOT describe the shopper and do NOT open with "The shopper..." or "This person...".
- Ground every detail in the request. Do not invent a brand, a price, or a specification the request gives no basis for.
- Do not enumerate alternatives, and do not output product ids, rankings, scores, bullet lists, Boolean syntax, or explanations.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "one natural-language product-retrieval description"}}
</answer>"""


def build_messages(*, intent: str, query: str) -> list[dict[str, str]]:
    if intent not in INTENT_LABELS:
        raise ValueError(f"unknown intent: {intent}")
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[intent]},
        {"role": "user", "content": USER_TEMPLATE.format(
            query=query.strip() or "none",
            intent_label=INTENT_LABELS[intent],
            intent_objective=INTENT_OBJECTIVES[intent])},
    ]


# ---------------------------------------------------------------------------
# Single-query arm: the same four inferences folded into ONE description and one
# retrieval. Holds the information constant and removes only the decomposition.
# ---------------------------------------------------------------------------

SINGLE_SYSTEM = (
    "You infer what product a shopper is describing and write one internal retrieval description "
    "for it.\n\n"
    "The request is written as a personal experience and usually never names the product, so you "
    "have to weigh several things at once in a single description:\n"
    "- Object identity: what product type this actually is — the noun a seller would use.\n"
    "- Function: the job it does and the outcome it produces.\n"
    "- Constraints: material, size, capacity, mechanism, fit, what it must work with.\n"
    "- User and situation: who it is for and where it is used.\n\n"
    "Fold whichever of these the request supports into one coherent product listing; do not emit "
    "separate descriptions and do not label the parts.\n\n" + _RETRIEVER_TAIL
)
SINGLE_OBJECTIVE = (
    "Weigh all four at once — what the product is, what job it does, what specifications it must "
    "meet, and who and what setting it is for — and write ONE product-retrieval description that "
    "best matches the product being described, with concrete category, type, attributes and use "
    "context."
)


def build_single_messages(*, query: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SINGLE_SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(
            query=query.strip() or "none",
            intent_label="All of the above at once",
            intent_objective=SINGLE_OBJECTIVE)},
    ]


# ---------------------------------------------------------------------------
# Set v1 — the first proposal, kept so the three candidate lane sets can be run head to head.
#
# v1's premise is different from the set above and has to be preserved to be tested: its lanes are
# **register rewrites**, not inferences about the shopper. The observation behind it is that C4's
# item text is `Title. Product Description …`, i.e. two languages in one field — the title is nouns
# and specs, the description is benefits and situations — while the query is written in review
# register and sits near neither. So each v1 lane rewrites the request into a different part of
# that item text. `persona` has no counterpart here; that lane is exactly what v2 added.
# ---------------------------------------------------------------------------

V1_LANES = ["v1_literal", "v1_category", "v1_constraint"]

V1_LABELS = {
    "v1_literal": "Literal restatement",
    "v1_category": "Unstated product category",
    "v1_constraint": "Physical and usage constraints",
}

V1_SYSTEM = {
    "v1_literal": (
        "You restate a shopping request as the product listing text that would match it.\n\n"
        "Keep to what the request literally says the product does and is, dropping only what a "
        "catalogue can never match: praise, complaints, shipping and seller remarks, and other "
        "commentary about the buying experience. Add nothing the request does not state. This is a "
        "faithful restatement into listing language, not an inference about the shopper.\n\n"
        + _RETRIEVER_TAIL
    ),
    "v1_category": (
        "You name the PRODUCT CATEGORY a shopping request never says out loud.\n\n"
        "C4 requests describe an experience and typically omit the product noun entirely. Output "
        "the category and product-type vocabulary a seller would put in the listing title — the "
        "words a catalogue actually indexes — together with the closely related product types the "
        "same request could mean. Lead with the single most likely product type. Write listing "
        "title language, not a sentence about the shopper.\n\n"
        + _RETRIEVER_TAIL
    ),
    "v1_constraint": (
        "You state the PHYSICAL AND USAGE CONSTRAINTS a product must satisfy.\n\n"
        "Cover material, size, capacity, weight, mechanism, power, fit, what it must work with or "
        "attach to, and the setting it is used in. Where the request states a requirement "
        "negatively, restate it as the positive property a listing would advertise, using the "
        "vocabulary of that product's own category. State only constraints this request supports.\n\n"
        + _RETRIEVER_TAIL
    ),
}

V1_OBJECTIVES = {
    "v1_literal": (
        "Restate what the request literally says the product is and does, in product listing "
        "language, with buying-experience commentary removed and nothing added."
    ),
    "v1_category": (
        "Name the product category and product type the request never states, in listing title "
        "vocabulary, leading with the most likely type."
    ),
    "v1_constraint": (
        "State the material, size, capacity, mechanism, fit, compatibility and setting the product "
        "must satisfy, with every 'must not' restated as the positive property a listing advertises."
    ),
}


def build_v1_messages(*, intent: str, query: str) -> list[dict[str, str]]:
    if intent not in V1_LABELS:
        raise ValueError(f"unknown v1 lane: {intent}")
    return [
        {"role": "system", "content": V1_SYSTEM[intent]},
        {"role": "user", "content": USER_TEMPLATE.format(
            query=query.strip() or "none",
            intent_label=V1_LABELS[intent],
            intent_objective=V1_OBJECTIVES[intent])},
    ]


# ---------------------------------------------------------------------------
# Set v4 — review register.
#
# Rec-R1 reports that on Amazon-C4 "prompting alone with generic query rewriting yields limited or
# even negative impact", and that what recovered it was a prompt aligned to the retriever's
# pretraining distribution: rewrite the query as if a customer were writing a review after using
# the product. We measured the same degradation (every listing-register lane lost to the raw query
# by a significant margin), and the sets above all push the opposite way — each one instructs the
# model to "describe the product itself the way its listing would read".
#
# C4 queries are themselves ChatGPT paraphrases of real reviews, so the raw query already sits in
# review register. That is the confound these lanes isolate: is the raw query's advantage about
# REGISTER (it reads like a review) or about CONTENT (rewriting drops information)? These lanes
# keep the register and vary only what each one attends to.
# ---------------------------------------------------------------------------

V4_LANES = ["rev_use", "rev_problem", "rev_spec", "rev_compare"]

V4_LABELS = {
    "rev_use": "A review about living with it",
    "rev_problem": "A review about the problem it solved",
    "rev_spec": "A review about its concrete properties",
    "rev_compare": "A review that compares it to alternatives",
}

_REVIEW_TAIL = (
    "Write it as a real customer review: first person, past tense, casual and specific, the way "
    "someone actually writes after using a product for a while. Name the product type plainly at "
    "least once, the way a customer would refer to it. Do not write listing or marketing copy, do "
    "not use bullet points or specifications tables, and do not output ids, rankings or reasoning. "
    "A frozen dense embedding retriever encodes what you write and ranks a catalogue of about 1.06 "
    "million products by similarity. Return only one valid JSON object inside <answer> tags."
)

V4_SYSTEM = {
    "rev_use": (
        "You write the customer review that this shopping request would turn into.\n\n"
        "Focus on ordinary use: what the product is, how the reviewer uses it day to day, where "
        "and how often, and what using it is actually like. Commit to a concrete product type "
        "even when the request never names one — a review always knows what it is reviewing.\n\n"
        + _REVIEW_TAIL
    ),
    "rev_problem": (
        "You write the customer review that this shopping request would turn into.\n\n"
        "Focus on the problem: what was wrong before, what the reviewer needed fixed, and what "
        "changed after they got this product. Write the before-and-after the way a reviewer "
        "tells it, staying with what the request actually claims.\n\n"
        + _REVIEW_TAIL
    ),
    "rev_spec": (
        "You write the customer review that this shopping request would turn into.\n\n"
        "Focus on the concrete properties a reviewer remarks on after handling the thing: what it "
        "is made of, how big or heavy it is, how it fits or attaches, how it is powered, how it "
        "has held up. Where the request says something must NOT happen, write it as the reviewer "
        "noting that it does not happen. Stay with properties the request supports.\n\n"
        + _REVIEW_TAIL
    ),
    "rev_compare": (
        "You write the customer review that this shopping request would turn into.\n\n"
        "Focus on comparison and fit to the person: who the reviewer is or who it is for, what "
        "they used or owned before, and how this compares to the alternatives they tried. If the "
        "request carries no cue about the reviewer or about anything they compared it to, write "
        "the review of a typical buyer for this kind of product instead of inventing details.\n\n"
        + _REVIEW_TAIL
    ),
}

V4_OBJECTIVES = {
    "rev_use": "Write the review of someone who uses this day to day, naming the product plainly.",
    "rev_problem": "Write the review that tells what was wrong before and what this fixed.",
    "rev_spec": "Write the review that remarks on material, size, fit, power and durability.",
    "rev_compare": "Write the review that says who it is for and how it compares to what came before.",
}

REVIEW_USER_TEMPLATE = """Write one customer review for the product this shopping request is about.

[SHOPPER'S REQUEST]
{query}

[WHAT THIS REVIEW FOCUSES ON]
{intent_label}

[OBJECTIVE]
{intent_objective}

[REQUIREMENTS]
- 40-100 words, normally three or four sentences, never more than 220 tokens.
- First person, past tense, casual and concrete — an actual review, not an advertisement.
- Ground every detail in the request; invent no brand, price or specification it gives no basis for.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "the review text"}}
</answer>"""


def build_v4_messages(*, intent: str, query: str) -> list[dict[str, str]]:
    if intent not in V4_LABELS:
        raise ValueError(f"unknown v4 lane: {intent}")
    return [
        {"role": "system", "content": V4_SYSTEM[intent]},
        {"role": "user", "content": REVIEW_USER_TEMPLATE.format(
            query=query.strip() or "none",
            intent_label=V4_LABELS[intent],
            intent_objective=V4_OBJECTIVES[intent])},
    ]


# Rec-R1's single review rewrite, reproduced as the control: one lane, no decomposition. Any gain
# the v4 set shows over this is decomposition; any gain THIS shows over the listing-register single
# query is register.
REV_SINGLE_SYSTEM = (
    "You write the customer review that this shopping request would turn into.\n\n"
    "Rewrite the request as if you are a real customer writing a natural, authentic review after "
    "using the product. Make it casual, personal and based on experience, keep the meaning of the "
    "request, and include specific comments about how the product performed. Commit to a concrete "
    "product type even when the request never names one.\n\n" + _REVIEW_TAIL
)


def build_rev_single_messages(*, query: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": REV_SINGLE_SYSTEM},
        {"role": "user", "content": REVIEW_USER_TEMPLATE.format(
            query=query.strip() or "none",
            intent_label="Everything at once — one review",
            intent_objective=("Write one review that covers what it is, what it fixed, what it is "
                              "like to use, and who it suits."))},
    ]
