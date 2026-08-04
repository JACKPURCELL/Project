"""Shared helpers for evaluating our GRPO policies with an induced thinking phase.

Context: our three policies are trained from `Qwen3-4B-Instruct-2507`, the **non-thinking** half of
the 2507 split. Its chat template has no `enable_thinking` variable and never emits `<think>`, so the
`enable_thinking=False` that our eval scripts pass to `apply_chat_template` has always been silently
dropped. There is no flag to flip: thinking has to be induced.

Measured on MIND v7 (16 rows, greedy), the induction is not optional in either half:

  | condition                          | out tokens | strict parse |
  |------------------------------------|-----------:|-------------:|
  | control (no thinking)              |         79 |        16/16 |
  | `<think>\\n` prefix only            |         78 |         0/16 |
  | instruction only                   |         77 |        16/16 |
  | **instruction + `<think>\\n` prefix** |    **580** |    **16/16** |

The prefix alone does nothing but strip the `<answer>` wrapper the policy was RL'd to emit (it walks
straight into the JSON, so the strict parser scores every row 0 — a pure format artifact, not a
quality change). The instruction alone is ignored, because RL taught the policy to answer immediately.
Only both together produce an actual reasoning trace, and then the trained `<answer>` habit survives.

So `--thinking` = append the instruction to the last user turn AND seed the response with `<think>\\n`,
and raise the token budget (a 384-token cap would truncate a 580-token trace and score it 0, which
would measure the cap rather than thinking).
"""
from __future__ import annotations

import json
import re

# Deliberately generic: it names no dataset, no intent vocabulary and no domain, so the same wording
# is used on MIND, Beauty and ESCI. A per-dataset instruction would confound "thinking helps" with
# "this particular hint helps".
THINK_INSTRUCTION = (
    "\n\nBefore answering, think step by step inside <think> </think> tags: weigh the evidence in the "
    "context, consider what the target of this specific intent most likely is, and check that your "
    "description would retrieve it rather than a near-miss. Then give the final answer as JSON inside "
    "<answer> </answer> tags, in exactly the format specified above."
)

THINK_PREFIX = "<think>\n"


def render_prompts(tok, rows, thinking: bool, prompt_of=lambda r: r["prompt"]):
    """Chat-template a sequence of rows, optionally in the thinking condition.

    `enable_thinking` is intentionally not passed: this template has no such variable, so passing it
    only creates the impression that a mode is being selected.
    """
    out = []
    for r in rows:
        msgs = [dict(m) for m in prompt_of(r)]
        if thinking:
            msgs[-1]["content"] = msgs[-1]["content"] + THINK_INSTRUCTION
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append(text + THINK_PREFIX if thinking else text)
    return out


def strip_think(text: str) -> str:
    """Drop the reasoning trace, keeping only what follows it.

    The trace routinely contains draft queries and quoted candidate headlines, so handing the whole
    generation to a `"query"`-hunting regex would let a discarded draft win over the final answer.

    Measured caveat: because the `<think>` opener lives in the prompt rather than in the sampled
    output, these policies reason in plain prose and go straight to `<answer>` without ever emitting
    `</think>` (0/16 closed it). So the usual path here is the fallback, and `<answer>` — which the
    policy does still emit — is what actually delimits the answer. We prefer `</think>` when present
    and never *require* it, since requiring it would score every thinking row 0.
    """
    raw = text or ""
    if "</think>" in raw:
        return raw.split("</think>")[-1]
    return raw


def parse_query_thinking(text: str, mx: int = 220, salvage: bool = False) -> str:
    """Parse the final answer out of a (possibly thinking) generation.

    Applied to the post-`</think>` segment only. `salvage=False` keeps the training reward's
    strictness so the thinking and control arms are scored by the identical rule; `salvage=True`
    additionally accepts a bare JSON object or a loose `"query"` field, which separates "thinking made
    the retrieval worse" from "thinking made the policy drift off its trained output format".
    """
    body = strip_think(text)
    s = body.find("<answer>")
    if s >= 0:
        b = body[s + len("<answer>"):]
        e = b.find("</answer>")
        b = b if e < 0 else b[:e]
    elif salvage:
        b = body
    else:
        return ""
    v = None
    try:
        obj = json.loads(b.strip())
        if isinstance(obj, dict):
            v = obj.get("query")
    except Exception:  # noqa: BLE001
        if salvage:
            m = (re.search(r'"query"\s*:\s*"(.*?)"\s*[},]', b, re.S)
                 or re.search(r'"query"\s*:\s*"(.*)', b, re.S))
            v = m.group(1) if m else None
    if not isinstance(v, str) or not v.strip():
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


def think_stats(outs) -> dict:
    """Trace diagnostics, so a null result can be attributed rather than just reported."""
    n = len(outs) or 1
    toks = [len(o.outputs[0].token_ids) for o in outs]
    txt = [o.outputs[0].text or "" for o in outs]
    return dict(
        out_tok_mean=sum(toks) / n,
        out_tok_max=max(toks) if toks else 0,
        truncated=sum(1 for o in outs if o.outputs[0].finish_reason == "length"),
        closed_think=sum(1 for t in txt if "</think>" in t),
        has_answer=sum(1 for t in txt if "<answer>" in strip_think(t)),
        n=len(outs),
    )
