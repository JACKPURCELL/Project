"""Plan B: put `q + history-keywords` into the GRPO group as one of its rollouts.

The offline finding this exists to exploit: appending K history keywords to the policy's *own*
generated query raises held-out macro NDCG@10 on MIND from 0.4242 to 0.4495 (+0.0254), and beats
the global maximum of the vector-fusion alpha curve (+0.0152). Controls rule out the cheap
explanations -- another reader's keywords (`shuf-K`) score *negative*, raw leading text (`head-K`)
scores ~0. So the policy is capable of emitting a better query than it does; GRPO just never
explores toward it.

Rather than bolt a keyword-concatenation component onto inference (which decouples the behaviour
from the model and does not transfer to the full-catalogue settings), we hand the policy the target
as one sample in its own group and let the advantage decide. Nothing else changes:

  * no new loss term and no lambda -- that was plan A, and it was dropped;
  * the reward function is untouched: the augmented rollout is scored by the identical scorer;
  * `old_log_prob` is recomputed by the current actor *after* generation (verl's decoupled mode),
    so the injected sequence gets a correct log-prob and its importance ratio is exactly 1 on the
    first inner epoch. PPO clipping handles the rest.

Because the other rollouts in the group are left alone, `K = 0` is implicitly on the menu: on the
71.4% of rows where concatenation does not help, the augmented sample simply loses and its
advantage goes negative. The policy is never forced to imitate it.

This hook must run *before* `_balance_batch`, which reorders rows across DP ranks -- at that point
a group of `n` rollouts still occupies `n` contiguous rows (verl repeats with `interleave=True`).
The assertion below enforces that rather than trusting it.
"""
from __future__ import annotations

import json
import re
from typing import Any

import torch

from query_keywords import history_keywords

# K per intent, from the held-out per-intent selection in reports/fusion/CONCAT_holdout_fullhist.md.
# `exploratory` picked `new-K` there (keywords not already in the query); `kw-K` is used here for a
# single code path, and it was within 0.005 of `new-K` on that intent.
DEFAULT_K = {"personalized": 10, "exploratory": 15, "zeitgeist": 60, "trending": 0}

_ANSWER = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.S)


def _parse_query(text: str) -> str:
    """The query string out of a rollout, or '' if it did not parse. Mirrors the reward's parser."""
    m = _ANSWER.search(text or "")
    if not m:
        return ""
    try:
        obj = json.loads(m.group(1))
    except (ValueError, TypeError):
        return ""
    q = obj.get("query") if isinstance(obj, dict) else None
    return q.strip() if isinstance(q, str) else ""


def _render(query: str) -> str:
    return "<answer>" + json.dumps({"query": query}, ensure_ascii=False) + "</answer>"


def _user_text(raw_prompt: Any) -> str:
    """The user turn out of a chat-message list, whatever container TransferQueue hands back."""
    try:
        for m in list(raw_prompt):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content", ""))
    except TypeError:
        pass
    return ""


def _intent_of(row: dict[str, Any]) -> str:
    """Intent for one sample, from whichever of the dataset's non-tensor fields survived into tq."""
    for key in ("extra_info", "reward_model"):
        v = row.get(key)
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                continue
        if isinstance(v, dict):
            if "intent" in v:
                return str(v["intent"])
            gt = v.get("ground_truth")
            if isinstance(gt, str):
                try:
                    gt = json.loads(gt)
                except ValueError:
                    gt = None
            if isinstance(gt, dict) and "intent" in gt:
                return str(gt["intent"])
    return ""


def augment_agent_loop_output(output: Any, meta: dict[str, Any], tokenizer: Any, *,
                              n_rollouts: int, session_id: int,
                              k_by_intent: dict[str, int] | None = None) -> dict[str, float]:
    """Plan B, applied at generation time -- the only place where it is safe.

    Mutating a rollout after the fact does not work in verl's v1 trainer. `_agent_loop_postprocess`
    *derives* `input_ids`, `attention_mask`, `position_ids` and `loss_mask` from `response_ids`
    before writing to TransferQueue, and those derived fields are prompt+response length, so no
    amount of resizing response-length fields keeps them consistent. Six smoke runs died walking
    that dependency tree one stale field at a time. Here there is nothing to keep in sync: change
    `response_ids` before the derivation and verl rebuilds every dependent field itself.

    `AgentLoopOutput` carries exactly three things that describe the sampled tokens -- `response_ids`,
    `response_mask`, `response_logprobs` -- so those three are the whole contract.

    The agent loop runs one sample at a time and cannot see its siblings, so the last rollout of the
    group (`session_id == n_rollouts - 1`) is augmented with *its own* query rather than the best
    one's. Every sample in a group comes from the same policy and prompt, so this is the same
    intervention; it just needs no cross-sample coordination. The other n-1 rollouts are untouched,
    which is how `K = 0` stays on the menu: where concatenation does not help, the augmented sample
    simply earns a lower reward and its advantage goes negative.
    """
    k_by_intent = k_by_intent or DEFAULT_K
    if session_id != n_rollouts - 1:
        return {}
    intent = _intent_of(meta)
    k = int(k_by_intent.get(intent, 0))
    if not intent or k <= 0:
        return {"rollout_aug/skipped_intent": 1.0}
    text = tokenizer.decode(list(output.response_ids), skip_special_tokens=True)
    query = _parse_query(text)
    if not query:
        return {"rollout_aug/skipped_unparsable": 1.0}
    kw = history_keywords(_user_text(meta.get("raw_prompt")), intent, k)
    if not kw:
        return {"rollout_aug/skipped_no_keywords": 1.0}

    new_ids = tokenizer.encode(_render(query + " " + kw), add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not new_ids or new_ids[-1] != eos_id):
        new_ids.append(eos_id)

    output.response_ids = new_ids
    output.response_mask = [1] * len(new_ids)
    if getattr(output, "response_logprobs", None) is not None:
        # vLLM never scored this text, so there is no honest value; zeros keep the shape valid.
        # Nothing in training reads it while rollout-correction bypass mode is off -- `old_log_probs`
        # is recomputed by the actor on these exact tokens, which is the point of plan B.
        output.response_logprobs = [0.0] * len(new_ids)
    return {"rollout_aug/n_augmented": 1.0, "rollout_aug/added_words": float(len(kw.split()))}


def augment_rollouts_tq(
    batch: Any,
    tokenizer: Any,
    *,
    k_by_intent: dict[str, int] | None = None,
    source_slot: int = 0,
    target_slot: int = -1,
) -> dict[str, float]:
    """Plan B for verl's v1 trainer, whose tensors live in TransferQueue rather than the driver.

    Reads `responses` for the sampled keys, rewrites one entry per uid group, and writes the field
    back for the same keys -- the identical read/modify/`kv_batch_put` pattern the v1 trainer already
    uses for `values` and `rm_scores`. Responses are jagged, so changing a length needs no mask
    surgery: the nested tensor's offsets carry it.

    Anything unexpected (missing field, unknown intent, unparsable rollout) skips that group and is
    counted. It never raises into the training loop, and it never silently does nothing: if
    `rollout_aug/n_augmented` stays 0 the smoke gate in scripts/chain_mind_aru.sh treats plan B as
    broken and refuses to run the arm.
    """
    import torch
    import transfer_queue as tq
    from verl.utils import tensordict_utils as tu

    k_by_intent = k_by_intent or DEFAULT_K
    # `rollout_log_probs` is vLLM's per-token log-prob for the text *it* generated. Rewriting a
    # response leaves it the wrong length, and `_compute_advantage` reads it unconditionally, so it
    # has to be resized here or the step dies in `calculate_log_prob_diff` with a shape mismatch
    # (that is exactly how the first attempt failed: actor 189 tokens vs rollout 168). We cannot
    # know what vLLM would have scored text it never produced, so injected rows get zeros: the
    # shapes stay valid, and `training/rollout_probs_diff*` becomes meaningless for those rows --
    # `rollout_aug/contaminated_probs_diff_frac` below says what fraction that is, so the number is
    # never quietly believed. Nothing in training reads it: bypass mode is off, so `old_log_probs`
    # comes from the actor recomputing on the new text, which is the whole point of plan B.
    def get(fields):
        """One field group. Grouping them was the bug: a single missing name knocked out the whole
        request, and the surviving fallback happened to be the one without `rollout_log_probs`, so
        the hook rewrote responses and silently left the log-probs at the old length."""
        try:
            return tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                                   select_fields=list(fields))
        except Exception:  # noqa: BLE001 - which non-tensor fields reach tq varies by dataset
            return None

    core = get(["uid", "responses", "raw_prompt"])
    if core is None:
        return {"rollout_aug/n_augmented": 0.0, "rollout_aug/abort_no_core_fields": 1.0}

    # Required, not optional: rewriting a response without resizing this leaves
    # `calculate_log_prob_diff` comparing an N-token actor tensor against an M-token rollout one,
    # which is the RuntimeError that killed the first two attempts. If it cannot be read, do nothing.
    rlp_td = get(["rollout_log_probs"])
    if rlp_td is None or "rollout_log_probs" not in rlp_td.keys():
        return {"rollout_aug/n_augmented": 0.0, "rollout_aug/abort_no_rollout_log_probs": 1.0}

    meta: dict[str, Any] = {}
    for name in ("extra_info", "reward_model"):
        td = get([name])
        if td is not None and name in td.keys():
            meta[name] = td[name]

    n = len(batch.keys)
    rows = [{**{k: core[k][i] for k in core.keys()},
             **{k: v[i] for k, v in meta.items()}} for i in range(n)]
    uids = [str(r["uid"]) for r in rows]
    responses = list(core["responses"].unbind())

    # Every field stored per response *token* has to be resized with the response, or something
    # downstream trips on the stale length. Discovering them one crash at a time cost four smoke
    # runs -- `rollout_log_probs` first, then `response_mask` in `no_padding_2_padding`. So detect
    # them instead of listing them: any field whose per-row lengths match `responses` on every row
    # is per-token by construction, and gets the same treatment.
    resp_lens = [len(r) for r in responses]
    aligned: dict[str, list] = {}
    for name in ("rollout_log_probs", "response_mask", "log_probs", "old_log_probs",
                 "entropy", "ref_log_prob", "values", "rm_scores"):
        td = get([name])
        if td is None or name not in td.keys():
            continue
        parts = list(td[name].unbind())
        if len(parts) == n and all(len(parts[i]) == resp_lens[i] for i in range(n)):
            aligned[name] = parts
    if "rollout_log_probs" not in aligned or "response_mask" not in aligned:
        return {"rollout_aug/n_augmented": 0.0, "rollout_aug/abort_missing_aligned_field": 1.0,
                "rollout_aug/n_aligned_fields": float(len(aligned))}

    groups: dict[str, list[int]] = {}
    for i, u in enumerate(uids):
        groups.setdefault(u, []).append(i)

    eos_id = tokenizer.eos_token_id
    n_aug = n_skip_parse = n_skip_kw = n_skip_intent = 0
    added_words = 0
    for idx in groups.values():
        src, dst = idx[source_slot % len(idx)], idx[target_slot % len(idx)]
        intent = _intent_of(rows[dst])
        k = int(k_by_intent.get(intent, 0))
        if not intent:
            n_skip_intent += 1
            continue
        if k <= 0:
            continue
        query = _parse_query(tokenizer.decode(responses[src].tolist(), skip_special_tokens=True))
        if not query:
            n_skip_parse += 1
            continue
        kw = history_keywords(_user_text(rows[dst]["raw_prompt"]), intent, k)
        if not kw:
            n_skip_kw += 1
            continue
        new_ids = tokenizer.encode(_render(query + " " + kw), add_special_tokens=False)
        if eos_id is not None and (not new_ids or new_ids[-1] != eos_id):
            new_ids.append(eos_id)
        responses[dst] = torch.tensor(new_ids, dtype=responses[dst].dtype,
                                      device=responses[dst].device)
        for name, parts in aligned.items():
            old = parts[dst]
            # response_mask is all-ones over real tokens; every other aligned field is a per-token
            # score we cannot know for text the rollout never produced, so it goes to zero.
            fill = 1 if name == "response_mask" else 0
            parts[dst] = torch.full((len(new_ids),), fill, dtype=old.dtype, device=old.device)
        n_aug += 1
        added_words += len(kw.split())

    if n_aug:
        write = {"responses": torch.nested.as_nested_tensor(responses, layout=torch.jagged)}
        for name, parts in aligned.items():
            write[name] = torch.nested.as_nested_tensor(parts, layout=torch.jagged)
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id,
                        fields=tu.get_tensordict(write))

    return {
        "rollout_aug/n_augmented": float(n_aug),
        "rollout_aug/frac_of_groups": float(n_aug) / max(1, len(groups)),
        "rollout_aug/skipped_unparsable": float(n_skip_parse),
        "rollout_aug/skipped_no_keywords": float(n_skip_kw),
        "rollout_aug/skipped_no_intent": float(n_skip_intent),
        "rollout_aug/mean_added_words": float(added_words) / max(1, n_aug),
        # training/rollout_probs_diff* is invalid on exactly this fraction of rows -- see above.
        "rollout_aug/contaminated_probs_diff_frac": float(n_aug) / max(1, n),
        "rollout_aug/n_aligned_fields": float(len(aligned)),
    }


def augment_rollouts(
    batch: Any,
    tokenizer: Any,
    *,
    group_size: int,
    k_by_intent: dict[str, int] | None = None,
    source_slot: int = 0,
    target_slot: int = -1,
) -> dict[str, float]:
    """Overwrite one rollout per group with `query(source_slot) + history keywords`, in place.

    Returns metrics for the training log. Rows whose source rollout does not parse, or whose intent
    has `K = 0`, or whose keyword list is empty, are left exactly as the policy produced them.
    """
    k_by_intent = k_by_intent or DEFAULT_K
    responses = batch.batch["responses"]
    prompts = batch.batch["prompts"]
    attention_mask = batch.batch["attention_mask"]
    input_ids = batch.batch["input_ids"]
    n_rows, max_resp = responses.shape
    prompt_len = prompts.shape[-1]

    if n_rows % group_size != 0:
        raise ValueError(f"batch of {n_rows} rows is not a multiple of group_size {group_size}")
    uids = batch.non_tensor_batch.get("uid")
    if uids is not None:  # groups must still be contiguous; _balance_batch has not run yet
        for g in range(n_rows // group_size):
            span = uids[g * group_size:(g + 1) * group_size]
            if len(set(span)) != 1:
                raise ValueError(
                    f"group {g} spans several uids ({set(span)}); rollouts are no longer contiguous, "
                    "so this hook is being called from the wrong place in the training loop"
                )

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    n_aug = n_skip_parse = n_skip_kw = n_truncated = 0
    added_words = 0
    for g in range(n_rows // group_size):
        src = g * group_size + (source_slot % group_size)
        dst = g * group_size + (target_slot % group_size)

        extra = batch.non_tensor_batch.get("extra_info")
        intent = ""
        if extra is not None and isinstance(extra[dst], dict):
            intent = str(extra[dst].get("intent", ""))
        k = int(k_by_intent.get(intent, 0))
        if k <= 0:
            continue

        src_len = int(attention_mask[src, prompt_len:].sum())
        query = _parse_query(tokenizer.decode(responses[src, :src_len], skip_special_tokens=True))
        if not query:
            n_skip_parse += 1
            continue

        p_len = int(attention_mask[dst, :prompt_len].sum())
        user_text = tokenizer.decode(prompts[dst, prompt_len - p_len:], skip_special_tokens=True)
        kw = history_keywords(user_text, intent, k)
        if not kw:
            n_skip_kw += 1
            continue

        new_ids = tokenizer.encode(_render(query + " " + kw), add_special_tokens=False)
        if eos_id is not None and (not new_ids or new_ids[-1] != eos_id):
            new_ids.append(eos_id)
        if len(new_ids) > max_resp:
            n_truncated += 1
            new_ids = new_ids[:max_resp]
            if eos_id is not None:
                new_ids[-1] = eos_id

        length = len(new_ids)
        row = torch.full((max_resp,), pad_id, dtype=responses.dtype, device=responses.device)
        row[:length] = torch.tensor(new_ids, dtype=responses.dtype, device=responses.device)
        responses[dst] = row
        input_ids[dst, prompt_len:] = row
        attention_mask[dst, prompt_len:] = 0
        attention_mask[dst, prompt_len:prompt_len + length] = 1
        # position_ids need no edit: verl lays the response positions out as
        # `prompt_last + 1 ... + max_resp` regardless of where the padding starts.
        n_aug += 1
        added_words += len(kw.split())

    return {
        "rollout_aug/n_augmented": float(n_aug),
        "rollout_aug/frac_of_groups": float(n_aug) / max(1, n_rows // group_size),
        "rollout_aug/skipped_unparsable": float(n_skip_parse),
        "rollout_aug/skipped_no_keywords": float(n_skip_kw),
        "rollout_aug/truncated": float(n_truncated),
        "rollout_aug/mean_added_words": float(added_words) / max(1, n_aug),
    }
