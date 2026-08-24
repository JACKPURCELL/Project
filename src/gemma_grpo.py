"""GRPO for Gemma 4, written directly against transformers.

Why this exists rather than a verl launcher. verl's rollout engines take the actor's weights over an
in-memory sync rather than reloading the checkpoint, and for Gemma 4 that sync produces a policy that
emits random tokens: the same checkpoint served by a standalone vLLM parses 8/8 on real training
prompts, while inside verl parse_success sits at 0.000. It was reproduced under flash attention and
under sdpa, with the multimodal wrapper and with the text tower extracted out of it, so it is the sync
and not the model. The failure is silent - rewards are all zero, loss curves look plausible, and a run
will happily spend 400 steps learning nothing - which is why generation here goes through the same
`model.generate` that produced the working samples.

The algorithm is GRPO as the published runs use it: for each prompt draw `--group` completions, score
each with the project's own reward, normalise the advantage within the group, and take one policy
gradient step per batch. With a single inner epoch the importance ratio is identically one, so the
clipped surrogate reduces to the plain policy gradient and is written that way; the KL term to the
reference policy is kept because the published reward relies on it to hold the policy near the base
model. Under LoRA the reference is the base model with the adapters disabled, so it costs no extra
memory and no second copy of the weights.

LoRA rather than a full fine-tune is a memory decision, not a modelling one: 7.5B parameters in bf16
with AdamW states needs ~90GB before activations. It is recorded in the run's config dump so the
comparison against the full fine-tuned Qwen runs is not read as like-for-like by accident.

Data parallelism is one process per GPU with the gradients averaged by hand rather than through DDP.
Each rank walks a disjoint slice of the shuffled data, so a step covers `world_size * batch_prompts`
prompts - eight ranks at four prompts each reproduces the published runs' batch of 32. DDP is avoided
because it wraps the forward pass, and this loop calls `generate` on the same module it backpropagates
through; averaging the LoRA gradients directly is a few lines and has no such interaction.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = "/home/ubuntu/Project"
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/scripts/rebuttal")


def load_split(data_dir: str, split: str) -> pd.DataFrame:
    fs = sorted(glob.glob(f"{data_dir}/{split}-*.parquet"))
    if not fs:
        raise SystemExit(f"no {split} parquet under {data_dir}")
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def build_reward(task: str):
    """The project's own reward, unchanged, reached over the embedding server like every other run.

    The MIND module is named exactly as the published v7 launcher names it. There is a second file,
    `compute_mind_candidate_aware_reward.py` without the `intent`, that imports perfectly well and
    scores something else - picking it by mistake costs a whole run and says nothing on the way.

    Both are normalised to `f(solution_str, ground_truth) -> dict` so the training loop does not care
    which task it is scoring.
    """
    if task == "amazon":
        from compute_amazon_multi_intent_reward import score_one
        return lambda sol, gt: score_one(sol, gt)
    if task == "mind":
        from compute_mind_candidate_aware_intent_reward import compute_score_single
        return lambda sol, gt: compute_score_single("mind", sol, gt, None)
    raise SystemExit(f"unknown task {task}")


def group_advantages(rewards: np.ndarray, group: int) -> np.ndarray:
    """Standardise inside each prompt's group; a group whose completions all scored the same is flat
    and contributes no gradient, which is the intended GRPO behaviour rather than a divide-by-zero."""
    r = rewards.reshape(-1, group)
    mu = r.mean(axis=1, keepdims=True)
    sd = r.std(axis=1, keepdims=True)
    adv = (r - mu) / (sd + 1e-6)
    adv[np.broadcast_to(sd, r.shape) < 1e-6] = 0.0
    return adv.reshape(-1)


def token_logprobs(model, ids: torch.Tensor, mask: torch.Tensor, prompt_len: int):
    """Log-probabilities of the generated tokens only, aligned with `ids[:, prompt_len:]`."""
    out = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    tgt = ids[:, 1:]
    lp = torch.log_softmax(out.float(), dim=-1)
    lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return lp[:, prompt_len - 1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="amazon", choices=["amazon", "mind"])
    ap.add_argument("--model", default=f"{ROOT}/checkpoints/gemma4_e4b_text")
    ap.add_argument("--data-dir", default=f"{ROOT}/data/processed/amazon_multi_intent_balanced_400")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-prompts", type=int, default=8, help="prompts per step")
    ap.add_argument("--group", type=int, default=4, help="completions per prompt")
    ap.add_argument("--micro", type=int, default=4, help="sequences per forward/backward")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--gen-chunk", type=int, default=0,
                    help="how many of the group's samples to generate at once; 0 means all of them. "
                         "Lower it when a long prompt runs the KV cache out of memory.")
    ap.add_argument("--skip-oom", action="store_true",
                    help="drop a batch that runs out of memory and carry on, instead of dying. A "
                         "deterministic data cursor means a crash-restart replays the same offending "
                         "prompt forever, so dying on one row costs the entire run.")
    ap.add_argument("--max-prompt-len", type=int, default=4096,
                    help="must match the launcher the published run used: 4096 for Amazon, 14336 for "
                         "MIND. MIND's prompt carries the impression's candidate pool and 70 percent "
                         "of its rows run past 3072 tokens, so truncating there removes the candidates "
                         "the model is asked to rank; it showed up as a parse rate of 0.30 that drifted "
                         "down instead of up. Amazon's longest prompt is 1548 tokens and is unaffected.")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-coef", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume-from", default="",
                    help="a step_N directory written by an earlier run of this script. The adapter is "
                         "loaded and the step counter and data cursor pick up where it left off, so a "
                         "crash costs at most --save-every steps instead of the whole run. The "
                         "optimizer state is not saved, so AdamW restarts cold; at this learning rate "
                         "that is a smaller price than replaying hours of rollouts.")
    ap.add_argument("--ddp", action="store_true",
                    help="one process per GPU, launched with torchrun; gradients averaged across ranks")
    ap.add_argument("--smoke", type=int, default=0,
                    help="run this many steps, print samples, and stop. A smoke that parses 0 of its "
                         "generations means the policy has no reward signal, which is the failure "
                         "this whole script exists to avoid running for hours.")
    a = ap.parse_args()
    if not a.gen_chunk:
        a.gen_chunk = a.group

    rank, world = 0, 1
    dev = "cuda:0"
    if a.ddp:
        import torch.distributed as dist
        rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        dev = f"cuda:{local}"
    is_main = rank == 0

    torch.manual_seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    if is_main:
        os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    # peft probes for torchao while building each LoRA layer, and this environment's torchao (0.9.0) is
    # older than peft wants, so the probe raises instead of returning False and no adapter can be
    # created. Nothing here uses torchao quantisation; the probe is answered directly.
    import peft.import_utils
    import peft.tuners.lora.torchao as _lora_torchao
    peft.import_utils.is_torchao_available = lambda: False
    _lora_torchao.is_torchao_available = lambda: False
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print("loading policy...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=dev)
    model.config.use_cache = True
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    start_step = 0
    if a.resume_from:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.resume_from, is_trainable=True)
        start_step = int(str(a.resume_from).rstrip("/").rsplit("_", 1)[-1])
        if is_main:
            print(f"resumed adapter from {a.resume_from} at step {start_step}", flush=True)
    else:
        model = get_peft_model(model, lcfg)
    if is_main:
        model.print_trainable_parameters()
    model.gradient_checkpointing_enable()

    score_one = build_reward(a.task)
    df = load_split(a.data_dir, "train")
    if is_main:
        print(f"{len(df):,} training rows over {world} rank(s)", flush=True)
    # every rank shuffles identically and then takes a disjoint stride, so no prompt is seen twice in
    # a step and the step's batch is world * batch_prompts
    order = np.random.RandomState(a.seed).permutation(len(df))[rank::world]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    pool = ThreadPoolExecutor(max_workers=8)
    hist = []
    total = a.smoke or a.steps
    cursor = start_step * a.batch_prompts

    skipped = 0
    skipped = 0
    for step in range(start_step + 1, total + 1):
        t0 = time.time()
        idx = [order[(cursor + i) % len(order)] for i in range(a.batch_prompts)]
        cursor += a.batch_prompts
        msgs = [list(df["prompt"].iloc[i]) for i in idx]
        gts = [df["reward_model"].iloc[i]["ground_truth"] for i in idx]

        # Every rank must agree on whether this step happened. A rank that quietly skipped an
        # out-of-memory batch while the others ran would leave the collectives mismatched - the others
        # block in all_reduce forever. So the failure is a flag, reduced with MIN, and all ranks either
        # step together or drop the batch together.
        ok = 1
        rewards = np.zeros(1, dtype=np.float32)
        parse = 0.0
        comp: list[str] = []
        loss_sum = kl_sum = 0.0
        gn = 0.0
        try:
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                     for m in msgs]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                      max_length=a.max_prompt_len).to(dev)
            plen = enc["input_ids"].shape[1]

            model.eval()
            # Draw the group in chunks rather than as one num_return_sequences call. On MIND a single
            # 12k-token prompt with all four samples in flight needs a KV cache that does not fit, and
            # because the data cursor is a pure function of the step, a resume lands on exactly the
            # same prompt and dies at the same step - one restart loop burned twelve hours re-dying at
            # step 108. Chunking caps the peak at `gen_chunk` sequences.
            with torch.no_grad():
                parts = []
                for g0 in range(0, a.group, a.gen_chunk):
                    n = min(a.gen_chunk, a.group - g0)
                    parts.append(model.generate(**enc, do_sample=True, temperature=a.temperature,
                                                top_p=a.top_p, max_new_tokens=a.max_new,
                                                num_return_sequences=n,
                                                pad_token_id=tok.pad_token_id))
                width = max(x.shape[1] for x in parts)
                parts = [F.pad(x, (0, width - x.shape[1]), value=tok.pad_token_id) for x in parts]
                # generate() lays a prompt's samples out consecutively; interleaving the chunks back
                # keeps each prompt's group contiguous, which is what the advantage reshape assumes
                if len(parts) > 1:
                    st = torch.stack([x.view(a.batch_prompts, -1, width) for x in parts], dim=1)
                    gen = st.reshape(-1, width)
                else:
                    gen = parts[0]
            comp = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)

            gts_x = [g for g in gts for _ in range(a.group)]
            scored = list(pool.map(lambda q: score_one(q[0], q[1]), zip(comp, gts_x)))
            rewards = np.array([float(s.get("score", 0.0)) for s in scored], dtype=np.float32)
            parse = float(np.mean([float(s.get("parse_success", 0.0)) for s in scored]))
            adv = torch.tensor(group_advantages(rewards, a.group), dtype=torch.float32, device=dev)

            if a.smoke and step == start_step + 1 and is_main:
                print("\n--- smoke samples ---")
                for j in range(min(3, len(comp))):
                    print(f"[{j}] parse={scored[j].get('parse_success')} score={rewards[j]:.4f}")
                    print("   ", repr(comp[j][:240]))
                print(f"--- parse rate {parse:.3f} ---\n", flush=True)

            gmask = (gen[:, plen:] != tok.pad_token_id).float()
            attn = torch.cat([enc["attention_mask"].repeat_interleave(a.group, 0), gmask.long()],
                             dim=1)

            model.train()
            model.config.use_cache = False
            opt.zero_grad(set_to_none=True)
            n_seq = gen.shape[0]
            for s0 in range(0, n_seq, a.micro):
                sl = slice(s0, min(s0 + a.micro, n_seq))
                ids, am = gen[sl], attn[sl]
                lp = token_logprobs(model, ids, am, plen)
                with torch.no_grad(), model.disable_adapter():     # reference = the base model
                    lp_ref = token_logprobs(model, ids, am, plen)
                m = gmask[sl]
                # one inner epoch, so the importance ratio is one and the clipped surrogate is the
                # plain policy gradient
                pg = -(lp * adv[sl].unsqueeze(1) * m).sum() / m.sum().clamp(min=1)
                kl = (((lp_ref - lp).exp() - (lp_ref - lp) - 1.0) * m).sum() / m.sum().clamp(min=1)
                ((pg + a.kl_coef * kl) * (ids.shape[0] / n_seq)).backward()
                loss_sum += float(pg.detach()) * ids.shape[0] / n_seq
                kl_sum += float(kl.detach()) * ids.shape[0] / n_seq
        except torch.OutOfMemoryError:
            ok = 0

        trainable = [p for p in model.parameters() if p.requires_grad]
        if a.ddp:
            import torch.distributed as dist
            flag = torch.tensor([ok], dtype=torch.int32, device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            ok = int(flag.item())

        if not ok:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            model.config.use_cache = True
            torch.cuda.empty_cache()
            if is_main:
                print(json.dumps({"step": step, "skipped_oom": skipped}), flush=True)
            continue

        if a.ddp:
            import torch.distributed as dist
            for prm in trainable:
                if prm.grad is None:
                    prm.grad = torch.zeros_like(prm)
                dist.all_reduce(prm.grad, op=dist.ReduceOp.SUM)
                prm.grad /= world
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        model.config.use_cache = True

        stat = torch.tensor([rewards.mean(), parse], dtype=torch.float32, device=dev)
        if a.ddp:
            import torch.distributed as dist
            dist.all_reduce(stat, op=dist.ReduceOp.SUM)
            stat /= world
        rec = {"step": step, "reward": float(stat[0]), "parse": float(stat[1]),
               "pg_loss": loss_sum, "kl": kl_sum, "grad_norm": float(gn),
               "resp_words": float(np.mean([len(c.split()) for c in comp])) if comp else 0.0,
               "skipped_oom": skipped, "secs": round(time.time() - t0, 1)}
        if is_main:
            print(json.dumps(rec), flush=True)
            with open(f"{a.out}/history.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")

        if a.smoke and step == total:
            if is_main:
                print("SMOKE OK" if float(stat[1]) > 0 else "SMOKE BAD: no parse, no reward signal")
            return
        if (step % a.save_every == 0 or step == total) and is_main:
            d = f"{a.out}/step_{step}"
            model.save_pretrained(d)
            tok.save_pretrained(d)
            print(f"saved {d}", flush=True)



if __name__ == "__main__":
    main()

