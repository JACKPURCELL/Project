# MIND Candidate-Aware Multi-Intent GRPO

> **Superseded on 2026-07-17.** This document records the first joint-output attempt. It is not the current
> training protocol: combining four intent queries into one response assigned one aggregate sequence advantage
> to all four intents. The run was stopped and is retained only as an invalid credit-assignment comparison.
> The corrected source-factorized next-1 protocol is documented in
> `reports/mind_candidate_aware_intent_next1_0717.md`.

## Decision

只保留 Candidate-aware query 作为当前主方法。Candidate-blind query 和 LLM direct reranker 不再继续训练；旧实验的代码、日志和 best/last checkpoint 保留用于恢复与对比。

## Pipeline

```text
long-term click history + current session
+ causal Trending/Zeitgeist context
+ all news in the current MIND impression (no click labels, no real news IDs)
-> Qwen3-4B generates four natural-language retrieval descriptions jointly
-> frozen Qwen3-Embedding-4B embeds four queries
-> cosine scores rank only the current impression candidates
-> source-specific clicked targets provide GRPO reward
```

输出是 flat JSON：

```json
{
  "Personalized": "...",
  "Exploratory": "...",
  "Trending": "...",
  "Zeitgeist": "..."
}
```

候选新闻显示 category/subcategory/title，并在候选池较小时补充短 abstract/entities。候选池超过 120 条时使用 category + title，以保留全部候选且控制 prompt 长度。候选顺序按 impression 确定性打乱；模型看不到 click label 和真实 news ID。

## Prompt Design

四个 query 在一次 response 中生成，但 objective 明确分开：

| Intent | Objective |
|---|---|
| Personalized | 当前候选中与稳定、反复出现的历史兴趣匹配的内容 |
| Exploratory | 当前候选支持、与主兴趣不同但有弱历史/session/语义桥接的新方向 |
| Trending | 当前候选中同时匹配 causal trending context 和用户兴趣的具体故事 |
| Zeitgeist | 当前候选中与 causal burst events/entities 相关、用户可能关注的进展 |

每条 query 是自然语言 retrieval description，通常 100-200 tokens，hard cap 220。它描述希望检索的新闻内容，不输出候选编号、排名、分数、百分比或解释。

## Reward

对有对应 clicked target 的 source 计分；没有 target 的 source 是 N/A，不作为 0 加入 source 平均。

```text
R_source = 0.7 * NDCG@10
         + 0.3 * cosine_pairwise_reward

cosine_pairwise_reward
  = mean sigmoid((cos(query, positive) - cos(query, top hard negative)) / 0.05)

R_total = 0.9 * mean(R_source over applicable sources)
        + 0.1 * union_NDCG@10
        + 0.01 * format_reward
        - 0.02 * source_collapse_penalty
```

NDCG 保持最终排序目标；pairwise cosine margin 在 positive 尚未进入 top 10 时提供连续、且与超过 hard negatives 对齐的信号。没有直接使用 raw positive cosine，因为它容易奖励泛化描述或候选集中心语义。Union ranking 使用四条 query 对每个 candidate 的最大 cosine 分数。

## Data

| Split | Joint impression rows |
|---|---:|
| Train | 128,829 |
| Validation | 7,461 |
| Test | 14,968 |

Train source applicability：Personalized 82,660；Exploratory 52,971；Trending 84,500；Zeitgeist 21,934。每行 active source 数量分布：1 source 50,541；2 sources 72,286；3 sources 24,411；4 sources 4,020。

Candidate pool mean 36.8，P50 24，P90 91，P99 165，max 299。全量 train 中字符最长的 300 条检查后，最大 prompt 为 8,711 tokens；运行窗口为 9,216 prompt + 1,024 response。

## Training Configuration

| Item | Value |
|---|---|
| Policy | `Qwen/Qwen3-4B-Instruct-2507`, no-think |
| Warmup | none; direct GRPO |
| Rollouts | 4 per prompt |
| Train batch | 32 prompts |
| Sampling | temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.05 |
| Validation | greedy, one generation per row, 128 rows |
| KL coefficient | 0.01 |
| Learning rate | 5e-7 |
| Planned steps | 400 |
| Save/eval frequency | 25 / 10 steps |

## Files and Recovery

- Prompt: `src/mind_candidate_aware_prompt.py`
- Data builder: `src/prepare_mind_candidate_aware_grpo_data.py`
- Reward: `src/compute_mind_candidate_aware_reward.py`
- Launcher: `scripts/run_mind_candidate_aware_grpo.sh`
- Data: `data/processed/mind_candidate_aware_multiintent`
- Experiment: `mind_candidate_aware_qwen3_4b_mix_v1_400step`

The launcher uses verl `resume_mode=auto` through the existing trainer default. Relaunching with the same experiment name resumes from the latest saved checkpoint.

## Run Status

Started on 2026-07-16 in tmux session `mind_candidate_aware_0716`.

- Stdout: `logs/grpo_mind_candidate_aware/stdout/mind_candidate_aware_qwen3_4b_mix_v1_400step.log`
- Structured metrics: `logs/grpo_mind_candidate_aware/file/mind_candidate_aware_qwen3_4b_mix_v1_400step.jsonl`
- TensorBoard: `logs/grpo_mind_candidate_aware/tensorboard/mind_candidate_aware_qwen3_4b_mix_v1_400step`
- Rollouts: `logs/grpo_mind_candidate_aware/rollouts/mind_candidate_aware_qwen3_4b_mix_v1_400step`
- Checkpoints: `checkpoints/mind_candidate_aware_qwen3_4b_mix_v1_400step`

### Base Validation, 128 Greedy Rows

| Metric | Value |
|---|---:|
| Total reward | 0.3652 |
| Source NDCG@10 | 0.3745 |
| Cosine pairwise reward | 0.3138 |
| Union NDCG@10 | 0.3453 |
| Union Recall@5 | 0.4032 |
| Union Recall@10 | 0.5234 |
| Parse success | 1.0000 |
| Exact / near duplicate rate | 0.0000 / 0.0000 |
| Average query length | 48.38 tokens |

Conditional source NDCG@10, calculated as logged source-NDCG sum divided by applicability: Personalized 0.365; Exploratory 0.253; Trending 0.478; Zeitgeist 0.471.

### Step 1 Smoke

Step 1 completed without OOM or aborted responses. Mean rollout reward was 0.4208. Across 32 prompt groups with four rollouts each, mean within-group reward standard deviation was 0.0688, mean reward range was 0.1475, and zero-variance group rate was 0. This confirms that the mixed reward provides usable GRPO ordering at startup.
