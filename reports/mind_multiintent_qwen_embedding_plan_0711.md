# MIND Multi-Intent + Qwen Embedding Direct-RL 方案

> 目标：保留 MIND multi-intent personalized query generation，放弃 Rec-R1 的 lexical entity/Boolean query，改为适合 dense embedding retrieval 的长自然语言 retrieval description，并使用 impression 内 cosine ranking、NDCG@10 和 semantic similarity reward 训练 Qwen3-4B-Instruct。

## 0. 2026-07-12 执行状态

| 项目 | 状态 / 结果 |
|---|---|
| Policy | `Qwen/Qwen3-4B-Instruct-2507`，no-think，direct GRPO |
| Retriever | `Qwen/Qwen3-Embedding-4B`，65,238 条 news FP16 normalized cache |
| Data | 354,068 train / 20,577 val / 41,011 test 个 `(moment, intent)` 样本 |
| Input | long-term click history + last-3 current session + pre-moment trending/zeitgeist；不再输入由 history 手工聚合的 profile summary |
| Target | current click + next four clicks，严格位置 0–4，然后做 intent tagging |
| Reward | `NDCG@10 + 0.1 * semantic_margin_reward + 0.02 * format_reward` |
| Smoke | parse 100%，reward 非全零，8-GPU policy + TP=8 embedding 同卡共存通过 |
| Formal run | `mind_semantic_qwen3_4b_ndcg10_v3`，应要求在 step 387 停止；最后持久化 checkpoint 为 step 375 |

Deterministic base zero-shot validation（verl 训练时内部抽取的 256 条；不是下文固定集）：

| Intent | NDCG@10 | Recall@5 | Recall@10 | Parse success |
|---|---:|---:|---:|---:|
| Personalized | 0.2897 | 0.3298 | 0.5436 | 1.000 |
| Exploratory | 0.2568 | 0.3066 | 0.4670 | 1.000 |
| Trending | 0.3057 | 0.3625 | 0.5691 | 1.000 |
| Zeitgeist | 0.3187 | 0.5045 | 0.5856 | 1.000 |

### 0.1 GRPO 停止结果与固定 256 条对比

训练在 step 387 正常停止。最后一个可复现、可部署的 checkpoint 是
`global_step_375`；step 387 只完成了训练日志，没有保存模型，因此正式离线比较使用 step 375。
训练 reward 的 20-step mean 从初期约 `0.37` 上升到停止前约 `0.44`。训练曲线：
`reports/figures/mind_semantic_qwen3_4b_v3_reward.png`。

Qwen base、Qwen step 375 与 Claude Sonnet 4.6 使用完全相同的固定 256 条 validation rows（每个 intent 64 条）、
相同 system/user prompt、`temperature=0`、`max_tokens=384`，并由同一个
Qwen3-Embedding-4B impression ranker 和 reward 实现评分。

| Intent | Base NDCG@10 | GRPO NDCG@10 | Sonnet NDCG@10 |
|---|---:|---:|---:|
| Personalized | 0.3752 | **0.4476** | 0.4362 |
| Exploratory | 0.2031 | 0.2896 | **0.3046** |
| Trending | 0.3018 | 0.3736 | **0.3897** |
| Zeitgeist | 0.3434 | **0.4075** | 0.3471 |
| **Macro** | 0.3059 | **0.3796** | 0.3694 |

| Intent | Base Recall@5 | GRPO Recall@5 | Sonnet Recall@5 |
|---|---:|---:|---:|
| Personalized | 0.4188 | **0.5052** | 0.4918 |
| Exploratory | 0.2201 | 0.3542 | **0.3919** |
| Trending | 0.4197 | 0.4345 | **0.4878** |
| Zeitgeist | 0.3724 | **0.5234** | 0.4609 |
| **Macro** | 0.3577 | 0.4543 | **0.4581** |

| Intent | Base Recall@10 | GRPO Recall@10 | Sonnet Recall@10 |
|---|---:|---:|---:|
| Personalized | 0.5881 | 0.6350 | **0.6662** |
| Exploratory | 0.4167 | 0.4974 | **0.6003** |
| Trending | 0.5465 | 0.6360 | **0.6399** |
| Zeitgeist | 0.6328 | **0.6641** | 0.5964 |
| **Macro** | 0.5460 | 0.6081 | **0.6257** |

| Model | Total reward | Semantic reward | Parse success | Avg query tokens |
|---|---:|---:|---:|---:|
| Qwen base | 0.3448 | 0.1929 | 1.000 | 117.0 |
| Qwen step 375 | **0.4268** | **0.2729** | 1.000 | 126.9 |
| Sonnet 4.6 | 0.4143 | 0.2496 | 1.000 | 142.2 |

逐 intent 结论：

| Intent | Step 375 GRPO 结果 |
|---|---|
| Personalized | GRPO 的 NDCG@10（0.4476）和 Recall@5（0.5052）最高；Sonnet 的 Recall@10（0.6662）更高，说明 Sonnet top-10 覆盖更宽。 |
| Exploratory | GRPO 明显高于 base，但仍全面低于 Sonnet；最大差距是 Recall@10：0.4974 vs 0.6003。 |
| Trending | GRPO 明显高于 base；与 Sonnet 的 Recall@10 基本持平（0.6360 vs 0.6399），但 Recall@5 低 0.0533。 |
| Zeitgeist | GRPO 三项指标均最高：NDCG@10 0.4075、Recall@5 0.5234、Recall@10 0.6641。 |

**Takeaway：** GRPO 相对同集 base 将 macro NDCG@10 从 `0.3059` 提升到 `0.3796`
（`+0.0737`），Recall@5 从 `0.3577` 提升到 `0.4543`（`+0.0966`），说明提升不是 validation
抽样差异。step 375 Qwen 在 macro NDCG@10 上略高于 Sonnet（`+0.0102`），但 Recall@5/10 仍略低。
提升集中在 Personalized 和 Zeitgeist；Exploratory 是主要短板，
其 Recall@10 比 Sonnet 低 `0.1029`。因此不能概括为 Qwen 全面超过 Sonnet，更准确的结论是：
GRPO 学到了更强的 top-rank precision，但 intent 间收益不均衡，下一步应优先分析 Exploratory target/query。

固定集结果：

~~~text
Base:   reports/mind_semantic_qwen_base_fixed256/{summary.json,results.csv,generations.jsonl}
Qwen:   reports/mind_semantic_qwen_step375_fixed256/{summary.json,results.csv,generations.jsonl}
Sonnet: reports/mind_semantic_sonnet_256/{summary.json,results.csv,generations.jsonl}
~~~

运行路径：

~~~text
data:       data/processed/mind_semantic_grpo_v3/
embeddings: data/processed/mind_qwen3_embedding_4b/
metrics:    logs/grpo_mind_semantic/file/mind_semantic_qwen3_4b_ndcg10_v3.jsonl
stdout:     logs/grpo_mind_semantic/stdout/mind_semantic_qwen3_4b_ndcg10_v3.out
checkpoint: checkpoints/grpo_mind_semantic_qwen3_4b_ndcg10_v3/
~~~

## 1. 核心定义

Policy 仍然不是 reranker，也不输出 item ID。它根据用户在当前时刻之前可见的 long-term history、current session 和 context，为四个 intent 分别生成 internal query：

- Personalized
- Exploratory
- Trending
- Zeitgeist

这些 query 不展示给用户。它们是给 Qwen3-Embedding-4B 使用的内部 retrieval representation。

训练采用 source-factorized GRPO：一个训练样本只指定一个 intent，只生成该 intent 的一段 query，并只接收该 intent 的 reward。同一个 moment 最多拆成四个共享 policy 的训练样本。

Inference 也使用同一个 policy 并行调用四次，再由程序组合四个结果。Multi-intent 是系统最终产生四种 intent representation，不要求一次 decode 输出四段文本。

完整链路：

~~~text
long-term history / current session / trending / zeitgeist
-> add one explicit [INTENT]
-> Qwen3-4B-Instruct
-> one natural-language retrieval description
-> Qwen3-Embedding-4B
-> cosine ranking inside hidden MIND impression pools
-> source-specific NDCG@10 + semantic similarity reward
-> GRPO
~~~

## 2. Query 应该是什么

### 2.1 不是用户搜索句，也不是兴趣解释

不推荐：

~~~text
The user is interested in basketball and politics.
~~~

这句话只解释用户兴趣，和 news document 中实际出现的内容距离较远，能提供的 retrieval signal 很少。

也不再推荐：

~~~text
("NBA" OR "Lakers" OR "LeBron James") AND ("injury" OR "trade")
~~~

这种 query 更适合 BM25。Dense embedding 不依赖完全词面匹配，Boolean 符号和大量孤立 entity 反而可能破坏自然语义。

### 2.2 Query 是 target-news relevance specification

推荐的 query 应直接描述“应该召回什么样的新闻”，尽量使用目标新闻中可能出现的语义：

- category 和 subcategory
- 具体 topic 和 event type
- people、teams、organizations、locations
- 用户关心的报道角度
- article type，例如 analysis、breaking report、interview、preview、investigation
- 时间属性，例如 ongoing、recent、fast-developing
- 用户兴趣内部的相对权重

推荐表达：

~~~text
Primary relevance, approximately 55%: articles about professional basketball,
especially NBA team performance, playoff positioning, roster changes, player
injuries, trades, coaching decisions, and post-game analysis. Strong relevance
to the Los Angeles Lakers, LeBron James, Anthony Davis, and other major Western
Conference teams when supported by the user's history. Secondary relevance,
approximately 30%: broader US professional sports reporting involving important
games, athlete health, transfers, season previews, and tactical analysis.
Remaining relevance, approximately 15%: major sports-business or league-policy
stories with clear consequences for teams and players. Prefer substantive news,
analysis, and interviews over generic score summaries or unrelated celebrity
coverage.
~~~

这段文字不是在向用户解释推荐理由，而是在描述候选 news 应具有的内容和语义。

### 2.3 长度

每个 intent：

| 设置 | 数值 |
|---|---:|
| 目标长度 | 100–250 tokens |
| Soft preferred range | 140–220 tokens |
| Hard cap | 250 tokens |
| 单次建议 max response length | 320–384 tokens |
| 建议 max model length | 4,096 |

低于 100 tokens 只施加轻微 format/length penalty，不把 retrieval reward 清零，避免模型为了凑长度生成 filler。超过 250 tokens 时截断用于 retrieval，并施加 format penalty。

长 query 必须信息密集、非重复。长度本身不产生 reward。

### 2.4 百分比的作用

允许模型写：

~~~text
Approximately 60% ...
Approximately 25% ...
Remaining 15% ...
~~~

第一版把每个 intent 的完整文本编码成一个 embedding。百分比用于帮助 LLM 表达主次，不作为精确的 vector 权重。

若后续实验表明百分比不能影响 retrieval，可增加 weighted-facet ablation：分别 embed 每个 facet，再按权重求和。但它会把每步 embedding 数量放大 2–4 倍，不作为第一版默认。

### 2.5 不应出现的内容

- candidate ID、candidate list 或 target news ID
- 对模型推理过程的解释
- “I think”“because the user clicked”等 rationale
- 与候选 news 无关的用户画像细节
- 为填满 250 tokens 重复同一兴趣
- 大量 unsupported entities
- 使用 “not sports”“avoid politics” 等否定式描述

Dense retriever 对否定语义不可靠。Exploratory 应正面描述新的潜在方向，而不是写“不要召回用户原来的兴趣”。

## 3. 四个 Intent 的语义职责

### 3.1 Personalized

描述用户稳定、长期、反复出现的兴趣。应覆盖主要 topic、细分方向、常见 entities 和偏好的报道角度。允许多个兴趣簇，并用百分比表达主次。

### 3.2 Exploratory

描述用户历史主兴趣之外、但根据相邻兴趣、session 或内容消费模式仍可能点击的正向新闻方向。不能只写“different topics”，也不要通过否定 Personalized 来定义。

### 3.3 Trending

描述当前热门内容中最可能与该用户产生交集的新闻。应结合当前时刻之前可见的 trending context 和用户兴趣，而不是输出所有全局热门主题。

### 3.4 Zeitgeist

描述当前快速爆发、短时间内被广泛讨论的事件或实体，以及该用户可能关注的报道角度。重点是 burst event、breaking development、public impact 和持续更新。

## 4. Source-Factorized 训练与输出格式

### 4.1 训练样本

一个 moment 按 applicable intent 拆分：

~~~text
(moment, Personalized) -> query_P -> reward_P
(moment, Exploratory)  -> query_E -> reward_E
(moment, Trending)     -> query_T -> reward_T
(moment, Zeitgeist)    -> query_Z -> reward_Z
~~~

Prompt 显式加入：

~~~text
[INTENT]
Personalized

Generate one 100–250 token internal retrieval description for this intent.
~~~

某 intent 在点击 0–4 中没有 target，则该 intent 为 N/A，不创建训练样本。

每个 (moment, intent) 独立采样 rollout n=4。GRPO advantage 只在同一 moment、同一 intent 的四个 rollout 之间归一化，因此 Personalized 的命中不会错误强化其他 intent 的 token。

### 4.2 单次输出

每次 policy call 只输出一个自然语言 query：

~~~json
<answer>
{
  "query": "...100-250 token retrieval description..."
}
</answer>
~~~

Parser 要求：

1. 提取第一个 answer block。
2. 缺少 closing tag 时允许 partial parse。
3. JSON 必须恰好包含一个 query key。
4. query 必须是非空 string。
5. 低于 100 tokens 施加轻微 length penalty。
6. 超过 250 tokens 时截断用于 retrieval，并施加 format penalty。

### 4.3 Inference

Inference 对同一份 context 构造四个 prompt，通过 vLLM batch 并行生成：

~~~text
same context + Personalized -> query_P
same context + Exploratory  -> query_E
same context + Trending     -> query_T
same context + Zeitgeist    -> query_Z
~~~

程序最终组合成：

~~~json
{
  "Personalized": "query_P",
  "Exploratory": "query_E",
  "Trending": "query_T",
  "Zeitgeist": "query_Z"
}
~~~

四个请求应启用 prefix caching，并在一个 batch 中提交，减少重复 context prefill。某个 intent 失败时只重试该 intent。

## 5. MIND News Document Embedding

MIND 当前 news metadata：

| 字段 | 用途 |
|---|---|
| category | 进入 document text |
| subcategory | 进入 document text |
| title | 进入 document text |
| abstract | 进入 document text |
| entity_ids 对应 label | 进入 document text |
| news_id | 只作内部索引，不进入 embedding |
| URL | 不进入 embedding |

Document text：

~~~text
Category: sports.
Subcategory: basketball_nba.
Title: ...
Abstract: ...
Entities: ...
~~~

Dense embedding 不使用 BM25 版本的字段重复加权。所有 document embedding 使用 Qwen3-Embedding-4B 离线预计算、L2 normalize，并缓存为 FP16。为保证 pooling input 不超过 512 tokens，category、subcategory、title 和 entities 完整保留，仅将极少数过长 abstract 截断到 1,200 字符。

Qwen 官方建议 query 侧使用 task instruction，document 侧不加 instruction：

~~~text
Instruct: Given a natural-language description of a user's intent-specific
news preference, retrieve the news articles they are most likely to click.
Query: {intent_description}
~~~

参考：[Qwen3-Embedding-4B model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B)

## 6. Target：严格使用点击 0–4

对 anchor impression t：

1. 从当前 impression 开始，按用户时间顺序构造所有 positive click stream。
2. 当前 impression 的点击排在最前面。
3. 截取前五个 click，即位置 0、1、2、3、4。
4. 必须先截取五个 click，再做 intent tagging。
5. 位置 0 必须是 current click；不能再使用严格 future-only 的 1–5。
6. 若用户剩余点击不足五个，则保留实际可用的 1–4 个并记录 horizon length。

每个 target 保存：

~~~text
news_id
origin_impression_id
source tags
origin candidate pool
position in horizon: 0..4
~~~

一个 target 可以属于多个 intent。没有任何 intent tag 的 click 仍然占用 0–4 horizon 的位置，但不参与 source reward，避免过滤后错误地取到更远点击。

## 7. Impression 内 Cosine Ranking

对于每个 intent 和每个 target 所属的 origin impression：

~~~text
score(news) = cosine(intent_embedding, news_embedding)
~~~

只在该 origin impression 的真实 candidate pool 内排序。Policy 永远看不到 pool。

同一 origin impression 中若有多个同 intent positive clicks，只运行一次 ranking，并计算标准 multi-positive NDCG。

某 intent 在 0–4 中没有 target：

~~~text
N/A，不记为 0
~~~

## 8. Reward

### 8.1 Ranking reward

训练主 reward：

~~~text
R_rank = NDCG@10
~~~

训练和评估同时记录：

- Recall@5
- NDCG@10
- Recall@10
- first relevant rank

### 8.2 Semantic similarity reward

只使用 positive cosine：

~~~text
cos(intent_query, target_news)
~~~

虽然是连续信号，但可能鼓励四个 intent 都输出宽泛的“热门新闻兴趣”。因此默认使用 impression 内 hard-negative margin：

~~~text
sim_pos = mean cosine(query, target news)
sim_neg = mean cosine(query, top hard-negative news in the same impression)

R_sem = sigmoid((sim_pos - sim_neg) / temperature)
~~~

它仍然直接衡量 query 与 target news 的 semantic similarity，但同时要求 query 比负样本更接近 target。

Semantic similarity reward 提供连续反馈，可用于缓解 binary/sparse reward，但需要防止 generic representation shortcut。参考：[Semantic Similarity-Based Rewards](https://www.emergentmind.com/topics/semantic-similarity-based-reward-functions)

### 8.3 Source collapse

Source-factorized GRPO 第一版不把 cross-intent reward 加入单个 source 的训练分数，避免重新引入 credit assignment 混淆。

在 zero-shot、validation 和 inference 阶段，把同一 moment 的四个 query 组合后，用 embedding cosine 检测 source collapse：

~~~text
collapse_rate = rate of pairs where cosine(q_i, q_j) is above threshold
~~~

该指标先作为 diagnostic。若 intent label 和 source-specific reward 仍无法区分四个输出，再单独设计跨 source 训练，不在第一版直接加入 scalar penalty。

### 8.4 总 Reward

~~~text
R_source = R_ndcg@10
         + lambda_sem * R_sem
         + lambda_format * R_format
~~~

每个训练 trajectory 只使用自己的 R_source，不再把四个 intent 压成一个 R_total。Aggregate macro/micro reward 只用于 evaluation 和日志。

初始 ablation：

| 版本 | lambda_sem | lambda_format |
|---|---:|---:|
| Rank only | 0.0 | 0.02 |
| Weak semantic | 0.1 | 0.02 |
| Medium semantic | 0.2 | 0.02 |

Retrieval NDCG 始终是主 reward。Semantic reward 只用于提供更密的排序方向。

## 9. 运行架构

使用 verl_old：

| 组件 | 版本 |
|---|---:|
| Python | 3.12 |
| Torch | 2.8.0+cu128 |
| Transformers | 4.56.1 |
| vLLM | 0.11.0 |
| verl | 0.9.0.dev |

该环境满足 Qwen3-Embedding-4B 的 Transformers ≥4.51 和 vLLM ≥0.8.5 要求。

建议 GPU 分配：

| GPU | 用途 |
|---|---|
| 0–7 | Qwen3-4B-Instruct actor/ref/FSDP + rollout |
| 0–7 | 同一个 Qwen3-Embedding-4B pooling service，TP=8 |

Policy 和 embedding 共享全部 8 张 A100，但不是同时执行主要计算：

~~~text
1. Policy rollout phase: policy vLLM uses the GPUs
2. Reward phase: policy waits; TP=8 embedding service embeds query batches
3. Actor update phase: embedding service is idle
~~~

Policy 侧使用 FSDP world size 8；rollout tensor parallel size 为 2，形成 4 个 TP=2 rollout replicas。Embedding 侧只启动一个 pooling service，并把一个 Qwen3-Embedding-4B tensor-parallel shard 分到 8 张卡。不要启动 8 份 embedding model。

4B BF16 embedding 权重总量约 8GB；TP=8 后每卡主要权重约 1GB，另加 pooling activation、CUDA context 和通信 buffer。相比每卡部署一份 4B embedding，显存压力显著降低。代价是每个 embedding batch 都需要跨 8 卡通信；因此必须批量提交 query，不能逐条同步调用。

Embedding service 在 Ray/verl 之外提前启动，但与训练进程使用相同 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7。两套进程会共享 GPU 和建立各自的 NCCL group，因此显存预算必须显式限制：

| 参数 | 初始值 |
|---|---:|
| Policy rollout tensor parallel size | 2 |
| Policy rollout replicas | 4 |
| Policy rollout gpu memory utilization | 0.40–0.45 |
| Embedding tensor parallel size | 8 |
| Embedding runner | pooling |
| Embedding max model length | 512 |
| Embedding gpu memory utilization | 0.08–0.12 |

News embeddings 仍然离线缓存。训练期间每个 trajectory 只动态 embed 一个 source query；reward client 把同一步产生的 query 合并成批请求，由 TP=8 service 一次处理。

联合启动顺序：

1. 先启动 TP=8 embedding pooling service，并完成 health check。
2. 再启动 Ray/verl 8-GPU policy。
3. 验证两套 NCCL group 可以共存。
4. 跑 1-step，记录 rollout、reward、actor update 三个阶段的逐卡 peak memory。
5. Peak memory 和吞吐通过后再跑 10-step。

若同卡双 vLLM/NCCL group 在 verl_old 下冲突，fallback 才改为 6 GPU policy + 2 GPU embedding。7+1 不使用，因为 policy rollout TP=2 无法整除 7。

## 10. 实施顺序

1. 新建独立 branch/config，不覆盖 BM25、Amazon 或旧 MIND pipeline。
2. 为 0–4 target construction 写单测，验证 current click 被包含。
3. 构建 metadata-enriched news text 和 Qwen document embedding cache。
4. 验证 vLLM embedding 与官方 Transformers 实现的 cosine 排序一致。
5. 实现 source-specific long natural-language prompt、单 query parser 和 (moment, intent) 数据展开。
6. 实现 impression cosine ranker、NDCG@10、Recall@5。
7. 实现 positive similarity 和 hard-negative semantic margin。
8. 在 500–1,000 个 moment 上并行生成四个 intent，跑 reward-distribution 和 source-collapse smoke。
9. 对比 rank-only、positive cosine、semantic margin 三个 reward。
10. 使用 verl_old、Qwen3-4B-Instruct，对每个 (moment, intent) 使用 rollout n=4 跑 10-step smoke。
11. 通过后跑 50-step pilot。
12. 无 collapse 且 validation 提升后再启动正式训练。

## 11. 正式训练前的验收条件

- 点击 horizon 严格为 0–4，current click inclusion rate 为 100%。
- Input 不含 current/future target、candidate ID 或 candidate list。
- Base parse success ≥95%。
- 各 intent 的平均长度都处于 100–250 tokens。
- 每个训练 row 只包含一个 intent，且 reward target 只来自该 intent。
- 同一 (moment, intent) 的 rollout group size 为 4，不跨 intent 归一化 advantage。
- News embedding cache 与在线 query embedding 使用同一模型和 normalization。
- Semantic reward 基本连续，GRPO group all-equal rate 显著低于 rank-only。
- Semantic margin 与 NDCG/Recall 正相关，但不完全等价。
- 四次并行 inference 能稳定组合成完整 multi-intent JSON。
- Source-collapse rate 作为独立 evaluation diagnostic 可控。
- 50-step pilot 的 best validation NDCG@10 或 Recall@5 高于 step 0。
- 正式结果始终使用 best validation checkpoint，不默认使用 final checkpoint。
