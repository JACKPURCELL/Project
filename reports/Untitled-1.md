
### 7.1 真实 query 样例（同一 moment，Teacher / SFT / Base 并排）

**moment 131073**，teacher 对准的 next-5 新闻 = *"Baylor's rise to a showdown with Oklahoma"*（大学橄榄球）：

| div | Teacher（看了那条新闻） | SFT（只看 profile） | Base 0-shot |
|---|---|---|---|
| high | college football top 25 rankings and undefeated teams | MLB baseball news and controversy | Wildfires in the western U.S. and their impact |
| low | latest on Baylor Bears football undefeated season 2019 | latest on Hurricane Dorian | Wildfire evacuation updates near Los Angeles … |

→ Teacher 的 query **精准绑定 Baylor 那条**（所以 B 命中、A 脱靶）；SFT 学到了风格但内容从 profile 瞎猜（MLB/飓风），和 teacher 完全不同；Base 也只能从 profile 写（野火）。**三者在当前屏的 personalized 点击上都不一定对得上 → A recall 都不高。**

### 7.2 发现的真问题：意图坍缩（source collapse）

**moment 126991**（政治偏好用户），SFT 在多个意图/档位塌成同一句：

```
PERSONALIZED/low : latest on Trump impeachment inquiry proceedings
TRENDING/low     : latest on Trump impeachment inquiry proceedings
ZEITGEIST/low    : latest on Trump impeachment inquiry proceedings   ← 三意图同一句
```

Exploratory 本该"跳出惯常品类"，却写成 celebrity health（没真跳出）。Base 0-shot 在强主题 profile 上同样坍缩。
→ **意图区分度没保住**，正是设计文档里 `R_cross`（意图间互斥 reward）要在 RL 阶段修的靶子。

---

## 8. Metric 口径修正：multi-query union（代码已改，待重跑）

**发现的 bug**：训练数据是 **multi-query/意图**（target 教师一条点击新闻→一条 query，每个 `(moment,intent,div)` 平均 2.12 条、最多 5 条），
但 §5 的评估**每个 `(intent,div)` 只用了 1 条** query 算 recall（SFT/base greedy 单解码；teacher 取 `tqs[0]`）。
**训练 multi、评估 single，口径不一致**——评估等于把模型学到的多 query 覆盖能力阉割了。

**改法（`eval_sft_model.py`，2026-06-29，已改完 parse 通过、尚未重跑）：**
- **分母不变**：永远是 ground-truth click 数，**不是 query 数**（这点本来就对）。
- **分子改 union**：一个意图的 N 条 query，**任一**把某 click 召回 top-K 即算命中。
- **三方同 N=5**（公平关键）：union recall 随 #query 单调增，所以 teacher/SFT/base 都取 N=5 条
  （SFT/base 改成 `do_sample=True, num_return_sequences=5, temperature=0.8`；teacher 从它的 2~5 条取前 5）。B3 仍单条模板。
- **Metric 1**：该意图 N 条 union ÷ 该意图 click 数。
- **Metric 2 MULTI**：4 意图 × 各 N 条全 union；**SINGLE**：**personalized 一路的 N 条 union**（H1 对照="现有单目标系统就一路 query"，但条数与 MULTI 对齐以控变量）。
- 新缓存名 `*_mq.jsonl`（不覆盖旧单条缓存）；新增 `--n_eval`（默认 5）。

**预期**：union 后三方 recall 都会涨（多撒网），但 **SFT−base 的相对差大概率仍 ≈0**（同一 base，sample 分布相近，一起涨）。
multi-query union 真正放大的是 **Metric 2 的 H1（MULTI vs SINGLE）**，不是 SFT vs base。**重跑命令**：
`python src/eval_sft_model.py --model checkpoints/sft_qwen3_4b_lora/merged_fixed_t3 --regen --n_eval 5`

---

## 9. 下一步

- **结论：别再在 SFT 上打转**。换 teacher / 调数据都改变不了"模仿学不到信息优势"这个本质——SFT 上限就是 base。
- **RL（GRPO）是唯一能突破的杠杆**：用**冻结 retriever recall 当 reward** 直接奖励高召回 query，不经过"模仿看了答案的 teacher"这个失真环节，
  学生能在自己看得到的输入上被直接优化到超过 base。起点用谁都行（base 直上，或这个 ≈base 的 SFT 做 KL 锚点）。
  verl 已带 GRPO + 自定义 reward 接口；原 BGE recall 模块（`eval_sft_model.py` 的 `BGE`/`topk`/pool 构造）
  已开始抽象成 retriever 接口，支持 BGE、BM25 和 hybrid。`R_cross` 同时解决 §7.2 的意图坍缩。
- 模型瘦身回 ~2B（proposal 设定 ≤2B，降 RL rollout 成本）仍在 backlog。

> 遗留（需要时再精确化）：`updates_0623.md` 的旧"不抄 target"表述；B3 的 exploratory novel 类目也碰了一点 target。

---

## 10. 6/30 当前分支更新：MIND direct-RL / no-warmup

> **一句话给汇报用**：我们已经不把 query 当"给用户看的搜索句"，而是当推荐系统内部的
> **multi-intent retrieval query**。policy 一次输出 4 条 source-specific query，冻结 retriever 给 reward；
> SFT≈base，所以当前默认分支直接从 base instruct model 做 GRPO，不走 SFT warmup。

### 10.1 Query 定义的大改

旧理解：query 像用户会输入的短自然语言搜索句，每条只表达一个窄目标。  
新定义：query 是系统内部召回表示，不展示给用户；可以是关键词、实体、类别、别名、事件名和 Boolean-style 组合。

允许的好 query：
```text
("NBA" OR "Lakers" OR "LeBron James" OR "Anthony Davis")
AND ("playoffs" OR "trade rumors" OR "injury update" OR "season preview")
```

不好的 query：
```text
The user is interested in basketball news.
```

文档侧也按这个方向走：news text 不只用 title/abstract，而应包含
`category + subcategory + title + abstract + entities`。因此 BM25 是合理主线，不是退化方案；
BGE/hybrid 继续保留作对照。

### 10.2 当前 policy / prompt / output

Policy 仍是 **multi-intent internal retrieval query generator**，不是 reranker。  
它不看 candidate item ids，也不看 candidate list；candidate pool 只在 frozen retriever/scorer 里用于 reward/eval。

当前 MIND prompt 一次生成 4 个 source：
- `Personalized`：长期稳定兴趣。
- `Exploratory`：跳出 dominant history、但仍可能感兴趣。
- `Trending`：当前热门、用户可能点。
- `Zeitgeist`：当前 burst event/entity、用户可能关心。

输出 contract 是 flat JSON，必须包在 `<answer>...</answer>` 里：
```json
{
  "Personalized": "(\"NBA\" OR \"Lakers\" OR \"LeBron James\") AND (\"playoffs\" OR \"trade rumors\" OR \"injury update\")",
  "Exploratory": "(\"streaming series\" OR \"new movie release\" OR \"celebrity interview\") AND (\"review\" OR \"trailer\" OR \"behind the scenes\")",
  "Trending": "(\"impeachment hearing\" OR \"White House\" OR \"Congress\") AND (\"latest\" OR \"breaking\" OR \"live updates\")",
  "Zeitgeist": "(\"California wildfire\" OR \"power outage\" OR \"evacuation order\") AND (\"damage\" OR \"rescue\" OR \"emergency response\")"
}
```

不要 nested object，不要 `"query"` 字段。四个 value 直接是 query string。

### 10.3 为什么直接 RL，不做 SFT warmup

本期 SFT 的核心结论没有变：**SFT 修好了倒退，但没有超过 base**。原因也明确：
target teacher 看 next-5 答案写 query，学生只看 profile/session/context，模仿不到 teacher 的答案信息优势。

所以当前默认分支改成：
```text
Qwen/Qwen3-4B-Instruct-2507 base instruct
→ GRPO
→ frozen retriever recall reward
```

这和 Rec-R1 的经验一致：不要把训练目标卡在模仿 teacher；直接用检索 metric 对 generator 做闭环优化。

### 10.4 Parser / reward / metric 口径

Parser 已改成 robust `<answer>` JSON parser：
- 先取第一个 `<answer>` 到后续 `</answer>`；缺 closing tag 允许 partial parse。
- JSON 必须正好 4 个 key：`Personalized / Exploratory / Trending / Zeitgeist`。
- 每个 value 必须是 string；空串 invalid。
- 每源 query 80 token hard cap；超长截断做 retrieval，但给 format penalty。
- 任一 source invalid：该 source 的 format/retrieval reward 为 0。

当前 reward（已改为 NDCG 主信号）：
```text
R = retrieval_reward + 0.1 * format_reward + 0.1 * cross_reward
```

其中：
- `retrieval_reward`：BM25/BGE/hybrid 在 candidate pool 内对 source target 的 **NDCG@5**。
  单 target 口径：rank1=1，rank2=1/log2(3)，rank5=1/log2(6)，rank>5=0；多 target/source 取平均。
- `format_reward`：JSON/四 key/string/非空/长度合法。
- `cross_reward`：防止 4 个 source 输出完全相同；先做 exact duplicate penalty。
- 没有该 source target 的 moment 记 N/A，不当 0。

训练/eval 同时看：
```text
per-source NDCG@5 / Recall@5
aggregate union Recall@5
parse_success
invalid_source_rate
duplicate_source_query_rate
avg_query_length
KL / reward mean/std / actor loss
```

### 10.5 当前实验状态

已跑 no-think BM25 direct-GRPO 一版：
- 8 卡，vLLM rollout，tensor parallel size=2。
- 4 个 vLLM replica，每个 replica 用 2 张卡。
- batch=128 user moments/step，rollout.n=4。
- 旧 run 停在 step 404，最近 checkpoint 是 `global_step_400`。

`global_step_400` 结果：格式完全稳定，但 reward/recall 没有明显上升。
```text
val_score      0.6259
val_retrieval  0.4259
union_recall   0.4624
parse_success  1.0
avg_q_len      18.22
```

![No-think BM25 GRPO 400-step reward/loss curves](figures/grpo_no_think_400step_loss_reward.png)

![No-think BM25 GRPO 400-step per-intent Recall@5](figures/grpo_no_think_400step_per_intent_recall.png)

判断：链路跑通，但采样可能偏保守，4 个 rollout 的有效探索不够；query 长度也没有被 prompt 拉长。

当前已切到 sampling B 试验：
```text
temperature = 0.9
top_p       = 0.95
top_k       = 50
rollout.n   = 4
```

目标不是直接追完整结果，而是看更强 exploration 是否提高 within-prompt reward variance、
best-of-n recall 和 query diversity。如果 B 也不动，再考虑 `n=8` 或改 reward/retriever。
