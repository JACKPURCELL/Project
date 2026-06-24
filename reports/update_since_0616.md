# 进展汇报 — 6/16 → 6/23（多意图 query 生成）

> **一句话**：跑通了**完整闭环**——5000 画像 → LLM 教师 query → 训 Qwen3-4B → held-out 评估，
> 且建立了完备的 baseline/metric 体系。**核心假设 H1（多意图 union 覆盖 ~1.5× 单目标）经真实数据验证、稳健成立。**
> 一个**关键负结果**：当前 teacher（Sonnet-4.6）弱于 base，"模仿式 SFT"对强 base 无正收益——
> 这把方案逻辑清晰地推向 **RL：用冻结 BGE recall 当 reward，直接优化、绕开弱 teacher**。
>
> *（注：此前"SFT 超教师"的乐观结论源于一个 LoRA-merge bug，已修复并用 base zero-shot 对照重评，见 §5。）*

---

## Pipeline 全景（profile → query → 训练 → 评估）

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ① 用户画像生成                                build_profiles.py  (Bedrock)      │
│    MIND 用户历史点击  ──Sonnet-4.6 总结──►  PROFILE  (~80词自然语言段落)        │
│                                              5,000 用户  ·  0 失败              │
└──────────────────────────────────────────────────────────────────────────────┘
            │  profile_nl
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ② 组装 user-moment 输入                       build_sft_inputs / conflict.py    │
│    每个 moment 拼出:  [PROFILE] [SESSION 最近≤3点击] [CONTEXT 热门+时事]         │
│    目标(label侧): next-5 真实点击, 按 4 意图打标  →  125,681 moment             │
└──────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ③ LLM 教师生成 query (伪标签)                 gen_llm_queries.py  (Bedrock)     │
│    一次 call/moment  →  4 意图 × 3 div(0.8/0.5/0.2)                             │
│    反 reward-hack: 实体只来自 PROFILE/CONTEXT, 不抄 target/SESSION              │
│                                              2,363 moment  ·  0 失败            │
└──────────────────────────────────────────────────────────────────────────────┘
            │  teacher queries
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ④ 拼成 verl SFT 训练集                        assemble_sft_verl.py              │
│    每行 = (moment × intent × div) 的 chat: [system][user]→[assistant=query]     │
│    loss 只算 assistant 段  ·  按用户隔离切分                                    │
│    train 24,012  /  val 1,488  /  test 2,856 (159 用户全程 held-out)            │
└──────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ⑤ SFT 训练                                    run_sft_verl.sh  (verl, 8×A100)   │
│    Qwen3-4B-Instruct-2507 + LoRA(r16) + FSDP  ·  3 epoch / 279 步 / ~37min      │
│    loss 5.4→1.03  →  merge 成 HF 模型 + LoRA adapter                            │
└──────────────────────────────────────────────────────────────────────────────┘
            │  trained policy
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ ⑥ 评估 (held-out 159 用户)              eval_sft_model.py  (冻结 BGE)           │
│    对比: B3 floor → Base 0-shot → Teacher → SFT → B4 oracle                    │
│    真实结论: H1 稳健(~1.5×); teacher 弱于 base → 模仿式 SFT 无正收益            │
└──────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
        ⑦ 下一步: 修数据(self-distill≥base) + 转 2B + GRPO RL (recall 当 reward, §6)
```

*①–③ = 数据/伪标签构建（Bedrock）；④–⑤ = 训练（verl, 本地 GPU）；⑥ = 评估（含 base 对照）；⑦ = RL。*

---

---

## 1. Design Updates

 
**① 目标：当前 impression 点击 → 未来 5 次点击（next-5）。**
监督目标改为用户**之后 ≤5 次真实点击**（跨多个后续 impression，按时间序），每条点击用其所在
impression 的源分类打标签。这才是"近期并存意图"的真实信号——用户的运动、时政、八卦点击
往往分散在后面几屏，而非同一屏。

**② 动态分配（floored）。** 每个意图生成 `clamp(该意图在 next-5 中的命中次数, 1, 3)` 条 query。
下限 1 → 永不塌缩（保 H1）；上限随该意图近期复现频率浮动。 

 

---

## 2. Metrics Update Details

先对齐三个共用概念，后面 metric / 协议都建立在它们上：

| | 是什么 | 具体物 |
|---|---|---|
| **target（正例）** | 用户真实点击的新闻（要被检索回来的答案） | 见下「协议」 |
| **pool（候选池）** | 检索/排序的范围 | 某 impression 当屏展示的候选列表（中位数 ~24 条） |
| **query** | 拿去池里检索的文本 | 模型/教师/模板那句话，冻结 BGE 编码后算余弦相似度排序 |

命中判定：`target ∈ topk(query, pool, K)`（用 query 给 pool 打分排序，看 target 进没进前 K；`@K` = 检索深度）。

### 2.1 两个 metric — 一个证「每意图不塌缩」，一个证「多意图 > 单目标」

> 拿一个例子贯穿：某 moment 的 target = `{N1,N2(个性化), N3,N5(热门), N4(时事)}`，探索这次没 target。

- **Metric 1 — per-source 微观 recall**：**每个意图各算各的**。分母 = 该意图自己的 target 数，query 只用该意图那一条。
  - 例：trending 这条 query，分母 = `|{N3,N5}|` = **2**，若只命中 N3 → recall = 1/2 = **0.5**。
  - **作用**：证明*每个意图单独都 work*，探索/时事这类非主导意图不被抹掉。
- **Metric 2 — aggregate 总覆盖**：**整套系统 vs 单目标**。分母 = 整个 moment 的全部 target，比较两种 query 配置：
  - **MULTI**（多意图）= 用全部 4 条 query；分母 = `|{N1..N5}|` = **5**，任一 query 命中即算 → 盖住 N1–N4 = 4/5 = **0.8**。
  - **SINGLE**（单目标）= 只用个性化一条；分母还是 **5**，它擅长 N1,N2 但捞不到热门/时事 → 2/5 = **0.4**。
  - **作用**：**0.8 vs 0.4 就是 H1**——一个再好的单一目标也盖不住并存意图。

公式见 `sft_design_decisions.md` Decision 2.6。

### 2.2 target 怎么取 — 协议决定 next-1 / next-5（与 metric 无关）

target 到底是哪些点击，由**协议**决定，**和上面 Metric 1/2 正交**（同一协议下 M1、M2 用同一套 target）：

| | target 取自 | pool | 定位 |
|---|---|---|---|
| **Protocol A（rerank）** | **当前 impression 的点击**（≈ next-1 当屏） | 当屏 ~24 候选（所有 target 共享） | 单屏重排，**对标 Rec-R1/GLoSS，可比** |
| **Protocol B（retrieval, micro）** | **next-5**（之后 ≤5 次点击，跨多屏） | **每条 target 回到自己源 impression 的池**（不合并池，micro） | 预测"近未来意图"，**承载多意图故事** |

> 注意：`@1/3/5/10` 是**检索深度 top-K**（前几名），**不是** next-K。两者别混——Protocol B 的 `@5` = "在 next-5 这套 target 上，看每条有没有进池子前 5 名"。
> micro recall = 数命中的 target 数，不做每屏平均（强命中不被稀释）。
> retriever 不统一：各方法用各自原生（我们/B1/B3/B4 = 冻结 BGE；B2 Rec-R1 = BM25），公平性靠**同 top-K + 同 ground-truth**。

### 2.3 下面报告怎么搭配读

两个 metric × 两个协议共 4 格，我们主推**对角线**两格（最能讲清各自的故事）：

- **Metric 1 看 Protocol A**（记作 **1-A**）：单屏内每个意图的命中，最干净地证明"不塌缩"，且与 Rec-R1 同口径可比。
- **Metric 2 看 Protocol B**（记作 **2-B**）：跨屏 next-5 的总覆盖，多意图 union 的优势只在这里显现（单屏 rerank 里 target 同质，融合反被稀释——§6 会展开）。

（另外两格 1-B / 2-A 完整表里都有，作为补充，不作主线。）

---

## 3. 搭好 baseline 体系 + 量化 H1

| | 名字 | query 是什么 | retriever | 角色 |
|---|---|---|---|---|
| **B1** | flat-profile | 用户历史标题拼**一条** query | BGE | 朴素**单 query** 对照 |
| **B2** | Rec-R1（对标 SOTA） | 历史标题+摘要拼的信息密集**一条**长 query | **BM25**（其原生） | 强**单 query** 对照 |
| **B3** | 模板（floor） | **每意图一句**模板，只用输入侧类目（profile/context），不看 target | BGE | **地板** |
| **B4** | oracle（ceiling） | 从**真 target 类目**反构（cat / sub 两档粒度） | BGE | **天花板** |

两组角色：**B1/B2 = 单 query**（一条应付全部意图，作 H1 的"单目标"对照）；**B3/B4 = 每意图一条**（给 per-source 划地板/天花板区间）。
B2 用 BM25 是因为 Rec-R1 长 query 是 lexical-dense 的，BM25 是它的原生 retriever；公平性靠同 top-K + 同 ground-truth（§2）。

**B3 模板细节（§5 当 floor 用的就是它）**：每个意图一句手写模板，`{c}` 占位符**只从输入侧填**类目（不看 target）：

| 意图 | 模板 | `{c}` 类目来源 |
|---|---|---|
| Personalized | `"{c} news similar to what I usually read"` | 用户**历史点击** top-2 类目 |
| Exploratory | `"interesting news outside my usual topics, such as {c}"` | **novel 类目**（见注 1） |
| Trending | `"popular trending {c} stories right now"` | **CONTEXT**（热门 burst）top-2 类目 |
| Zeitgeist | `"breaking {c} events and current developments happening today"` | **CONTEXT**（事件 burst）top-2 类目 |

例：某用户历史多为 sports → Personalized B3 = *"sports news similar to what I usually read"*。
> 注 1（诚实标注）：Exploratory 的 novel 类目 = 探索 target 的 top-3 ⊖ 用户历史 top-5（用了一点 target 信息），
> 这让 B3 在探索上**更强** → 是**更难超的 floor**，对我们偏严（保守）。其余 3 意图纯输入侧、完全不看 target。
> 注 2：另有一版 generic B3（`run_baselines_rerank.py`）trending/zeitgeist 模板连类目都不填、更弱；§6 用的是上面这版更公平的 fair B3。



---

## 4. 训出 SFT policy（训练落地）

- **数据**：24,012 train / 1,488 val / **2,856 test（按用户隔离，159 held-out 用户从不进训练）**。每行 = moment × intent × div 的 chat 样本，loss 只算 assistant（query）段。
- **模型**：`Qwen/Qwen3-4B-Instruct-2507`（non-thinking instruct）。
  - ⚠️ **踩坑**：原计划 Qwen3.5-2B，但其 chat template 有硬约束（system 必须在首位 / 必须有 user turn），与 **verl 0.9 逐-turn 渲染**（为构造 loss mask 单独渲染每段）根本冲突，反复崩。换 Qwen3-4B-2507（模板宽松、无 `<think>`）后一次跑通。
- **训练**：verl 0.9 + LoRA(r16/α32, all-linear) + FSDP，8×A100，3 epoch / 279 步，**~37 分钟**。
  - **loss 5.4 → 1.03，val/loss 单调降至 1.034 平台，无过拟合**。
- LoRA 已 merge 成 HF 模型 + 单独 adapter（RL 阶段可挂回 base）。

---

## 5. SFT 结果 — held-out 159 用户 / 238 moment

> ⚠️ **重要修正（覆盖此前的乐观结论）**：之前报的"SFT 3/4 意图超教师、逼近 oracle"是**错的**——
> verl 的 LoRA merge **没生效**（导出的 `merged_hf` 权重与 base 逐位相同，`||merged−base||=0`），
> 当时评的其实是 **base 模型**。用 PEFT 手动重新 merge（`merged_fixed`，`||merged−base||≈0.28` ✅）后重评，
> 真实结论变了。**抓出这个 bug 的正是新加的 base zero-shot 对照**（它和"SFT"输出 100% 相同 → 露馅）。

对比链：**B3 floor → Base 0-shot（同模型同 prompt，未训练）→ Teacher（SFT 模仿对象）→ SFT（真实）→ B4 oracle**。
base zero-shot 是**关键控制组**：和 SFT 同一个 Qwen3-4B、同 prompt、同 div，唯一差别 = 有没有用我们的数据训过。完整表见 `reports/eval_sft_table.md`。

### 主线一 = 1-A：Metric 1 × Protocol A（per-source R@1，每意图取最优 div）

| 意图 | B3 floor | **Base 0-shot** | Teacher | **SFT（真实）** | B4 oracle |
|---|---|---|---|---|---|
| **Personalized** | 0.068 | **0.214** | 0.168 | 0.180 | 0.226 |
| **Trending** | 0.070 | **0.260** | 0.097 | 0.093 | 0.263 |
| **Zeitgeist** | 0.079 | **0.193** | 0.129 | 0.171 | 0.243 |
| **Exploratory** | 0.125 | 0.100 | 0.106 | **0.125** | 0.319 |

**真实结论（要诚实讲）：**
1. **Base 模型本身已经很强**（Trending/Zeitgeist/Personalized 都接近 oracle）——之前误当成"SFT 战果"的，全是 base 的能力。
2. **SFT 反而略低于 base**（3/4 意图）。根因看表就懂：**Teacher（Sonnet-4.6）各意图 R@1 普遍低于 Base 0-shot**（Trending 0.09 vs 0.26、Zeitgeist 0.13 vs 0.19）——**强 base 模仿弱 teacher，被往下拽**。这是经典的"teacher 弱于 student 时蒸馏有害"。
3. 唯一 Exploratory 持平（SFT 0.125 = base 最优档），但离 oracle 0.319 仍很远。

→ **直接含义：以"模仿 Sonnet-4.6 单条 query"为目标的 SFT warm-start，对这个已经很强的 base 不成立。**（详见 §6 路线调整。）

### 主线二 = 2-B：Metric 2 × Protocol B — 多意图 union > 单一目标（H1 仍然成立！）

H1 是**接口层面**的事实，与"谁当 policy"无关 → 不受 merge bug 影响。分母 = next-5 全集 T(m)；
**MULTI** = 4 意图 query union，**SINGLE** = 只用 personalized 一条。**R@5 总覆盖：**

| 方法 | MULTI（4 意图） | SINGLE（单 query） | 倍数 |
|---|---|---|---|
| B3 floor | 0.500 | 0.337 | 1.48× |
| Base 0-shot div0.2 | 0.585 | 0.421 | 1.39× |
| Teacher div0.5 | 0.626 | 0.390 | **1.61×** |
| SFT div0.2 | 0.592 | 0.395 | **1.50×** |
| B4 oracle | 0.627 | 0.447 | 1.40× |

→ **不管用哪个模型当 policy，多意图 union 的总覆盖都 ~1.4–1.6× 碾压最佳单 query。**
**这就是量化的 H1：一个再好的单一目标也盖不住并存意图**——而且这个结论稳健，不依赖 SFT 是否成功。

### 小结
- **坏消息**：以"模仿 Sonnet-4.6"为目标的 SFT，对这个强 base **没有正收益**（teacher 偏弱）。
- **好消息**：① 项目的核心假设 **H1（多意图 > 单目标，~1.5×）依然成立且稳健**；② base 离 oracle 仍有可观 gap（尤其 Exploratory 0.10→0.32），**这正是 RL 用 recall 当 reward 该补的空间**——RL 不需要 teacher，直接奖励高 recall 的 query。

---

## 6. 下一步路线图（依据真实结果调整）

真实结果改变了优先级：**"模仿 Sonnet-4.6"的 SFT 对强 base 没有正收益**，但 **H1 稳健、base 离 oracle 仍有大 gap**。所以重心从"warm-start SFT"转向**用 recall 信号直接优化**。

### Step 1 — 修数据质量：让监督信号 ≥ base（不能再让模型变差）

问题根因是 **teacher 弱于 base**。两条路（可并行）：
- **A. self-distill / 拒绝采样（推荐）**：用 base 自己对每个 moment 多采样几条 query → 冻结 BGE 打 recall 分 → **只保留 recall 高于 base 平均的样本**当 SFT 标签。这样监督信号天然 ≥ base，SFT 不会再倒退（STaR / rejection-sampling 思路）。
- **B. 换更强 teacher**：换更强模型或给 teacher 喂更好的上下文；但只要 teacher 仍可能弱于 base，就还有倒退风险，不如 A 稳。

### Step 2 — 模型瘦身：修 Qwen3.5-2B 兼容性后转回 2B

- **动机**：当前 Qwen3-4B 偏大（RL rollout 成本高）；proposal 设定 **≤2B policy**。
- **现状**：Qwen3.5-2B 的 chat template 硬约束与 **verl 0.9 逐-turn 渲染**冲突（见 §4 踩坑），才临时用 4B。
- **计划**：修复兼容性（patch verl 逐-turn 渲染 / 调 template / 或换等价 2B），转回 ~2B。

### Step 3 — RL（GRPO）：这才是主引擎

- **为何 RL 是核心**：base 离 oracle 仍有大 gap（Exploratory 0.10→0.32、各意图都有空间），而 **RL 不需要 teacher**——直接用 recall 当 reward 奖励"召回高"的 query，绕开了"teacher 比 base 弱"的死结。
- **方案**：verl GRPO + vllm rollout，**冻结 BGE recall 当 reward**。起点可以是 **base 直接上**（既然 SFT 无正收益），或 Step 1 修好数据后的轻量 SFT。
- **预期故事**：RL 把各意图从 base 水平推向 oracle，并把 aggregate 覆盖率推向 H1 上限。

> **关于 SFT 的定位**：这次"SFT 倒退"不是失败，而是一个**有价值的负结果**——它证明对强 base 而言，*模仿一个更弱的 teacher 有害*，从而把方案逻辑从"先模仿再强化"清晰地推向"**直接用任务信号（recall）强化**"。这反而让 RL-centric 的故事更硬。

---

## 附录 — System Prompts

项目里有**两个** system prompt，分属流程的不同阶段：

### A. 教师生成 prompt（`gen_llm_queries.py`，Bedrock Sonnet-4.6 造伪标签）

一次 call 让老师为**一个 moment 同时**产出 4 意图 × 3 div = 12 条 query；含反 reward-hack 的硬规则（实体只准来自给定材料、不许抄点击/标题）。

```
You generate natural-language search queries for a NEWS recommendation system. Each query
describes the KIND of news a reader wants next — it is a retrieval query, not a headline.

You serve FOUR coexisting intents at once for one reader at one moment:
  - personalized : content matching the reader's long-standing taste.
  - exploratory  : content OUTSIDE their usual topics, to broaden them.
  - trending     : what is broadly popular right now.
  - zeitgeist    : major real-world events happening right now.

For EACH intent, produce THREE queries at increasing specificity, set by a diversity level div:
  div=0.8 BROAD   — top-level categories; a wide net.
  div=0.5 MEDIUM  — sub-topic level; narrower.
  div=0.2 FOCUSED — highly specific: the reader's precise niche, or the concrete current event.

Rules:
- Each query: 5–18 words, natural phrasing, no surrounding quotes.
- You MAY name specific entities (people, teams, places, events, products) ONLY if they appear
  in the material provided for that intent. NEVER invent names not given. NEVER use
  clicked/headline text.
- div=0.2 should be the most specific — use the concrete entities from the material when given;
  if none are given for that intent, make it a specific sub-topic instead.
- Exploratory points AWAY from the usual categories; never reuse them.
- Keep the three div levels distinct, and the four intents distinct from each other.
- Output ONLY valid JSON, exactly this shape, nothing else:
  {"personalized":{"0.8":"...","0.5":"...","0.2":"..."}, ...four intents...}
```

### B. Policy prompt（`assemble_sft_verl.py`，SFT 训练 / 评估 / base zero-shot **共用**）

policy 每次只为**一个 (intent, div)** 产出**一条** query。**SFT、base zero-shot 控制、推理时用的是同一个 prompt** —— 这正是 §5 zero-shot 对照公平的基础（同模型族、同 prompt、同 div，唯一变量 = 有没有用我们的数据训过）。

**system：**
```
You are a query generator for a news recommendation system. Given a reader's PROFILE, recent
SESSION, current CONTEXT (trending topics and breaking events), a target INTENT, and a
diversity level DIV, output ONE natural-language retrieval query.

Intents:
- Personalized: match the reader's long-standing taste.
- Exploratory: reach OUTSIDE their usual topics.
- Trending: what is broadly popular right now.
- Zeitgeist: major current events happening now.

DIV controls specificity: 0.8 = broad (category level), 0.5 = medium (sub-topic),
0.2 = focused (specific niche or named current event). Output only the query, nothing else.
```

**user（每行一个样本）：**
```
[PROFILE]
{profile_nl}

[SESSION]
{最近 ≤3 次点击}

[CONTEXT]
{当时段热门 + 时事 burst}


[INTENT] {Personalized | Exploratory | Trending | Zeitgeist}
[DIV] {0.8 | 0.5 | 0.2}
```

