# 进展汇报 — 6/16 → 6/23（多意图 query 生成）

> **一句话**：把项目从"设计 + 模板伪标签"推进到**完整的 SFT warm-start 闭环已跑通**——
> 5000 用户画像 → LLM 教师 query → 训出 Qwen3-4B policy → 在 held-out 用户上评估。
> SFT 模型在 **3/4 意图上超过教师、逼近 oracle 天花板**，并精确暴露了 RL 阶段要主攻的弱项。
> 下一步 propose：**GRPO RL（recall 当 reward）**。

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
│ ⑥ 评估 (held-out 159 用户)                    eval_sft_model.py  (冻结 BGE)     │
│    对比: B3 floor → Teacher → SFT → B4 oracle                                  │
│    两个 metric × 两个协议  →  3/4 意图超教师, 逼近 oracle                       │
└──────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
        ⑦ 下一步: GRPO RL —— 冻结 BGE recall 当 reward, 从 SFT 续训 (§7)
```

*①–③ = 数据/伪标签构建（Bedrock）；④–⑤ = 训练（verl, 本地 GPU）；⑥ = 评估；⑦ = RL（Pending）。*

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

**B3 模板细节（§6 当 floor 用的就是它）**：每个意图一句手写模板，`{c}` 占位符**只从输入侧填**类目（不看 target）：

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

对比链：**B3 floor → Teacher(SFT 模仿的对象) → SFT(我们的模型) → B4 oracle 天花板**。
所有方法在同一批 moment 重算，内部可比。**两个 metric 都看**（定义和例子见 §2），完整表见 `reports/eval_sft_table.md`。

> **为何不列 B1/B2**：①B3 是更强、更公平的地板（prompt-engineered 每意图模板 > B1 朴素拼历史），当 floor 对 SFT 更严格；
> ②B2 是 BM25，与本表全 BGE 的方法不同 retriever，Need Training, Will do later；
> ③"单 vs 多意图"的对照已由 Metric 2 的 **SINGLE 锚点**（SFT 自己只用一条 query）承担，比外部 B1 更直接。

### 主线一 = 1-A：Metric 1 × Protocol A — 每个意图单独都 work

**Recall@1（检索深度 top-1，最能区分）：**

> 注：每个意图我们都测了 **div=0.8/0.5/0.2 三档、各自独立一行**（完整见 `eval_sft_table.md`，
> 无平均无合并）。下表「最佳」= 该意图在三档中最高的那一档（Pers/Zeit 取 div0.2，Tren/Expl 取 div0.5）。
> 规律：div 越小（越具体）大体 recall 越高，印证 `<div>` 设计有效。

| 意图 | B3 floor | Teacher 最佳 | **SFT 最佳** | B4 oracle | 解读 |
|---|---|---|---|---|---|
| **Personalized** | 0.068 | 0.168 | **0.214** | 0.226 | 几乎贴满天花板 ✅ |
| **Trending** | 0.070 | 0.097 | **0.260** | 0.263 | **学生 2.7× 超老师，逼近 oracle** ✅ |
| **Zeitgeist** | 0.079 | 0.129 | **0.193** | 0.243 | 稳超老师 ✅ |
| **Exploratory** | 0.125 | 0.106 | 0.100 | 0.319 | **回退，离 oracle 最远** ⚠️ |

1. **3/4 意图"学生超老师"。** Personalized 贴住 oracle、Trending 暴涨、Zeitgeist 稳超——
   模型从多条教师样本里学到了比任一单条教师 query 更好的泛化。**没有 reward-hacking**（不看 target、靠 profile/context 也能逼近 oracle）。
2. **Exploratory 是明确短板。** SFT(0.10) 不仅没超教师，在 Protocol B R@5 甚至从教师的 0.63 掉到 0.35、**低于模板 floor 0.51**。原因：exploratory 要"跳出惯常品类"、标签方差最大，greedy SFT 倾向收敛到保守/高频模式，把发散性磨平了。

#### div 三档各自的结果（SFT，Protocol A R@1）

上表的"SFT 最佳"是每意图在三档里取最高。下面把 **SFT 在 div=0.8/0.5/0.2 三档各自**的 per-source recall 列开（无合并），看 `<div>` 粒度的趋势：

| 意图 | div0.8（宽/类目级） | div0.5（中/子话题） | div0.2（窄/具体实体） | 最优档 |
|---|---|---|---|---|
| **Personalized** | 0.190 | 0.181 | **0.214** | div0.2 |
| **Trending** | 0.153 | **0.260** | 0.237 | div0.5 |
| **Zeitgeist** | 0.093 | 0.164 | **0.193** | div0.2 |
| **Exploratory** | 0.050 | **0.100** | 0.098 | div0.5 |

- **总体：div 越小（越具体）recall 越高** —— Personalized/Zeitgeist 在最窄的 div0.2 最好，证明"具体到实体/事件"的 query 召回更准，`<div>` 控制粒度的设计有效。
- **Trending/Exploratory 在 div0.5 见顶**：太窄（0.2）反而略降——热门/探索本就偏"话题面"而非单一实体，中等粒度最贴合。
- **启示**：最优 div **因意图而异**，不存在全局最佳档 → 正好支撑"让 div 成为策略的一部分、由模型/RL 自己选粒度"，而非写死一档。

### 主线二 = 2-B：Metric 2 × Protocol B — 多意图 union > 单一目标（H1）

分母 = 整个 moment 的 next-5 目标集 T(m)。**MULTI** = 4 意图 query 合并（union-over-queries）；
**SINGLE** = 只用 personalized 一条 query 覆盖全部 T(m)。**R@5 总覆盖：**

| 方法 | MULTI（4 意图） | SINGLE（单 query） | 倍数 |
|---|---|---|---|
| B3 floor | 0.500 | 0.337 | 1.48× |
| Teacher div0.5 | 0.626 | 0.390 | **1.61×** |
| **SFT div0.2** | **0.585** | 0.421 | 1.39× |
| B4 oracle | 0.627 | 0.447 | 1.40× |

→ **所有方法下，多意图 union 的总覆盖都 ~1.4–1.6× 碾压最佳单 query。** SFT 的 MULTI@5 = 0.585，
已逼近 oracle 的 0.627，远超自己单 query 的 0.421。**这就是量化的 H1：一个再好的单一目标也盖不住并存意图。**

**为什么只用 2-B 讲 H1（§2.3 的预告，这里给数字）**：在 Protocol A 下 MULTI 反而略低于 SINGLE
（SFT div0.2：MULTI@5 0.433 < SINGLE 0.477）——A 是单屏 ~24 候选、target 全是当前屏的同质点击，
RRF 融合 4 条意图 query 时，3 条"非本屏意图"的 query 引入噪声、稀释了排序。多意图覆盖的优势天然只在
**跨屏的 Protocol B** 显现（单屏 rerank 里目标本就同质），这正是 H1 走 2-B 的原因。

### 小结
整体落在 floor 与 ceiling 之间偏上，符合 warm-start 预期：给 RL 一个远高于地板的起点。
Metric 1 证明*每个意图单独都 work*，Metric 2 证明*多意图合起来 1.4–1.6× 超单目标*。

---

## 6. 下一步路线图（RL 先不急，分三步走）

SFT 闭环已验证可行。**GRPO 不急着上**，先把数据链路和模型基座打扎实，再进 RL。

### Step 1 — 扩数据 + 完善数据链路（先做）

- **生成更多教师 query**：当前只有 2,363 moment（来自 5,000 画像，且受 per-source 采样配额限制）。扩到更大规模，让 SFT/RL 有更厚的数据。
- **完善链路**：把 ①画像 → ②组装 → ③教师 query → ④训练集 串成更顺、可复跑的流程；补齐目前缺的环节（如冷启动/会话漂移样本进入教师生成、画像覆盖率提升）。
- **目的**：数据是地基，先把量和质做上去，RL 才有稳定的起点和上限。

### Step 2 — 模型瘦身：修 Qwen3.5-2B 兼容性后转回 2B

- **动机**：当前 **Qwen3-4B 可能偏大**（RL 阶段 rollout 成本高、迭代慢）；proposal 设定的是 **≤2B policy**。
- **现状**：原计划的 **Qwen3.5-2B 与 verl 训练框架有兼容性问题**（其 chat template 硬约束 system 必须在首位 / 必须有 user turn，与 verl 0.9 逐-turn 渲染冲突——见 §4 踩坑），才临时换到 4B。
- **计划**：修复该兼容性（patch verl 的逐-turn 渲染 / 调整 chat template / 或换 2B 的等价模型），**转回 ~2B 基座**，让模型规模回到 proposal 设定、降低 RL 成本。

### Step 3 — RL（GRPO）

- **核心动机**：SFT 给出非零起点，但留下两块 headroom——① **Exploratory 被磨平**（最该用 reward 顶起来：recall 直接奖励"跳得准"的发散 query）；② 其余意图距 oracle 仍有最后一截。
- **方案**：verl GRPO + vllm rollout，**冻结 BGE recall 当 reward**，从 SFT 的 LoRA/merged 续训。
- **预期故事**：RL 把 Exploratory 从"低于 floor"拉回"接近 oracle"，并把 aggregate 覆盖率从 SFT 推向 H1 上限。

> 备注：Exploratory 回退值得在 RL 前做一次小 ablation（采样温度 / 是否分意图分别训）确认是 SFT 拟合问题而非数据问题。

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

