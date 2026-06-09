  # 项目提案 — 基于强化学习的内容发现个性化多源 Query 生成

> 组内讨论稿。在原始 intern proposal（`original_doc.md`）基础上扩展。
> 新增：具体的 method/pipeline、可执行训练方案、为项目降风险的 Week 1-2 数据结果、评测方案。
>
> **状态标记：** ✅ 已完成且已验证 · 🔶 已设计、待实现。
> （早期草稿把 H2/H3 留作开放方向；本版给出了具体机制——H2 = session 进 prompt + reward 塑造，H3 = `<div>` token，见 Method §3.2–3.3。）

---

## Problem（问题）

现代内容发现界面会给用户展示可点击的自然语言提示词 —— 比如 *"值得追的悬疑剧"*、
*"大家都在看的突发新闻"*。每个提示词背后是一次检索调用，而这些提示词来自**四个不同的意图源**：

- **Trending（热门）** —— 当前大众正在互动什么
- **Personalized（个性化）** —— 用户一贯的口味
  - **Exploratory（探索）** —— 用户尚未接触的陌生领域
- **Zeitgeist（时事）** —— 当前现实世界的事件与文化热点

如今检索阶段**只发出一条 dense query，由用户 profile 的单一扁平编码构造而成**（profile 离线从行为历史
摘要而来 —— 有损、可能过时、对稀疏用户还会部分缺失）。这带来三个失败：

1. **源身份被抹平。** 4 个源都从同一份扁平 profile 召回，于是本该*探索*的源只能召回已有口味的近邻 —— 它根本探索不了。
2. **Profile 与当前 context 的矛盾不可见。** 当用户当前 session 与长期 profile 矛盾时（口味切换、流失回归、家长看儿童内容），检索无法察觉也无法调整。
3. **稀疏 profile 用户整体退化**，而不是优雅地绕开缺失信号。

**核心矛盾：一条扁平 query 无法同时服务四种不同意图。**

---

## Hypotheses（假设）

- **H1（主）。** 一个小生成模型，**为每个源各生成一条检索 sub-query**，用**端到端检索质量**作为 RL reward
  训练，能打败确定性模板拼接和扁平 profile 检索。
- **H2（最具新意）。** 让生成器以**短期 session state** 为条件，policy 学会何时降权过时 profile、
  何时信任当前 session —— 统一处理 staleness / cold-start / 意图切换。**无需新 token、无需标签**：
  PROFILE 与 SESSION 都在 prompt 里，policy 通过 attention 自行权衡，recall reward（用用户本 session
  真实点击算）塑造行为——profile 与 session 矛盾时信任 session 检索更准，RL 自然学到。用**分桶评测 +
  −session ablation** 证明（见 Method/Eval）。
- **H3。** 一个由**调用方指定**的 **diversity 控制 token `<div:·>`**，让单个 policy 无需重训即可遍历
  relevance↔diversity 的 Pareto frontier，用 diversity-following reward 训练。

> **为什么 H2 不需要 token 而 H3 需要：** "信 profile 还是 session" 完全能从 prompt 里已有的
> PROFILE/SESSION 字段推出——加 token 是多余装置。"要多发散" 是 prompt 无法透露的外部指令，所以 H3 需要
> 一个显式 `<div>` 输入。

---

## Why Publishable（为什么能发表 / 新意）

- **没有现成工作把这三条线结合起来。** 个性化检索的 query 生成是 supervised/zero-shot（PBR、DMQR）；
  RL-for-retrieval 只生成*单条* query（LeReT）；多 query 方法是 prompt 工程而非 per-source RL 训练。
  我们正处在 **多源 query 生成 × 行为 reward RL × 可控检索** 的交叉空白点。
- **H2 确实未被充分探索。** 几乎没有公开工作把 LLM 摘要出的 profile 当作**一个检索器必须去推理的
  不确定输入**，在 session 与之矛盾时动态降权。这是我们最锋利的差异化点。
- **可部署的定位。** ≤1B policy + 冻结 retriever；reward 是离线检索 recall —— 无需人工标注、无需线上实验即可训练。

---

## Method（方法）

一切都通过**同一个 prompt 接口**实现。单个 ≤1B policy 每个源调用一次；H1/H2/H3 是同一 prompt 里的三个字段。
**这是设计的核心，组里应重点看这里。**

```
[USER PROFILE]      长期 profile 摘要（来自历史）                   ← per-user
[SESSION]           当前 session 的近期点击                          ← per-user（H2：只是一个字段）
[DIVERSITY]         <div:0.3>  0.1 … 0.9                            ← 调用方指定的 token（H3）
[TRENDING CONTEXT]  全局热门类目/标题（每小时）                     ← per-time
[ZEITGEIST CONTEXT] 全局 burst 事件/实体（每天）                    ← per-time
[SOURCE]            {Trending | Personalized | Exploratory | Zeitgeist}
→ 生成一条自然语言发现提示词：
```

`<div>` 是唯一的控制 token（调用方 clamp 的输入）。H2 不需要 token —— 就是 `[SESSION]` 字段 + reward 完成其余的事。

**3.1 多源生成（H1）— 🔶 已设计。**
policy 对每个 `[SOURCE]` 生成一条 sub-query。每条 sub-query 在冻结的 BGE 索引里召回 top-K；
reward = 检索 recall（对比该源的 ground-truth target，Week 1-2 已挖出）。不同源读不同字段：
Personalized/Exploratory 主用 PROFILE+SESSION；Trending/Zeitgeist 必须用 per-time CONTEXT 字段
（这些是*外部、时变*的事实，无法从 profile 推出 —— 不喂就会编造过时热点）。

**3.2 Session 条件化（H2）— 🔶 已设计。**
**SOURCE 和"信谁"是两个正交维度**：`[SOURCE]` 指定意图（Personalized 还是 Exploratory…）；"信谁"指
这条 query 该靠**长期 PROFILE 还是当前 SESSION**。H2 管的是后者。举例：球迷（profile=sports）此刻在看政治
—— `Personalized` 下，"匹配口味" 可以是球（信 profile）*或*政治（信 session）；`Exploratory` 下，"避开已知"
也随"哪个算已知"而方向相反。policy 通过 attention 自行权衡 PROFILE 与 SESSION，直接解码 —— **无额外 token、
无标签。** recall reward（用用户在本 session 的*真实*点击算）完成教学：两者矛盾时，偏向 SESSION 检索更准，
GRPO 奖上去，于是 policy *学会*"矛盾→信 session，一致→信 profile"。这正是 LLM-TUP（静态 attention 融合）
没做的 RL + 动态降权。*前提条件：* batch 必须有足够多的 shift/cold-start 样本，否则 policy 见不到这个情形
—— 故需 oversample（H2 能学成的前提，不是装饰）。*可证伪的预测：* H2 效果应集中在 Personalized/Exploratory；
Trending/Zeitgeist 靠外部 context、应几乎不变。

**3.3 Diversity 控制 token（H3）— 🔶 已设计。**
*这里的 diversity = 返回的 top-20 列表**内部**有多异质*（intra-list diversity, ILD = 结果两两平均距离），
**不是**离用户口味多远。例：球迷在 `Personalized` 下，低 div → 全是 NFL；高 div → NFL+NBA+MLB+体育博彩
（仍是体育，但跨子领域铺开）。`<div:d>` 是**输入** prefix；SFT/RL 期间随机扫描 `d ∈ {0.1…0.9}`，并加
`R_followdiv = 1 − |ILD(retrieved) − d|`，让 policy 学会按指令调发散/调聚焦。推理时调用方 clamp `<div>`；
**一个 policy 扫出整条 frontier，无需为每个点重训**（参考 CoRec）。H3 需要显式 token，正因为"要多发散"是
prompt 无法透露的外部指令。

**3.4 Reward 设计 — 🔶 已设计。**
- **主：** `R_recall(s) = Recall@K(retrieved | targets[s])`，K=20，per source，位置去偏。
- **辅助：** `R_div`（Exploratory 的 novelty bonus）、`R_format`（合法 NL，5–25 词）、
  `R_cross = −max_{s'≠s} cos(q_s, q_{s'})`（4 条 query 必须互不相同 —— 防源坍缩的关键）。
- **H3：** `R_followdiv`（上）。
- **总：** `R = R_recall + 0.2·R_div + 0.1·R_format + 0.2·R_cross + 0.3·R_followdiv`；各分量归一化到 [0,1]，
  用 running mean/std 做 reward whitening。

---

## Training Plan：Qwen3.5-2B + GRPO on MIND  🔶

**数据构造。**
- 来源：MIND `behaviors.tsv`（impression session）+ `news.tsv`（标题、摘要、category、Wikipedia 实体）。
- 长期 profile：LLM 摘要历史成 NL 摘要（缓存）。Session state：前 30 分钟内点击的标题。
- per-time context（预计算、全用户共享 —— 成本低）：Trending（每小时）、Zeitgeist（每天）。
  **同一套统计同时产出 context（输入）和 Trending/Zeitgeist target（监督）** —— 算一次，两用。
- 4 源 ground-truth target：从点击挖出（Week 1-2 产出，见结果）。
- **严格无未来泄露：** 每个时间窗口统计只用时刻 *t* 之前的数据。

**模型。**
- Generator policy：**Qwen/Qwen3.5-2B**。Retriever：**BGE-base-en-v1.5**（768-d），编码所有 news，**冻结**。
- Reward = 检索 recall（标量）；无需 learned reward model。

**Stage 1 — SFT 热启。**
- 伪标签**从 target 反向构造**（取该源 target news，抽其*类目/genre 级共性* —— 绝不用字面标题，防 reward-hacking
  —— 压成一条 query）。从"答案"反推的 query 几乎必然能召回它。
- **质量由客观裁判保证，不靠 GPT：** 所有候选都过 `recall ≥ baseline` 筛选。GPT-4o 只是兜底
  （每样本 N=8 候选，留 recall 最高），只在便宜方法失败的样本上用。
- **约 5–10K 筛后样本可能就够**（Instruct + LoRA 学得快）。SFT 不需完美 —— 只需给 RL 一个非 0 起点。
  关卡：val Recall@20 ≥ 扁平 profile baseline。
- 超参：lr 1e-5、batch 64、2–3 epoch、BF16、LoRA r=16。**RL 的 KL 锚点 = SFT 后的模型。**

**Stage 2 — GRPO RL。**
- **GRPO**（无 critic → 省显存；4 个源天然构成 rollout group）。*选 GRPO 是工程理由（原生 group、无 critic），
  不是 GRPO>PPO 的实证 claim。*
- Group：每个 `(profile, session, diversity)` prompt，采样 4 源 × 4 trajectory = 16；组内归一化 advantage。
- KL：β=0.05 锚到 SFT 模型。探索：温度 1.0 / top-p 0.95（训练），0.7/0.9（推理），entropy bonus 0.01。
- 超参：lr 5e-7、rollout batch 512、mini-batch 64、1000–2000 步。稳定性：reward clip ±5σ、grad clip ≤1.0、
  每 100 步看 val Recall@20、连续 3 次下降 early stop、BGE 冻结。
- 框架：**verl** 或 OpenRLHF（不用 TRL）。算力：SFT ~1 天；RL ~3–5 天，8×A100-80G。

**开放设计点 — 联合 vs 独立生成。** SFT：独立（每源一次 forward，干净）。RL：考虑*联合* autoregressive 生成 4 条
（每条 query 能看到前面的 → 从根上避免重复，比 `R_cross` 更直接）。做成 ablation —— 直接验证 source-collapse claim。

---

## Datasets（数据集）

- **MIND（Microsoft News）** —— 主战场。impression session、秒级时间戳、Wikipedia 实体（Zeitgeist）、新闻天然 cold-start。验证 H1/H2/H3。
- **KuaiRand（随机曝光子集）** —— 后续。随机曝光下的点击是**无偏探索 ground truth** → 在不受曝光偏差影响下验证 Exploratory 源。

---

## 已完成 — Week 1-2 结果 ✅（为项目降风险）

在 MIND-small（5万用户、15.7万 impression、6 天）上搭建并验证了完整数据管线。**尚未训练任何模型** ——
这一阶段证明监督信号确实存在。

**1. 四个源真实存在、可挖掘。** 在严格无未来泄露约束下挖出每个源的 ground-truth target：

| 源 | 挖出的 target 实例数 | 有信号的 impression 数 | 覆盖率 |
|---|---|---|---|
| Personalized | 130,962 | 97,053 | 63% |
| Trending | 118,903 | 99,245 | 63% |
| Exploratory | 73,734 | 62,248 | 40% |
| Zeitgeist | 42,415 | 38,975 | 27% |

→ 每个源都以 **4–26 倍**超过 SFT/RL 数据需求（约 5–10K）。Exploratory/Zeitgeist 较稀疏（符合预期），但绝对量充足。**GO。**

**2. Zeitgeist 信号有意义，不是噪声。** 无监督 burst 检测还原了当周真实新闻：*Santa Clarita / Saugus 高中*
（11-14 枪击案）、*Ukraine / Adam Schiff / Erdoğan*（弹劾听证 + 国事访问）、NFL 球队（比赛日）、退伍军人节
—— 强有力佐证源定义确实捕捉到真实意图。

**3. Baseline 证明问题真实（H1 动机）。** 扁平 profile 全库检索 —— 当前生产系统做法 —— 只达 **Recall@20 ≈ 0.02**。
在开放语料发现场景里，一条扁平 query 根本找不到对的内容。这正是我们要弥补的 gap。*（in-impression 重排
sanity check 确认 retriever + target 接线正确：dense > BM25、Personalized > Exploratory，均符合预期。）*

**结论：数据支持训练 —— 信号存在、干净，扁平 baseline 明显弱。正是 H1 所需的设置。**

---

## Evaluation（评测）

**怎么给生成的 query 打分（评测协议）。** 我们从不把 query 直接和 click 比 —— 中间隔着一个冻结 retriever。
模型生成的 query 被 BGE 编码、检索回 top-20 条 *news*；ground truth 是 Week 1-2 从用户 click 挖出的
**该源 target news**。于是两边都是 **news ID 的集合**，`Recall@20 = |retrieved ∩ target| / |target|`，
`NDCG@20` 同理。这同时就是 RL 的 reward —— 客观、无需人工标注（Nogueira & Cho 2017 的 reward=recall 范式）。
*注意：* 检索在全库进行，而 click 只标了用户当时见过的 ~37 条，所以"确实好但从没被曝光"的 news 会被算成未命中
（曝光偏差 → 绝对 recall 偏保守；Exploratory 用 KuaiRand 随机曝光做无偏验证）。

**H1 — 多源 RL 是否打败扁平 / 模板？**  *（方法已就绪）*
*Ours（SFT+GRPO）* vs. flat+BM25、flat+BGE、DMQR 模板、multi-vector、SFT-only。Recall@K / NDCG@K，
聚合**和分源**都报。成功 = 打败模板 + 扁平，尤其在 Exploratory/Zeitgeist 上。

**H2 — session 条件化是否处理了矛盾？**  *（分桶评测 + ablation）*
聚合指标会掩盖 H2（~80% 是延续型、主导平均值），所以分桶报告：

| 桶 | 期望 |
|---|---|
| 延续型（~80%） | 基本持平 |
| session-shift（历史 ≠ session 类目） | **H2 在此提升** |
| cold-start（截断 history） | **H2 在此提升** |

**关键证据是 −session ablation**（去掉 `[SESSION]` 字段）：它应在 shift/cold-start 桶上掉得*最狠*，
从而定位出 session 信号的因果贡献恰好落在这两个场景。cold-start 子集通过截断正常用户 history 合成（受控、供给无限）。

**H3 — 多样性控制。**
扫描 `<div>`；画 (Recall, ILD) 的 Pareto frontier；与"每个点重训固定多样性模型"对比；看 follow error 随训练下降。

**诚实的成功标准。** Exploratory/Zeitgeist 信号天生更弱、噪声更大（曝光偏差：日志数据很少给用户推探索内容）。
我们**不期望**它们绝对指标追上 Personalized。成功 = **相对各源自己 baseline 的提升** + **更高检索 novelty**，
而非绝对持平。无偏 Exploratory 验证用 KuaiRand 随机曝光。

---

## TODO（尚未实现）

- **Cold-start / session-shift 子集构造 —— 服务于 H2。** 自然 cold-start 只占 ~2% 用户，所以**合成**：
  截断正常用户的 history（留前 1–3 次点击，用其后续点击当 target），并筛出 session-shift 样本
  （历史类目 ≠ session 类目）。Week 1-2 未做（也不要求）；**仅 H2 分桶评测需要**，且依赖尚未确定的
  H2 session 数据方案 —— 等那个定了再构造。
