# 项目交接总结（贴进新窗口开头）

> 把这份贴给新窗口的 Claude，它就能接着干。项目文件都在 `/mnt/user-data/outputs/`。

## 项目一句话
Amazon Prime Video 实习项目（作者 Phanideep Gampa + mentor Pritom Akash）。训练 ≤2B 小模型，为用户**并存的多个意图各生成一条检索 query**，用 RL（GRPO）+ 检索 recall 当 reward。在**公开数据集**（MIND 主、Amazon 副、KuaiRand）上验证以证普适。**当前阶段：proposal 已打磨完可 present；正在准备 SFT 数据构造任务书。**

## 标题（已定）
**英** "Reinforcement Learning for Personalized Multi-Intent Query Generation"
**中** "基于强化学习的个性化多意图 Query 生成"
（mentor 拍板：去掉"Parallel"——空泛且会被误读成 non-autoregressive；加"Personalized"——核心。）

---

## 当前文件清单（/mnt/user-data/outputs/）
- **proposal_en.md / proposal_zh.md** —— 主交付物，中英双版，已对齐 mentor 多轮评审。**这是 present 用的版本。**
- **research_report_v6.md** —— 内部详细调研报告（最新）。v5 及更早是历史版本，勿用。
- **sft_data_task_spec.md** —— SFT 数据构造任务书（给 Claude Code），**正在完善中，有一个待定决策**（见下）。
- amazon_beauty_task_spec.md / week1_2_task_spec.md —— 已完成的数据任务（历史）。
- proposal_annotated.md —— 旧批注版（历史）。

## 关键工作流（务必遵守）
- 编辑在 `/home/claude/`，然后 `cp -f` 到 outputs，**每次 present 前必须验证 `diff=0`**（曾因 cp 被 grep 退出码截断导致交付旧版）。
- **英文行文禁用 em-dash（—）**：每次改完 `grep -o "—" proposal_en.md | wc -l` 必须为 0。markdown 的 `---`、`|---|`、表格、`–`日期范围、`−session`减号 OK；英文表格空格用 "n/a" 不用 "—"。中文不受此限。
- present 前 cp 用单独一行（避免 grep 退出码 1 截断命令）。

---

## Proposal 当前结构（节序，已定稿）
```
Introduction → Related Work → Problem Statement → Hypotheses
→ Proposed Approach → Worked Example → Training Plan → Datasets
→ Evaluation Plan → Preliminary Findings → TODO → Timeline → Extensions
```

### 各节要点
- **Introduction**：四步 arc（结构性局限→意图相互拉扯→跨域重要→research question），不放文献。research question 已改成纯问题"能否为并存的多个意图分别服务，而不是压成一个目标"（不剧透 solution）。
- **Related Work**：过渡句 + **四路线** + 每条 gap + 共同盲区收尾。四路线 = ①Prompting(LLM-REC/ONCE) ②SFT(GenUP) ③RL(GPT4Rec/GLoSS/Rec-R1/LangPTune/LettinGo) ④Multi-interest(kNN-Embed/GPR4DUR)。每篇带核实过的 arxiv 链接（见下表）。gap 用学术措辞（"lacking interpretability"非"人看不懂"）。
- **Problem Statement**：两域数据**合并成一个对照表**（MIND 4源 + Amazon 3源，列序 Personalized/Exploratory/Trending/Zeitgeist，Amazon 的 Zeitgeist=n/a）+ "Trending 与 Personalized 仅 13% 重叠"一句 + 两个失败（Source identity collapses / No recourse；后者拆成 Conflict + Missing 子点）。**不提 H1/H2 映射**。
- **Hypotheses**：mentor 加的总起句 "generating separate retrieval queries per intent lets the system serve coexisting intents without erasing the non-dominant ones"（RL成熟非卖点收进括号）+ "Specifically:" + **只有 H1/H2**（H3 已移 Extensions）。H1 标注=(multi-intent, separate query per intent)；H2 标注=(grounding each query in profile vs. session)。**括号是 plain summary 不是自夸排序**（去掉了 main/most novel/sharpest）。两贡献表（H1 Task / H2 Mechanism）。
- **Proposed Approach**：接口 `[PROFILE]/[SESSION]/[CONTEXT]/[INTENT]`。**一个 policy → 按意图分别生成多条 query（不是每意图恰好一条写死）**。生成方式 = 逐意图 vs 联合 autoregressive，作 ablation。H2 用 attention 权衡 profile/session，无额外 token、无标注。
- **Worked Example**：MIND（H2 示例）+ Amazon（H1 示例），生成为示意。
- **Datasets**：MIND 主（唯一含全四意图）、Amazon 副（领域标准 benchmark + 证普适）、KuaiRand（探索意图的唯一无偏 ground-truth，非"可选"）。意图构造对照表。
- **Evaluation Plan**：四块 ——①Metrics（一指标一点：Recall@K/NDCG@K/LLM-judge辅助）②Baselines（B1单表示/B2 Rec-R1单目标/**B3 prompt工程多意图**，公平控制=同样top-K）③评测设置（**Amazon 全库检索、MIND 候选池**，对齐 Rec-R1 分任务；KuaiRand 探索无偏）④分假设检验（H1: vs B1/B2/B3；H2: 分桶 continuation~80%/shift/cold-start + −session ablation）。成功标准（去掉了"honest"）。
- **Preliminary Findings**：不重复 Problem Statement 数据，改成"做了什么/降了风险"——①各源可大规模挖出（引用PS数据不重列）②Zeitgeist真信号（Santa Clarita枪击/弹劾/退伍军人节）③现状弱（recall很低，**不报具体数字、去掉了0.02和BM25 sanity check**）④管线跨域可跑+train-ready表。结论=可以开始训练。
- **TODO**：cold-start/session-shift 子集构造（待 H2 数据决策定了再 build）。
- **Timeline**：16周逐周明细（见下）。
- **Extensions**：H3 可控多样性（product feature，机制留 future work）。

---

## 10 篇文献 + arxiv（全部已核实正确）
| 论文 | arxiv | 路线 |
|---|---|---|
| LLM-REC | 2307.15780 (2023) | 1 Prompting |
| ONCE | 2305.06566 (2023) | 1 Prompting |
| GenUP | 2410.20643 (2024) | 2 SFT |
| GPT4Rec | 2304.03879 (2023) | 3 RL |
| GLoSS | 2506.01910 (2025) | 3 RL |
| **Rec-R1** | 2503.24289 (2025) | 3 RL（头号对标，B2 baseline） |
| LangPTune | 2410.18870 (2024) | 3 RL（生成 profile） |
| LettinGo | 2506.18309 (2025) | 3 RL（DPO profile） |
| kNN-Embed | 2205.06205 (2022) | 4 Multi-interest |
| GPR4DUR | 2310.20091 (NeurIPS 2024) | 4 Multi-interest |

**GPR4DUR 区分点（mentor 特别要求）**：它是 latent 向量/密度（不可解释），exploration 是用不确定性在**已知兴趣**里试探；我们是可读 NL query、exploration 是**跨出历史**。两种 exploration 同词不同义，必须点破。

---

## 已锁定的核心设计决策
1. **SFT = warm-start，不可跳过**（自创接口[INTENT]=Zeitgeist/外部CONTEXT/多源，base模型起点reward≈0，RL无法冷启动）。SFT-as-bootstrap 化解"批判SFT却用SFT"的张力（他们批SFT当终点，我们当起步）。
2. **profile = 原始历史**（item title+category，去掉session），**不是总结的画像**（避免撞 LangPTune/LettinGo 那条"先生成profile"的线）。
3. **session** = 最后≤3次 ∩ 最近窗口，可空。
4. 模型：Qwen3.5-2B 生成器 + BGE-base-en-v1.5 检索器（冻结）。RL=GRPO。reward=检索recall（离线，无人工标注）。
5. **检索协议分数据集**：Amazon=全库检索（field standard），MIND=候选池（全库exposure bias压垮recall）。
6. 伪标签=从每源target反向构造**类目级共性**（绝不抄字面标题，防reward-hack），过recall筛选，GPT-4o仅兜底。

## Amazon 实测结果（已整合）
Amazon Beauty 5-core：729K用户/207K item/6.6M交互。**3个干净源**（不是预想的2.5）：Personalized 117K / Exploratory 583K / Trending 112K。**Trending与Personalized仅13%重叠**→87%热销非历史品类→"当下热门"是独立信号。Zeitgeist无（电商无对应物）。H2不在Amazon验（评论数据、无真实浏览session、幸存者偏差）→H2主证据留MIND。train-ready表 amazon_dataset.parquet 已产出。

## MIND Week1-2 结果（已完成）
MIND-small 50K用户。四源可挖：Personalized 130,962 / Trending 118,903 / Exploratory 73,734 / Zeitgeist 42,415（4-26×训练需求）。Zeitgeist burst还原真实2019年11月事件。未训练模型。

---

## Timeline（16周，2026/6/1–9/20，已定）
- **Phase 1（第1-4周，6/1-6/28）建+H1**：Wk1-2数据管线(done)；Wk3 SFT数据+框架就绪+造cold-start/profile-session平衡样本；Wk4 SFT热启+SFT跑通MIND闭环。
- **Phase 2（第5-9周，6/29-8/2）打磨H1+设计RL**：Wk5首批SFT数字vs B1/B3；Wk6-7(ACL出差7/6-8) tune+加B2+Amazon也跑；Wk8设计reward+RL方案+定稿slides；**Wk9(7/27-8/2) midterm：H1两域+RL方案**。
- **Phase 3（第9-12周，7/27-8/23）RL+H2**：Wk9-10 RL训练超过纯SFT；Wk10-11评测+−session ablation核心结果；Wk12机动。
- **Phase 4（第12-16周，8/17-9/20）实验+paper**：Wk12-13实验∥paper草稿；Wk14实验收尾；**Wk15-16(9/14-20) final present+paper完成**。

---

## SFT 任务书状态（sft_data_task_spec.md）+ 唯一待定决策
任务书已写好（MIND先做、~10K/源、教H1多源生成+会读session、伪标签类目级反构造、5个Step一次一做）。

**⚠️ 卡在一个未定决策（需先拍板再改任务书）：**
关于 cold-start / session-shift 样本怎么造。已厘清：**cold-start和session-shift样本必须在SFT集里造**（否则模型没见过冲突场景，全是~80%延续型）。分歧只在伪标签编码到什么程度：
- **选项A**：伪标签按"事后正确决策"造（如cold-start样本就按"该信session"反构造）→ SFT隐含教"信谁"。风险=回到"SFT当终点"。
- **选项B（Claude推荐）**：只造情况样本+教会读字段，伪标签只反映"该query检索什么内容"，"信谁"从数据分布自然涌现(SFT)+被reward强化(RL)。cold-start时profile空→自然只能靠session（情况逼出来，非标注）。理由：信谁无可靠标注、是RL的卖点、避免SFT当终点矛盾。

**用户倾向**：用户提出"H2也要教、cold-start数据也要在这造"——即认同"必须造这些数据"，但还没在A/B之间最终拍板。Claude推荐B。**新窗口第一件事：让用户在A/B间定，然后据此补任务书的cold-start/session-shift构造Step。**

---

## 待办（按优先级）
1. **定 SFT 伪标签 A/B 决策** → 补任务书的 cold-start/session-shift 构造 Step（当前任务书缺这个专门Step，是已知缺陷）。
2. SFT 任务书定稿后丢给 Claude Code 开跑（对应 timeline 第3周）。
3. （第8周）写 RL 任务书 —— 建议等 SFT 出真实数据后再写（reward细节、候选池得看数据）。
4. 可选：present 用的"预判Q&A小抄"（已口头给过几条：这不就是Rec-R1吗/批判SFT却用SFT/H2 session够吗/4意图武断吗/GPR4DUR探索一样吗/为什么用公开数据集/parallel是什么意思）。

## present 答辩要点（已备）
- "不就是Rec-R1?" → Rec-R1生成一条猜下一item，我们生成多条服务不同意图。
- "批判SFT却用SFT?" → 他们批SFT当终点，我们当起步(bootstrap)，之后RL突破。
- "为什么不跳过SFT?" → 我们接口base模型没见过，起点0分，RL启动不了。
- "parallel什么意思?"（已改）→ 指每意图各一条query(intent层面)，非non-autoregressive解码。
- "benchmark怎么做?" → benchmark只有next-item没有query，模型从历史生成query→冻结retriever→top-K→算recall/ndcg，所有方法同样top-K，也用Rec-R1单target口径报一遍可比。
- "GPR4DUR探索一样?" → 它在已知兴趣里试探，我们跨出历史；它向量不可解释，我们NL query。
