# Intent-Q：面向分解式多意图推荐的强化式 Query 生成

>*中期报告。* **实习生：** **[JC Liang](https://quip-amazon.com/MTa9EAbmdMj)
经理：[Pritom Akash](https://quip-amazon.com/KBD9EACvKjZ)
导师：[Phanideep Gampa](https://quip-amazon.com/JOH9EAt95q8)、[Xiaoyu lu](https://quip-amazon.com/aGF9EAZxvc5)**

## 摘要

个性化推荐通常由**一次检索与排序**来服务：把用户压成单一表示，在物品池里检索并排出一个列表。但用户此刻的需求并非单一：他往往
**同时持有若干相互竞争的意图**，各自指向物品空间的不同区域。当这些共存意图被揉进同一条 query、同一次检索时，相似度会被**占主导的
意图主导**，其余意图被**结构性稀释**；本该探索的意图只能检索到既有偏好的近邻。我们提出 **Intent-Q**：把推荐显式分解成一组共存意图，
为每个意图生成一条**独立的**自然语言检索 query，使每条 query 各自驱动一次检索、指向物品空间的不同区域。单个 ≤4B 语言模型策略产出
全部 query，在一个**冻结的**稠密检索器上、以检索质量为目标用强化学习（GRPO）端到端训练：每条 query 由其各自的检索结果打分、并获得独立回报。在大库冷启动中，目标往往落在 top-k cutoff 之外，截断的 NDCG@k 恒为零、不提供梯度。为此我们引入一个连续的**全局排名奖励
（global-rank reward）**：以目标在整个候选池中的归一化排名为回报，它在整个排名区间处处有效，持续把目标向上推。我们把 Intent-Q
实例化在**三个任务**上，每个任务各配一套意图集：个性化新闻推荐（MIND）、全库序列商品推荐（Amazon Beauty）、全库商品搜索
（Amazon ESCI）。意图分解在三个任务上都带来一致增益。在 MIND 新闻上，意图分解在受控候选池协议下超越单 query 与拼接式基线，
且增益最大的正是被单次检索结构性稀释的**非主导意图**，即探索新方向与追踪爆发性事件。更重要的是，强化学习达到了仅靠提示无法
获得的意图行为：在**互补**意图（跨品类、序列后继）上，训练后的策略较其零样本基座提升约 6 倍，并**超过一个大得多的零样本模型**。
第三个任务改变的不只是领域，而是意图本身是什么：那三个意图不是我们用规则挖的，而是取自人工对"搜索词与商品之间关系"的标注
（Exact、Substitute、Complement），并且它们挂在一条 query 上而非挂在用户上，因此分解是在第三方对意图的定义下、且在完全没有
用户建模的条件下受检验的。在那里，训练后的策略把 Complement 的 NDCG@10 相对买家自己的搜索词提升 38%，且在 Exact 与
Substitute 上没有代价；它还学会了逐意图判断该不该改写 query，在改写有害处收缩为近乎原样复制，只在必须描述配套商品处才展开。

> **中期进度所在。** 完整系统已在**三个任务**上端到端训练并评测，而且*训练后*单 query 消融现在三个任务上也都有了，因此分解这条
> 主张靠的是训练对齐的比较，而不是固定的未训练基座。下文每个数字都是实测的。尚未到位的部分：§6.3 的 reward 消融依据的是 run
> 历史，而不是一次配平的对照实验；另外训练后单 query 策略在 Amazon Beauty 上后期崩塌（§6.1），所以那一支是按其验证最优步来读的，
> 而不是按 step 400。有一个结果对我们不利，并驱动下半程：在细粒度设定的 MIND 上，一个大得多的零样本模型（Sonnet）略胜我们的
> 4B 策略（0.460 vs 0.438）。

* * *

## 1. 引言

现代个性化检索，无论用户建模多复杂，最终几乎都收敛到**一次检索**：把用户压成单一表示（一条 query 或一个画像向量），
在物品池里做一次相似度匹配，返回一个排序列表。这条"生成 query 再检索"的路线（GPT4Rec、GLoSS、Rec-R1）已相当成熟，但始终是
**单条 query、单次检索**。

问题不在于这条 query 瞄准的目标是单个还是多个：一条 query 完全可以试图同时表达多种意图。问题在于**一次检索只有一个相似度空间**：
当用户此刻的多个意图被揉进同一条 query、同一次匹配时，相似度会被**占主导的意图主导**（几乎总是延续既有偏好），其余意图被
**结构性地稀释**。本该探索的意图，只能检索到已知偏好的近邻，**意图的身份在这一次坍缩的检索里丢失了**。同一次坍缩还带来第二项代价：
当长期画像与当前上下文**冲突**（口味漂移、回流的沉睡用户）或**缺失**（冷启动）时，单一表示无法表达"要不要相信它"这个决策。

关键在于，用户此刻的需求并非单点，而是一组**并发意图**，各自依赖不同信号：对既有偏好的延续（长期历史）、对其之外的探索
（当前 session 的新方向）、以及对时变外部上下文的响应（当下广泛流行的、或正在爆发的事件）。这些意图**共存且相互竞争**，且彼此
不可相互还原：探索不是"带噪声的延续"，突发事件类意图更是完全无法从历史推断。意图集合的构成随领域而变（新闻暴露出电商没有的
时效/爆发类意图，电商暴露出新闻没有的互补/品牌忠诚类意图），但结构性事实恒定：**单次坍缩的检索共享同一个相似度空间，无法服务
那些指向物品空间不同区域的并发意图。**

**Intent-Q。** 我们因此把这一次检索分解成**每意图一条自然语言 query、各自独立检索并独立回报**，由单个小策略在一个冻结稠密检索器
之上产出。本文的贡献：

1. **把意图分解当作一种检索架构。** 每意图一条 query、各带自己的检索与自己的 reward，使非主导意图不再被主导意图稀释。单个 ≤4B
   策略通过同一个 prompt 接口服务全部意图（§3.2）。
2. **在冻结检索器之上做端到端 RL。** GRPO 直接优化检索质量，不用 reward model、不用人工标签，并把信用分配穿过一个从不更新的
   检索器交给生成的 query（§3.3）。
3. **global-rank reward。** 一个连续项，即目标在整个池子里的归一化排名，恰好在截断 NDCG@k 恒为零的地方仍然提供梯度。正是它让
   全库训练在 44k 与 205k 两个规模上都能跑起来（§3.4）。
4. **一套方法、三个任务、三套意图集**，其中一个任务的意图不是我们设计的人工标注，而且根本没有用户可建模（§3.5）。
5. **关于训练后策略究竟学到了什么的两个发现：** 增益集中在被单次检索结构性稀释的意图上（§6.1）；RL 获得了提示达不到的行为，
   包括"在改写有害处就不改写"这个决策（§6.2、§6.4）。

**为什么是三个任务而不是三个数据集。** 三者的差别在于"意图是什么"以及"策略被给到什么"，而不只是在哪个库里检索：

| | **任务 1：新闻推荐** | **任务 2：序列商品推荐** | **任务 3：商品搜索** |
|---|---|---|---|
| 数据集 | MIND | Amazon Beauty | Amazon ESCI |
| 意图挂在 | 某一时刻的用户 | 某一时刻的用户 | **一条 query** |
| 意图来源 | 我们的规则挖掘 | 我们的规则挖掘 | **人工标注** |
| 策略输入 | 历史 + session + context | 历史 + session + context | **只有搜索词** |
| 检索范围 | ~23 条候选池 | 全库 44k | 全库 205k |
| 目标 | 一条被点击的文章 | 一次下一购买 | **每意图多个被标注商品** |

任务 1 和任务 2 检验的是分解能否服务一个*用户*的共存意图；任务 3 把用户完全去掉，检验分解能否服务潜藏在一条*query*里的共存意图，
且是在别人定义的意图之下。最后这点回答了针对前两个任务最尖锐的质疑：在 MIND 与 Amazon Beauty 上意图是我们用自己的规则*挖出来*的，
所以分解之所以有效，理论上可能仅仅因为这个划分是我们发明的；而在 ESCI 上，三个意图是 Amazon 自己对"搜索词与商品之间关系"的人工
标注（Exact、Substitute、Complement）。

* * *

## 2. 相关工作

最接近的一条线，也就是**从用户历史生成检索 query**，已快速成熟，但仍锁死在单条 query、单次检索。用生成文本（或学到的向量）服务用户兴趣的
工作分为四条线：

* **第 1 条线，Prompting（不训练）：** 提示 LLM 生成画像/query，如
  [LLM-REC](https://arxiv.org/abs/2307.15780)（2023，扩展物品描述）、
  [ONCE](https://arxiv.org/abs/2305.06566)（2023，把历史总结成画像）。
    * *不足*：模型本身从不学习，只是照提示走，质量看运气，也从不朝"这是否真的推得好"去调。**我们直接测量了这条线**，用一个强
      零样本基线（Claude Sonnet-4.6），发现它在新闻上有竞争力，但在电商上被击败（§5）。
* **第 2 条线，SFT（监督微调）：** 如 [GenUP](https://arxiv.org/abs/2410.20643)（2024，生成 NL 画像再微调做 POI 推荐）。
    * *不足*：SFT 只能模仿标签，得不到"结果是否真的检索得好"的信号，无法超越标签。
* **第 3 条线，RL / 偏好对齐（用"推得好不好"当反馈来训练），我们在这里：**
    * [GPT4Rec](https://arxiv.org/abs/2304.03879)（2023）开创"生成 query 再检索"；
      [GLoSS](https://arxiv.org/abs/2506.01910)（2025）把检索器升级为稠密语义检索。
    * [Rec-R1](https://arxiv.org/abs/2503.24289)（2025）用检索命中率作 reward，在 RL 循环里训练生成器。它生成**单条** query，
      瞄准预测下一个物品。在它与我们重合的两个任务上，我们都直接对比它报告的数字：Amazon Beauty NDCG@10（§5.2）与
      ESCI NDCG@100（§5.3）。
    * [LangPTune](https://arxiv.org/abs/2410.18870)（2024）/ [LettinGo](https://arxiv.org/abs/2506.18309)（2025）也用 RL/DPO
      训练，但生成的是用户**画像**，用推荐质量打分。
    * *不足*：无论输出 query 还是画像，都只产出**一个**，瞄准**一个**目标。
* **第 4 条线，多兴趣（学到的向量，非生成文本）：** 如 [kNN-Embed](https://arxiv.org/abs/2205.06205)（2022）或
  [GPR4DUR](https://arxiv.org/abs/2310.20091)（NeurIPS 2024）。
    * *不足*：表示是隐式、不可解释的，且只捕捉用户已展现的口味。即便"不确定性驱动的探索"也只在**已知**兴趣内探测，产不出真正
      超出历史的意图。

**共同盲点：** 四条线里，每个工作都只产出单个 query/画像（或从历史聚类出的向量），服务单个目标。即便产出多个、或追求"多样性"，
也只是把同一次检索的表示描述得更全；**没有一个能用并行、独立的检索去同时服务用户此刻持有的不同意图。**

**相对最接近的公开数字的定位。** 我们表里出现两个外部参考点：**Rec-R1**（单目标 RL，Amazon Beauty NDCG@10 ≈ 0.034，ESCI NDCG@100 ≈ 0.316）与
**PNR-LLM**（新闻的分层 LLM 提示，MIND NDCG@10 = 0.4349）。二者都不做意图分解，都处于同一"生成后检索"范式，因此界定了、
但并未涵盖我们的贡献。

* * *

## 3. Intent-Q

### 3.1 问题设定与记号

一次请求带有**上下文** `c`。在两个推荐任务上，`c` 是某一时刻的用户（长期历史、当前 session、以及时变外部信号）；在搜索任务上，
`c` 就是一条搜索词。任务同时固定一个**意图集** `I = {i_1, ..., i_m}` 和一个含 `N` 个物品的库 `X`。一个冻结的文本编码器 `E`
同时编码 query 与物品。

常规做法产出一条 query `q = π(c)`，按 `sim(E(q), E(x))` 对 `X` 排一次序，返回 top-K。**Intent-Q 则产出 `m` 条 query**，
`q_j = π(c, i_j)`，每意图一条，各自对 `X` 独立排序，并用**它自己的**目标集合 `Y_j ⊆ X` 评测意图 `i_j`。两种做法用的是同一个
冻结 `E`，且返回同样的总结果预算，因此比较是在对服务系统同等成本的条件下进行的。

这个设定里有两条结构性性质在后文很关键。第一，各意图的**体量**不同：在每个任务上都有一个意图（延续既有偏好，或 Exact 匹配）
占据远多于其他意图的标注目标，这正是单次坍缩的相似度会被它拉走的原因。第二，某个意图的 `Y_j` 里包含着对其他意图而言是**负样本**
的物品，因此各意图的目标之间是真的在竞争，而不是彼此增强。

### 3.2 意图分解

一个 prompt 接口，一个 ≤4B 策略，为每个意图生成一条独立检索 query，因而单个策略产出全部意图的 query。同一接口以输入字段承载
上下文：

```
[PROFILE]    长期历史（最多 100 条）           ← 每用户
[SESSION]    本 session 的近期行为             ← 每用户（消歧读取此项）
[CONTEXT]    外部、时变信号                     ← 每时刻（预计算、共享：trending / burst）
[INTENT]     要服务的意图                       ← 每个意图一条独立 query
   ↓  一个策略 → 每意图一条自然语言检索 query
   ↓  冻结稠密检索器按 query 排序候选
```

意图集合是**任务的参数、不是方法的参数**：新闻推荐用四个，商品推荐用（另一组）四个，商品搜索用三个（人工标注的）；架构不变。
哪些输入字段被填充同样按任务而变：商品搜索没有用户、没有 session、没有历史，因此只填 `[INTENT]` 和搜索词本身，方法在这种情形下
优雅退化。同一个接口能覆盖这三个任务，本身就是这套设计主张的一部分。

我们用**分意图生成**：每意图一次前向，独立采样、独立回报。把 `m` 条 query 在一次前向里联合自回归生成是自然的替代方案，也是我们
唯一还没做消融的设计选择（§8）。

### 3.3 策略与训练

* **模型。** 策略：**Qwen3-4B-Instruct**。检索器：**Qwen3-Embedding-4B**，全程**冻结**。大的冻结 embedder 给出更强、固定的排序
  基座；而冻结它使信用分配保持干净：只有 query 被训练，所以任何增益都归因于生成的文本，而不是一个共同适配过的编码器。
* **目标。** GRPO 直接优化检索质量（跟随 Rec-R1），**不用 reward model、不用人工偏好标签**，只用 §3.4 的规则式 reward。
* **为何用 RL 而不是 SFT。** 这里的监督是间接的。我们想优化生成的 query，但唯一可观测的信号是用户在*物品*上的行为，中间还隔着
  一个检索器，因此不存在可以模仿的目标 query。RL 用检索结果当 reward，正是在冻结检索器之上完成这份信用分配。
* **rollout 结构。** 每条训练样本是一个 `(上下文, 意图)` 对，因此一个 batch 的上下文会展开成 `m` 个独立回报的 rollout 组。
  正是这一点让单个策略在没有分意图输出头的情况下服务异质意图。

### 3.4 global-rank reward

对于在 `N` 个已打分物品的池子中排在第 `r` 位的单一目标：

```
global_rank = 1 − (r − 1) / (N − 1)
```

这是目标击败池中多大比例的物品：排第 1 时为 1.0，排最后时为 0.0，**中间处处连续**。不同于 NDCG@k（任何 `r > k` 时都为 0），
global-rank 项即使目标远在 cutoff 之外也持续把它往上推。正是这个"往上挪"的梯度让 44k 全库冷启动可训练，并替代了早期版本里噪声大的
pairwise-semantic 项。完整 reward：

* **MIND**（≈23 候选池）：`reward = 0.6·NDCG@10 + 0.4·global_rank + 0.01·format`
* **Amazon Beauty**（44k 全库）：`reward = 0.6·NDCG@500 + 0.4·global_rank + 0.02·format`
* **ESCI**（205,594 全库）：`reward = 0.6·NDCG@500 + 0.4·global_rank + 0.02·format`

![reward 随目标排名的变化（ESCI）](figures/reward_vs_rank.png)

*ESCI 205,594 商品全库上 reward 随目标排名的变化（单正样本；已省略 format 项）。cutoff 之后纯 NDCG@500 恒为 0，
排在第 501 位的 rollout 与排在第 38,114 位的得分完全一样，梯度在**全库 99.8% 的范围内消失**。我们的 reward 在 cutoff
处只掉 `0.067`，之后仍连续下降（rank 501 的 `0.399` → rank 100,000 的 `0.205`）。由
`scripts/plot_reward_vs_rank.py --all` 绘制，同时输出 Beauty 版本与 CSV 表格视图；下面的数字即读自该表。*

具体数值（ESCI）：rank 1 → `1.000`，rank 10 → `0.573`，rank 100 → `0.490`，rank 500 → `0.466`，rank 501 →
`0.399`，rank 10,000 → `0.381`，rank 100,000 → `0.205`。同一组系数在 Beauty 的 44k 库上给出同样的 `0.067` 断崖，
但尾部衰减更早（rank 20,000 处为 `0.218`，ESCI 此处还有 `0.361`）—— 这正是该项**跨规模稳健**而非逐库调参的含义。
注意这条曲线是单正样本的理想化情形；ESCI 每行是多正样本，因此 `1.000` 在 ESCI 上不可达。

ESCI 上有两处不同。第一，MIND 与 Beauty 每行只有**一个** leave-one-out 目标，而 ESCI 每行对其意图带有**多个**人工标注的正样本
（每 query 约 11.4 个 Exact、约 2.9 个 Complement），所以 NDCG 按**多正样本**计算：用该行正样本数对应的 ideal DCG 归一化，
global-rank 项在正样本上取平均。第二，也是承重的一条：意图 *i* 的正样本**只有**人工标注为关系 *i* 的商品，**同一 query** 在
另外两种关系下的商品仍留在库里当**hard negative**。没有这一条，一个漂移去描述精确匹配品的 Complement 描述照样能排得很好，
三个意图就会全部塌成"检索 Exact 商品"。

### 3.5 在三个任务上实例化意图集

在两个推荐任务上，意图从行为日志**按规则**构造，因此同一方法在每个任务上实例化出一套任务适配的意图集；在搜索任务上则改为直接读取
**人工标签**。对两套挖掘出来的意图集，统一原则是：一个**外部/内部信号**（全局热点、实体爆发、品类转移、session 新方向）提出一*组*
候选，**用户信号**（历史 + 当前 session）消歧出这个具体读者/买家此刻押*哪一个*。

挖掘出来的意图不是稀有边角情形。在严格无未来泄漏下挖掘真实点击，每个意图都远超训练所需：

|真实目标实例数	|Personalized	|Exploratory	|Trending	|Zeitgeist	|
|---	|---	|---	|---	|---	|
|**MIND**（新闻）	|130,962	|73,734	|118,903	|42,415	|
|**Amazon Beauty**（电商）	|117,083	|n/a	|112,411	|n/a（无对应）	|

意图种类随领域变化：新闻有一个 Zeitgeist 意图，而电商没有对应物；在 Amazon 上，通用的 *Exploratory* 意图对商品而言偏弱且语义
定义不清，因此被替换为两个经数据验证、带独立信号的电商原生意图：**Complementary**（近期购买的品类转移 lift ≈ 5×）与
**Brand-loyalty**（品牌复现 ≈ 10%）。把其中任何一个揉进同一次检索，都会丢弃真实、独立存在的需求。

#### 任务 1：新闻推荐（MIND），4 意图

| 意图 | 定义（打标签规则） | 检索目标 |
|---|---|---|
| **Personalized** | 目标 **sub-category** ∈ 用户历史高频子类（≥3 次）| 延续用户反复消费的细粒度子话题 |
| **Exploratory** | 目标 category ∉ 历史 top-5，且 ∈ 当前 session 类别 | session 转向的**新方向** |
| **Trending** | 目标在近 1 小时全局点击 top-5% 热池 | 全局热点中**该读者会点的** |
| **Zeitgeist** | 目标是 <24h 新新闻，且实体在前 6h 爆发 ≥3× | 爆发事件中**该读者会点的** |

*设计说明：* Personalized 按 **sub-category** 而非 category 粒度定义。这把候选池同类竞争从 **8.9 → 2.8** 条降下来，正是这一点
使该意图成为定义良好的检索目标，而非同类物品间的掷硬币。历史上下文为 100 条。

#### 任务 2：序列商品推荐（Amazon Beauty），4 意图

| 意图 | 定义 | 检索目标 |
|---|---|---|
| **Personalized** | 目标细品类 ∈ 用户历史高频品类 | 延续长期重复兴趣 |
| **Complementary** | 目标细品类由最近购买按转移矩阵强预测（≥2× lift）| 最近购买带出的**互补/序列后继品**（常跨品类）|
| **Trending** | 目标细品类在近 7 天热销 top | 近期热销中该用户会买的 |
| **Brand-loyalty** | 目标品牌 ∈ 用户历史品牌 | 用户信任品牌的下一款（常是该品牌新品类）|

*设计说明：* 这里用 **Complementary** 与 **Brand-loyalty** 取代一个通用的 Exploratory 意图，两者都是电商原生、都经数据验证
（品类转移 ≈ 5× lift；品牌复现 ≈ 10%）。这最清楚地表明框架能*发现领域特有意图*，而非强加一套固定分类法。

#### 任务 3：商品搜索（Amazon ESCI），3 个意图，而且不是我们定的

**为什么这是第三个任务、而不是第三个商品库。** 上面两个任务服务的是*用户*的意图，且意图由*我们自己*的规则挖出。这两点各自都招来
质疑：分解之所以有效可能只因为划分是我们发明的；以及整套做法预设了必须有一份用户历史可读。任务 3 把这两点都去掉。
ESCI（Amazon Shopping Queries，US split）自带**买家搜索词与商品之间关系的人工标注**，我们把这些标签原样当作意图集；而且它根本没有
用户，所以意图挂在一条 **query** 上。Beauty 上的旗舰发现（跨品类后继品）在这里以 `Complement` 的形式重现，而这次是在人工定义的
ground truth 之下、且完全不做用户建模。

| 意图 | 定义（**人工标注**，非我们的规则）| 检索目标 |
|---|---|---|
| **Exact** | 商品满足 query 中的每一项规格 | 完全符合规格的直接匹配品 |
| **Substitute** | 不满足全部规格，但是功能上的替代品 | 服务同一目的的另一品牌／尺寸／型号 |
| **Complement** | 完全不满足 query，但与精确匹配品搭配使用 | 配件、耗材、零件或配套商品 |

ESCI 的第四个标签 `Irrelevant` **不**作为意图；那些商品留在库里当负样本。

有三条性质使这真的是一个多意图设定，而非三个独立任务：

1. **这些关系在同一条 query 上共存。** 我们只保留**同时带三种关系**的 query（10,201 条：7,479 train / 2,723 test），因此三个意图
   是在**完全相同的 query 上**训练和评测的。这样分意图比较就不会被"每个意图恰好出现在哪些 query 上"所混淆。
2. **它们的体量严重不均衡**（每 query 约 11.4 条 Exact 判定 vs 约 2.9 条 Complement）。单条混合 query 会被结构性地拉向嵌入空间的
   Exact 区域，从而稀释 Complement。这正是我们的论点，而在这里它可以对着人工标签受检验。
3. **输入极度欠定，而这恰是要点。** ESCI 没有用户、没有 session、没有历史；唯一的上下文就是那条平均 **3.5 词**的 query 字符串。
   这种欠定性*本身*就是多意图共存的原因：一条三词的 query 确实同时容许一个精确匹配品、一个替代品和一个配套商品。

*输入。* **只有搜索词。** 我们有意不展示被标注的候选池：在 MIND 上我们是候选感知的，因为 MIND 的 impression 本身就自带候选列表；
但在 ESCI 上被标注的池子*就是*标签集合，展示它等于把正样本直接交给模型。因此 ESCI 走 Amazon Beauty 那种方式，在 205,594 个商品上
做全库生成式检索。每个意图的 system prompt 定义自己的关系，并明确禁止塌向相邻关系：Complement 的 prompt 禁止描述被查询商品或
其替代品，Substitute 的 prompt 禁止描述配件（`src/esci_multi_intent_prompt.py`）。

* * *

## 4. 实验设定

每个任务都沿用其自身文献里的标准检索口径，因此结果可以与该设定下的已有工作对比，而不是与一个我们自选的口径对比。

* **任务 1：新闻推荐（MIND），主。** 标准新闻推荐 benchmark。**候选池**检索（每 impression ~23 候选），因为在新闻日志上全库召回被曝光偏差
  主导（从未展示的物品都算 miss，把绝对召回压塌）。报告两种评测口径：**per-intent**（每个 (impression, intent) 行只对该意图自己的
  目标打分）与 **official/A2**（所有点击并集为目标、全 impression 池、4-query max-pool）；后者是单 vs 多对等比较的口径。
* **任务 2：序列商品推荐（Amazon Beauty），次。** 本条线的标准 benchmark（GPT4Rec/GLoSS/Rec-R1），便于直接对比。**全库**检索，
  从 ~44k 商品里 leave-one-out，对齐领域标准，结果与 Rec-R1 可直接比。
* **任务 3：商品搜索（Amazon ESCI），人工标注意图。** 在 **205,594** 个商品上做**全库**检索，对该意图的人工标注正样本打分，
  其他关系的商品作负样本。与任务 1、2 不同，这里每行对一个意图有**多个**正样本、而非一个留出目标，而且没有用户可供条件化。
  评测为 400 条测试 query × 3 意图，greedy 解码，NDCG@{10,50,100,500} 与 Recall@k。因为意图是第三方标签，这个任务检验的是意图
  *构造*这件事本身，而不是我们的意图构造。

两个全库任务的训练规模对齐：ESCI 跑 **400 个 GRPO step × 48 条 rollout**（16 query × 3 意图），8×A100，共 5 小时 09 分，
51.6 秒/step。

**Baseline**（都用*同一冻结检索器*，且都返回同样的最终 top-K，因此在同等结果预算下比较）：

* **Concat-ctx**：不用 LLM，直接把输入上下文 embed 当 query。不生成的地板。
* **Raw 搜索词**（*仅任务 3*）：不用 LLM，直接 embed 买家自己的搜索字符串。商品搜索是唯一一个输入本身就已经是一条合理 query 的
  任务，因此这个地板比别处的 Concat-ctx **强得多**，在 Exact 上甚至接近我们能达到的上限。正因如此它被单列，不与 Concat-ctx 混为一谈。
* **Base（零样本）**：基座 Qwen3-4B，不训练。隔离*训练*相对*分解*的价值。
* **Base 单 query**：基座 Qwen3-4B，把所有意图揉进一条 query（不分解）。隔离*分解*本身。
* **训练后单 query**：与 ours 同一套 GRPO 配方，但为所有意图只生成一条 query；它与多意图策略对比，才是隔离*分解*与*训练*的那个
  比较（§6.1）。与 ours 在 batch size、优化步数**以及 query 集合**上都对齐：多意图 run 把每条 query 的三个槽位用于三条分意图描述，
  消融则把它们用于同一条混合描述的三次 rollout。
* **Sonnet（零样本）**：Claude Sonnet-4.6，强提示（第 1 条线）参考。
* **外部**：Rec-R1（Amazon Beauty NDCG@10、ESCI NDCG@100）与 PNR-LLM（MIND），论文报告值。ESCI 这处是我们唯一引用 @100 的
  地方，因为那是 Rec-R1 公布的截断；我们不为自己其他的 ESCI baseline 重跑 @100。
* **Ours**：RL 训练的多意图策略（MIND 主模型 = v7）。

*训练后单 query 消融的状态。* 现已在三个任务上全部完成；两个商品任务的 run 被串行安排在同一组 8 张卡上，在本报告初稿之后跑完。
有一条注意事项要带进 §6.1：在 Amazon Beauty 上那个策略**在训练后期崩塌了**。它的验证分在 step 230 至 240 达到峰值（`0.2825`），
随后到 step 400 退化到 `0.0252`，同期梯度范数从约 70 涨到 528、response 长度撞满 384 token 预算、format reward 从 `0.977`
掉到 `0.109`；step 400 的策略输出的是退化的重复串，得分 `0.0000`。因此我们按其**验证最优步（240）**来读这一支，这个选择对基线
是有利的，并且我们如实报告崩塌本身，而不是拿最终 checkpoint 充数。ESCI 与 MIND 都稳定训练到 step 400。

* * *

## 5. 主结果

### 5.1 任务 1：新闻推荐，MIND（per-intent 评测，NDCG@10）

| 模型 | Personalized | Exploratory | Trending | Zeitgeist | **MACRO** | 自然加权 |
|---|---|---|---|---|---|---|
| Concat-ctx（不生成）| 0.360 | 0.295 | 0.412 | 0.333 | 0.350 | n/a |
| Base 单 query † | 0.379 | 0.319 | 0.434 | 0.396 | 0.382 | 0.406 |
| 训练后单 query（GRPO，同配方，step 400）† | 0.433 | 0.317 | 0.462 | 0.425 | 0.409 | 0.438 |
| Base（分意图，零样本）| 0.422 | 0.347 | 0.459 | 0.378 | 0.401 | 0.430 |
| **Ours (v7)** | 0.404 | 0.417 | 0.486 | 0.443 | **0.438** | **0.455** |
| Sonnet（零样本）| 0.409 | 0.467 | 0.490 | 0.476 | **0.460** | 0.467 |
| PNR-LLM（外部，分层 LLM 提示）| n/a | n/a | n/a | n/a | n/a | 0.4349 |

† 本表**所有行现在都在同一口径下评测**——同一份每意图 512 条的平衡采样（seed 42）、同一份分意图 ground truth、同一个
`strict` 解析器——因此六列可以直接相减。单 query 两行每条 impression 只产出**一条** query，我们按 `impression_id` 关联，
把这条 query 分别拿去**每个意图各自的**目标与候选池上打分（四个意图覆盖率均为 1.000；2,048 条采样行背后是 1,951 条
唯一 impression）。这替换了此前 2000 条 impression / 并集目标的数字（`0.387`、`0.397`），那组数字与本表不可比。
来源：`mind_single_query_perintent_base.md`、`mind_single_query_perintent_trained.md`，
由 `scripts/eval_mind_single_query_per_intent.py` 产出。

* **阶梯：** concat `0.350` < base `0.401` < ours `0.438` < Sonnet `0.460`。生成 query 远超不生成地板（+0.09）；训练超同模型
  基座（+0.037）。
* **在已经训练充分的混合策略之上，分解仍值 `+0.029` MACRO**（`0.409 → 0.438`），现在可以直接从本表读出：训练后单 query
  vs 训练后多意图，同配方、同 reward、同口径。§6.1 在自己那份 600 条 impression 样本上独立给出 `+0.034`，两者一致。
* **单 query 臂训得动，只是一次覆盖不了两个意图。** GRPO 把它从 `0.382` 拉到 `0.409`（+0.027），而且在*主导*意图上
  它最终**超过**了分解策略（Personalized `0.433 vs 0.404`）——它那条混合 query 本质上就是一条不错的 Personalized query。
  它做不到的是 Exploratory：训练完全没有推动它（`0.319 → 0.317`），而分解能到 `0.417`。一条 query 只能选一条道，四条不必选。
* **增益落在哪里。** 相对分意图 base，训练对*非主导*意图帮助最大（Exploratory `0.347 → 0.417`，Zeitgeist `0.378 → 0.443`），
  而对主导意图略有*损害*（Personalized `0.422 → 0.404`）。这正是"消除稀释"该有的特征，而不是整体质量的普涨——也正好是混合
  策略的镜像。
* **版本迭代：** v5 `0.429` → v6（global-rank reward）`0.433` → **v7（sub-category + hist100）`0.438`**，自然加权首破 `0.455`。
* **一个不利结果：** Sonnet 零样本在此细粒度设定下**反超**我们（`0.460 vs 0.438`）。更细目标 + 更长历史偏向大模型；我们 4B 的 query
  偏长（56–73 词 vs 33）且疑似过度生成。（在早期 category + hist50 设定下我们 ≈ Sonnet。）

### 5.2 任务 2：序列商品推荐，Amazon Beauty（全库评测，NDCG@10 / @100）

| 模型 | Personalized | Complementary | Trending | Brand-loyalty | **MACRO N@10** | MACRO N@100 |
|---|---|---|---|---|---|---|
| Concat-ctx（不生成）| 0.017 | 0.002 | 0.004 | 0.027 | 0.012 | 0.026 |
| Base 单 query | n/a | n/a | n/a | n/a | 0.011 | 0.020 |
| 训练后单 query（GRPO，同配方，验证最优 step 240）| n/a | n/a | n/a | n/a | 0.012 | 0.019 |
| Base（分意图）| 0.025 | 0.005 | 0.009 | 0.049 | 0.022 | 0.038 |
| Sonnet（零样本）| 0.033 | 0.020 | 0.008 | 0.069 | 0.032 | 0.056 |
| _Rec-R1（外部论文）_ | n/a | n/a | n/a | n/a | _0.0338_ | n/a |
| **Ours（训练后）** | 0.032 | 0.030 | 0.015 | 0.079 | **0.039** | **0.060** |

* 绝对值低反映任务难度（44k 里定位单个目标），看相对差距。
* **Ours `0.039` ≥ Sonnet `0.032`**，且高于 Rec-R1 报告的 `0.0338`：在这个任务上，小的训练后策略同时领先强提示参考与最接近的
  单 query RL 系统。
* **差距的来源是 Complementary：** base `0.005 → ours 0.030`（6×），也是唯一一个我们完胜 Sonnet（`0.020`）的意图。分析见 §6.2。
* **Brand-loyalty 是绝对值最强的意图（`0.079`）**：框架发现了这个数据集上信号最强的领域特有意图。

### 5.3 任务 3：商品搜索，Amazon ESCI（人工标注意图上的全库评测，NDCG@10）

400 条测试 query × 3 意图，全 205,594 商品库，greedy 解码。分意图 NDCG 是在**该意图的人工标注正样本**上的二值相关性，
其他关系的商品作负样本。

| 模型 | Exact | Substitute | Complement | **MACRO** |
|---|---|---|---|---|
| Raw 搜索词（不生成）| 0.5272 | 0.1463 | 0.0859 | 0.2531 |
| Base，每意图一条 query（零样本）| 0.3978 | 0.1224 | 0.0965 | 0.2056 |
| Base，一条混合 query（零样本）| 0.3799 | 0.1279 | 0.0520 | 0.1866 |
| 训练后单 query（GRPO，同配方）| 0.4757 | 0.1333 | 0.0781 | 0.2290 |
| **Ours（训练后，分意图）** | **0.5287** | **0.1455** | **0.1188** | **0.2644** |

训练后的策略在 macro 与 Complement 上都是最好的一档，但这个结果的**形状**比 macro 数字更重要，而且它不是我们预期的形状：

| 意图 | Raw 搜索词 | Ours | Δ |
|---|---|---|---|
| Exact | 0.5272 | 0.5287 | +0.0015（平手）|
| Substitute | 0.1463 | 0.1455 | −0.0008（平手）|
| Complement | 0.0859 | **0.1188** | **+0.0329（+38%）** |

* **全部增益来自 Complement；Exact 与 Substitute 是平手。** 我们把这点明说，因为 macro 的领先幅度（相对 raw 搜索词 +0.011）
  完全由一个意图撑起，审稿人有理由把另外两列读成平局。ESCI **不是**一场全面胜出。
* **那个强地板就是 raw 搜索词，而它强是有原因的。** 在 Exact 上买家自己的三个词已经接近最优（median best rank 为 1），几乎没有
  空间可涨；零样本的分意图改写反而在那里*毁掉* 0.13 NDCG（`0.5272 → 0.3978`）。训练后的策略把这些全部拿回来。它是怎么做到的，
  分析在 §6.2 与 §6.4。
* **Substitute 打平的原因与 Exact 不同，而且这是单条 query 串碰不到的天花板。** Exact 打平是因为它的天花板**高**且已经达到；
  Substitute 打平在一个**低**值上，是因为这个指标要求的东西单条 bi-encoder query 表达不出来：把 Substitute 排在 Exact 之上。
  一份只跑检索器、不涉及任何生成的诊断（`esci_substitute_ceiling.md`）量化了这些 query 在嵌入空间里的排布：

  | 在检索器自身排序上的测量 | 数值 |
  |---|---|
  | Exact 正样本 / Substitute 正样本的中位排名 | 17 / 46 |
  | 最好的 Exact 排在最好的 Substitute 之前的 query 占比 | 0.84 |
  | 压在**第一个** Substitute 之上的 Exact 正样本数（均值）| 5.3 |
  | 被标注过的 top-10 中是 Exact 的比例 | 0.77 |
  | 每 query 正样本数：Exact / Substitute / Complement | 11.9 / 7.0 / 2.8 |

  "像 X 但不是 X"是一个**集合级**约束 —— 它是靠"被另一个结果集合排除"来定义的 —— 单个 query 向量无从表达。任何近得足以召回好
  替代品的串，离那约 12 个精确匹配品只会更近，而后者数量更多、也离 query 更近。所以 Substitute 的分数是被**检索器的几何结构**
  从上方限制住的，不是被策略的写 query 能力限制住的：训练后策略、零样本策略和 raw 搜索词三者相互都在 `0.024` 之内
  （`0.1455` / `0.1224` / `0.1463`）。要抬起这一列需要单条 query 串之外的机制 —— 集合感知或多样化检索，或显式降权该 query 自己的
  精确匹配品 —— 我们把它列入下半程工作，而不是当成调参问题。这条边界之所以看得见，正是因为这个任务的意图是外部定义的。
* **同样的 RL 用在一条混合 query 上只到 `0.2290`，低于 raw 搜索词。** 那个策略拿到同样的 reward、同样的 400 步、同样的 query
  集合；它相对自己零样本的混合基座有提升（`0.1866 → 0.2290`），但仍比分意图策略低 `0.035`，也低于"什么都不写"。它还一直在写
  70 词的 query，而分意图策略收敛到了 4 / 5 / 34 词（§6.4）：当只有一次检索要服务三种关系时，它负担不起那个能把 Exact 拿回来的
  照抄行为。

**在 NDCG@100 上与 Rec-R1 的对比。** Rec-R1 在 ESCI 商品搜索上报告的是 **NDCG@100 ≈ 0.3158**，所以我们在同一个截断上也报告
自己的 @100。我们的评测本来就同时算 NDCG@{10,50,100,500}，因此这是同一次运行的读数，不是另做一次实验：

| 模型 | Exact | Substitute | Complement | **MACRO** |
|---|---|---|---|---|
| _Rec-R1（外部论文，单条 query，无意图分解）_ | n/a | n/a | n/a | _≈0.3158_ |
| **Ours（训练后，分意图）** | **0.6427** | **0.3038** | **0.2156** | **0.3874** |

我们在三种人工标注关系上的 macro 是 **0.3874**，比 Rec-R1 报告的数字高约 **+0.072**，仅 Exact 一列就是 `0.6427`。有两点必须说清楚：
Rec-R1 优化并评测的是**一条** query 对"整体相关性"的效果，而不是逐关系的效果；它的 query 子集与候选池也是它自己的，所以这是一个指示性
参考点，而不是协议完全一致的正面对比。我们只在这个外部对比里报 @100；**@10 仍然是我们自己表格里所有 baseline 的主截断**。

**任务 3 能支撑的表述，保守地讲：***在我们没有参与设计的人工标注意图上，意图分解 + RL 在 Complement 上取得大幅提升、且在 Exact 与
Substitute 上没有代价；模型还学会了逐意图判断该不该改写 query。*

* * *

## 6. 消融与分析

### 6.1 分解是必要的吗

三个任务现在都有了训练对齐条件下的这个比较。下表每一行的两支都用同一 reward、同样步数、同一 query 集合训练，只改变检索的条数：

| 任务 | 训练后单 query | 训练后分意图（ours）| Δ | 另附：未训练基座一对 |
|---|---|---|---|---|
| **1. MIND**（NDCG@10，600 条共享 impression，并集目标）| 0.388 | **0.422** | **+0.034** | n/a |
| **1. MIND**（MACRO NDCG@10，每意图 512 条的分意图口径）| 0.409 | **0.438** | **+0.029** | 0.382 vs 0.401 |
| **2. Amazon Beauty**（MACRO NDCG@10）| 0.012 | **0.039** | **+0.027（3.3×）** | 0.011 vs 0.022 |
| **3. ESCI**（MACRO NDCG@10）| 0.229 | **0.264** | **+0.035** | 0.187 vs 0.206 |

* **在 MIND 上**两个策略在完全相同的 impression 上、用完全相同的 reward 接受完全相同的 RL，多意图策略领先 `+0.034` NDCG@10、
  `+0.037` AUC（`mind_h1_trained_single_vs_v7.md`）；换到 §5.1 的分意图口径下重测，同一差距是 `+0.029` MACRO，所以它不是某一
  种口径的产物。这个差距不是"再多训一点就能补上"的，但原因比"单 query 策略原地不动"更精确——它确实训得动（MACRO
  `0.382 → 0.409`，+0.027），而且在主导意图上还**反超**了分解策略（Personalized `0.433 vs 0.404`）。它做不到的是照顾第二个
  意图：Exploratory 是 `0.319 → 0.317`，训练完全没有推动，而四条 query 能到 `0.417`。更多梯度只会让那条混合 query 变成一条
  *更好的 Personalized query*，而不是一条更宽的 query。
* **在 Amazon Beauty 上分解更重要，而不是更不重要。** 单条 query 生成落在 `0.012`（验证最优步；未训练是 `0.011`），与不生成的
  concat 地板持平，也就是说在这个任务上写一条混合 query 完全不值，训不训都一样。分意图生成把未训练基座翻倍到 `0.022`，训练后到
  `0.039`。这是这条结果最尖锐的形式：在这里生成的全部价值都取决于是否把它分解开。那一支在 step 240 之后还**崩塌**了（§4），
  这本身也有信息量：一次检索却要对着四个异质意图打分，给出的 reward 信号是策略守不住的。
* **在 ESCI 上同一模式在人工定义的意图下重现**，而且恰好集中在理论预测的位置。训练后 macro 是 `0.264` vs `0.229`；在未训练基座
  那一对上，Complement 是 `0.0965` vs `0.0520`，约 1.9 倍，因为混合 query 会被嵌入空间里体量占优的 Exact 区域拉走。稀释在不是
  我们创造的标签上是可测量的。另外值得注意：训练后的混合策略（`0.229`）达不到不生成的 raw 搜索词（`0.253`），而分意图策略达到了。
* **跨任务看增益落点。** 三个情形下都是非主导意图涨得最多，主导意图涨得最少甚至略微回退（MIND 的 Personalized 训练后
  `0.422 → 0.404`；ESCI 的 Exact 是平手）。分解不是普遍的质量增强，它具体地是在消除稀释。MIND 的单 vs 多分意图列把这笔
  交换写得很清楚：混合策略赢下 Personalized（`0.433 vs 0.404`），却在 Exploratory 上输掉 `0.100`。分解是用主导意图上的一点
  代价，换回其余所有意图。
* **诚实的缺口。** Beauty 的单 query 一支是按验证最优步来读的，而不是 step 400，因为 step 400 的策略已经退化。这个选择对基线
  有利，所以报出来的 `+0.027` 是该任务上的一个下界；但这确实意味着 Beauty 的两支不是在相同优化步数下比较的。

### 6.2 RL 相对提示多买到了什么

把我们训练后的策略同时与*同一个*基座的零样本、以及一个大得多的零样本模型比较，能把"提示脚手架好"与"策略真的学到了东西"分开。
答案按意图不同，而且是两种可区分的形态。

**（a）基座推不出的行为转移（任务 2）。** Complementary 从 base `0.005` 到 ours `0.030`，6 倍提升，并且**超过 Sonnet 零样本**
（`0.020`），而参数量小了大约两个数量级。Complementary 天生跨品类：从"粉底液"的表层语义里推不出"定妆散粉"。零样本模型缺乏学到的
转移结构，只能退回同品类的更多同类。这是"训练得到的能力无法靠提示达到"最清楚的一例。

**（b）知道何时*不要*动手（任务 3）。** 在 ESCI 上学到的行为与扩写正好相反。平均生成长度从零样本的 47 词收敛到
**4 / 5 / 34** 词（Exact / Substitute / Complement）。在 Exact 与 Substitute 上策略近乎原样复制买家的 query，把零样本改写丢掉的
那整个 0.13 NDCG 拿了回来；在 Complement 上它展开成对一个真正不同的商品的描述，而那正是唯一一个它超过 raw 搜索词的意图（+38%）。
**reward 里没有任何长度项**，所以这份克制是学出来的，不是设计出来的。

合起来说，RL 买到的不是泛泛的"更好的 query"，而是**对改写这个动作的逐意图策略选择，包括"不动"这个动作**。

**（c）提示仍然赢的地方（任务 1）。** 在细粒度设定的 MIND 上，Sonnet 零样本 `0.460` 略胜我们的 `0.438`。因此"学到能力"的优势是
领域相关的：在意图最难从表层文本推断处最强（互补购买），在任务退化为"在近乎相同的候选之间做细粒度语义判别"处最弱，而后者奖励的是
模型的原始容量。§6.4 论证其机制更多是我们自己的啰嗦，而不只是容量。

### 6.3 reward：global-rank 对比截断 NDCG

reward 设计是全库训练能跑起来的原因，而证据分两种，一强一弱。我们把它们分开讲。

**强的一面：两个项在收敛时干净地分开了，正如设计预期。** 在 ESCI 上，最终验证 reward 为 `0.666`，分解为检索（NDCG）项 `0.415`
与 global-rank 项 `0.992`。global-rank 饱和而检索项未饱和，是"正样本在 20 万库里被抬得很高、*但没有*进入 top-10"的典型特征，
且与测试召回曲线直接吻合（Complement R@500 `0.771` vs R@10 `0.181`）。在那个区间里，截断的 NDCG@10 对多数 rollout 恒为零、
完全不提供梯度，而 global-rank 仍能区分第 300 名与第 30,000 名。训练 reward 从 `0.656` 升到 `0.700`（step 41 → 361），
三个意图的 parse rate 都达到 `1.00`。

**弱的一面："纯 NDCG 训不动"是 run 历史里的观察，不是一次配平的消融。** 早期 Amazon Beauty 在只用截断 NDCG 的 reward 下是平的，
而加入 global-rank 项正是把分意图 Beauty 从 base `0.022` 带到 `0.039` 的那一步；但那些 run 之间的差异不止 reward 一项，我们
还没有在其他条件全部固定的情况下做一次对照 A/B。因此我们把这个项报告为**在现有证据下已采用且承重**，并把受控 reward 消融列入
下半程工作（§8 第 7 条），而不是现在就把它当成已验证的结论。

规模核对：这个项已在两个规模差异很大的库上使用，44k（Beauty）与 205,594（ESCI），系数相同。

### 6.4 Query 行为：长度、照抄与展开

Query 长度是我们手上信息量最大的侧信道，而它指向的是一个 reward 设计问题，而非模型容量问题。

| 策略 | 训练中的长度行为 | 结果 |
|---|---|---|
| MIND 单 query | 71 → 98 词；部分生成撞破 384 token 预算 | 跑不完、判别力更差 |
| MIND 多意图（ours）| 56–73 词 vs Sonnet 的 33 词 | 啰嗦，且 macro 上 Sonnet 领先 |
| ESCI 单 query | 一直停在 70 词 | 无法照抄；Exact 只有 `0.476`，raw 搜索词是 `0.527` |
| ESCI 分意图（ours）| 47 → **4 / 5 / 34** 词 | Exact/Substitute 回到 raw 搜索词的上限 |
| Beauty 单 query | step 240 之后 13 → 384 token（预算撞满）| 崩塌；format reward `0.98 → 0.11` |

差别在于 reward 能不能分辨。ESCI 上 raw 搜索词对 Exact 与 Substitute 已经接近最优，多写一个 token 就会被可测量地惩罚，于是策略
学会了停手。而这个杠杆只有在检索被拆开时才存在：ESCI 的混合策略面对的是一个在三种关系上取平均的 reward，无法同时照抄又展开，
于是它停在 70 词、始终没能把 Exact 拿回来。MIND 上 reward 里没有任何东西能区分"写得多"和"写得对"，因为在一个约 23 条的候选池里，
越长的描述会不断累积对目标的弱但非零的相似度，所以内容堆砌是免费的。**当指标看得见时，长度纪律是可学的**，这把新闻的啰嗦局限
重新定位为 reward 设计问题，也直接支撑 §8 第 1 条。Beauty 的混合策略崩塌是同一个失败走到了终点：面对一个它无法满足的 reward，
那个策略一路撞进 token 预算，最后连可解析的输出都不再产生。

这项分析还带出一个测量上的注意点：MIND 训练后单 query 策略最初评出 `0.113`，那是解析器伪影而非模型失败。它约 100 词的 query
有时会跑过 384 token 预算，JSON 永远闭不上，解析器返回空串并被记为零分。评测现在同时报告 `strict`（训练自己的解析器）与
`salvaged` 两个口径；本文所有数字取保守的 `strict`。

### 6.5 定性行为

**MIND（v7，均 rank-1 命中）：**
* **[personalized]** target *[lifestyle/royals] Stella McCartney Deleted a Meghan Markle Post* →
  `"Meghan Markle earns support from Camilla ... challenges in the royal family ..."`（锁定"王室"高频子类）
* **[exploratory]** target *[news/elections-2020] Rep. Tim Ryan endorses Biden* →
  `"political confrontation between Meghan McCain and Donald Trump Jr ... a shift toward political discourse ..."`（从 session 捕捉"转向政治"）
* **[trending]** target *[news/crime] Husband arrested 37 years after wife found dead with an ax* →
  `"A man is arrested 37 years after his wife was found dead ... gone viral with 508 clicks ..."`（热点 × 犯罪兴趣）
* **[zeitgeist]** target *[music/celebrity] John Legend Is PEOPLE's Sexiest Man Alive 2019* →
  `"John Legend named PEOPLE's Sexiest Man Alive 2019 ... amid a surge of high-profile celebrity news ..."`（爆发事件 × 兴趣）

**Amazon（训练后，各意图）：**
* **[personalized]** `"Foundation Palette with high-definition formula, stainless steel spatula, professional makeup brush set, brand Graftobian or Real Techniques"`
* **[complementary]** `"Shampoos | African Pride | Moisture Miracle Aloe & Coconut Water Pre-Shampoo"`（洗护序列后继）
* **[trending]** `"Shampoos | Biolage | SmoothProof Leave-In Cream, Frizz-Controlling ..."`
* **[brand_loyalty]** `"Lotion with alpha-hydroxy acids and ceramides, for dry skin, brand AmLactin"`（锁定信任品牌）

**ESCI（训练后，同一条 query 的三个意图）。** 这直接展示了 §6.2（b）里那个学到的"改写／不改写"决策：策略在两个意图上原样照抄，
只在第三个意图上创作：

```
搜索词: "table top bandsaw for metal"
  exact:      "Table top bandsaw for metal"                  <- 原样复制 query
  substitute: "Table top bandsaw for metal"                  <- 原样复制 query
  complement: "Table Top Bandsaw for Metal - Compatible with metal cutting tasks, this
               precision-cutting blade is ... Made of high-carbon steel with a 3/8-inch
               thickness and 100-tooth cutting edge ... Fits standard 1/4-inch to 3/8-inch
               bandsaw wheels ... Brand: MetalCut Pro."      <- 写出一个配套商品

搜索词: "aqua vac 650"
  exact:      "Aqua Vac 650"
  substitute: "Aqua Vac 650"
  complement: "Aqua Vac 650 Compatible Replacement Filter Cartridge"

搜索词: "takagi propane tankless water heater"
  complement: "Takagi Propane Tankless Water Heater Companion Kit"
```

完整生成见 `reports/esci_step400_examples.md`。

#### 两个与单条 query 的对照示例

**对照 1：MIND，冲突时信任谁。** 一个长期体育读者，那一周（2019 年 11 月）还点了枪击案报道和弹劾听证会。

```
[PROFILE]  长期：NFL、NBA、足球（体育迷）
[SESSION]  本周：高中枪击案 · 弹劾听证会直播 · 退伍军人节
[真实目标点击] 枪击案的后续报道（category: news，历史中缺席）
```

|	|生成的 query（示意）	|效果	|
|---	|---	|---	|
|**单条 query**（Rec-R1 式）	|`"NFL highlights and NBA trade rumors"`	|锁死在历史口味；漏掉突发新闻目标。	|
|**Ours**（多意图）	|Personalized: `"NFL week 10 recap"` · Exploratory: `"in-depth political investigations"` · Trending: `"most-read stories today"` · **Zeitgeist: `"school shooting updates"`**	|Zeitgeist query 用爆发信号 + session 覆盖体育画像，命中目标。	|

**对照 2：Amazon Beauty，一个学到的跨品类后继。** 一个刚买了粉底和定妆刷的买家。

```
[PROFILE]  历史：哑光口红、粉底液、遮瑕（面部彩妆）
[SESSION]  近期：粉底液、定妆刷
[真实目标] 下一次购买：定妆散粉（互补，完成底妆流程）
```

|	|生成的 query（示意）	|效果	|
|---	|---	|---	|
|**单条 query**	|`"matte lipstick and liquid foundation"`	|重复已买品类；推不出流程的下一步。	|
|**Ours**（多意图）	|Personalized: `"long-wear matte lipstick"` · **Complementary: `"loose setting powder for a long-wear foundation base"`** · Trending / Brand-loyalty: ...	|Complementary query（一个*学到的*转移，而非语义近邻）命中后继品。这正是零样本产不出的意图（§6.2a，6×）。	|

* * *

## 7. 讨论与局限

**结果支撑了什么。**（1）把一次检索拆成每意图一条 query，比我们在同一基座上尝试过的任何提示或放大手段都更值，而且这一条现在在
三个任务上都在训练对齐条件下成立（MIND `+0.034`、Beauty `+0.027`、ESCI `+0.035`）。在 Amazon Beauty 上它是"生成毫无价值"与
"生成能work"之间的差别。（2）增益不是弥散的，它落在被
单次坍缩相似度结构性稀释的意图上，而主导意图有时还会略微回退。（3）至少一个意图，互补购买，是真正*学到*的能力，一个大得多的
零样本模型达不到。（4）分解既不依赖我们自己的意图挖掘，也不依赖有一个用户可建模：在挂于一条三词 query 上的人工关系标注下，
稀释依然可测，RL 依然带来很大的 Complement 增益。（5）稠密 global-rank reward 是全库 RL 能跑起来的原因，在 44k 与 205k 两个
规模上用的是同一组系数。

**局限。**
* **新闻、细粒度设定：** 大得多的零样本模型（Sonnet）略胜我们的 4B 策略（`0.460 vs 0.438`）。我们训练出的 query 长约 2×、更不
  精准，训练教会的是内容堆砌，而非细粒度新闻所需的犀利判别式措辞。
* **ESCI 上的胜出只有一个意图宽。** macro `0.2644` vs raw 搜索词的 `0.2531`，+0.011 的幅度完全由 Complement 承担；Exact
  （+0.0015）与 Substitute（−0.0008）是平手，而且原因不同。在 Exact 上买家自己的措辞已经接近最优，分解无可添加；在 Substitute
  上这个平手是**检索器**的天花板而非策略的天花板（§5.3）：把替代品排在精确匹配品之上是一个单条 query 向量无法表达的集合级约束，
  所以三个系统相互都在 `0.024` 之内，再高的写 query 水平也分不开它们。无论哪一条，任务 3 主张的诚实形式都是 §5.3
  里那个窄的版本，而不是全面胜出。Complement 的绝对 NDCG@10 也仍然低（`0.119`）：20 万库、每 query 约 2.9 个正样本本身就难，
  而 R@500 `0.771` 说明排序质量远好于 top-10 这个截断所显示的。
* **单 query 基线是*公平*但并非*充分调优*的，而且其中一个崩了。** MIND 那个会写跑不完的长 query（step 200 → 400 从 66 词涨到
  96 词）；Beauty 那个在 step 240 之后退化，因此是按验证最优步来读的，于是这两支不是在相同优化步数下比较的。明显的修法是加长度或
  重复惩罚，在把它们当作调优过的基线呈现之前应该先加上。我们如实报告崩塌本身，而不是拿最终的 `0.0000` 充数；但审稿人完全有理由
  要求带上该惩罚重跑一次。
* **reward 消融不是受控的**（§6.3）。我们能证明两个项在收敛时按设计的方式表现，但还不能给出一次与"只用截断 NDCG"配平的 A/B。
* **Personalized 是信息瓶颈。** 读者的多个稳定子话题里*这一轮*激活哪个，由输入欠定；sub-category 改进有帮助（竞争 8.9→2.8），
  但该意图仍落后。
* **"信任画像还是信任 session"尚未被单独隔离。** 该机制存在于每个意图的 prompt 里，但能把因果功劳归给它的干净分桶消融还没跑。
* **全库 Amazon Beauty 绝对召回低**：44k 单目标检索的固有难度；我们报告相对差距，与领域一致。
* **联合生成未做消融。** 分意图生成是一个设计选择，而生成出来的多条 query 之间的冗余目前没有测量。

* * *

## 8. 下半程计划

1. **Query 精简**：长度惩罚或蒸馏一个简洁风格的 warm start，针对新闻的差距（工作假定：拖后腿的是啰嗦而非容量）。§6.4 里 ESCI 的
   长度对比说明应该先从 reward 侧下手。
2. **Personalized 消歧**：检索式的历史*选择*（喂入与当前 session 最相关的 k 条历史，而非全部 100 条），借鉴 memory-bank
   检索思路，解决"哪个稳定兴趣此刻激活"。
3. **−session 分桶消融**（continuation / session-shift / cold-start），给"信任画像还是信任 session"这个机制以因果证据。
4. **联合 vs 分意图生成**消融，同时测量生成出来的多条 query 之间的冗余。
5. **带长度或重复惩罚重跑 Amazon Beauty 的单 query 一支**，使那个唯一崩塌的基线也能像另外两个一样在 step 400 处比较，而不是按
   验证最优步（§6.1）。trained-vs-trained 消融本身现已在三个任务上收尾。
6. **把搜索任务的 Complement 推得更远，并解释清楚。** Complement 是唯一一个在人工标签上可证明分解有收益的意图，而且远未饱和
   （k=10 时 `0.119`，而 R@500 为 `0.771`）。两个具体动作：做一次 per-query 拆解，看*哪些* complement query 赢了，从而说出比
   "它写出了一个配套商品"更锐利的话；以及攻击 §5.3 诊断出的 Substitute 天花板。那个天花板是**检索器**的性质而非策略的性质 ——
   84% 的情况下最好的 Exact 排在最好的 Substitute 之前 —— 所以再好的 query 串都修不了它。候选机制全都在单条 query 之外：把
   Substitute 按**相对** Exact 排序来给回报而非孤立计分、在检索时降权该 query 自己的精确匹配品、或让该意图发出集合感知／多样化
   检索而不是一个向量。
7. **受控 reward 消融**：同数据、同步数、同策略，用 `0.6·NDCG@k + 0.4·global_rank` 对比只用 `NDCG@k`，在 Amazon Beauty 上跑，
   把 §6.3 里的 run 历史证据换成一次配平的比较。

* * *

## 附录：完整 System Prompt

意图集合是任务特有的，因此 prompt 按任务分组：任务 1 的 4 个新闻意图、任务 2 的 4 个电商意图、任务 3 的 3 个人工标注关系。
每条 prompt 由 `[system] + [user]` 组成，user 侧填入意图目标 + 历史/session/context/候选（任务 3 只填搜索词）。源码：
`src/mind_candidate_aware_intent_prompt.py`、`src/amazon_multi_intent_prompt.py`、`src/esci_multi_intent_prompt.py`。

### 任务 1：新闻推荐（MIND），4 意图

**Personalized**（sub-category 版）：
```
You generate an internal retrieval description for personalized news recommendation.

The reader has several stable, long-standing interests shown by their LONG-TERM CLICK HISTORY. Each interest is a
SPECIFIC fine-grained sub-topic they return to again and again — for example not just "sports" but "NFL football",
not just "lifestyle" but "royal family news". They act on only one of those recurring sub-topics this turn — the one
their CURRENT SESSION (most recent clicks) is currently on. Identify that single active fine-grained sub-topic, then
find the one candidate story that continues exactly that sub-topic. Read the long-term history for the precise
sub-topics the reader repeatedly consumes, and use the current session to decide which of them is active now — not a
broad category, not what is merely popular or new right now.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Exploratory**：
```
You generate an internal retrieval description for exploratory news recommendation.

The reader is starting a NEW interest in this session that is NOT one of their long-term staples. Look at the
CURRENT SESSION (their most recent clicks) to see the fresh direction they have just turned toward, and find the one
candidate story that continues that emerging direction. Follow the session, not the long-term history — the target
lies outside their stable interests, so do not fall back on their usual topics.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Trending**：
```
You generate an internal retrieval description for trending news recommendation.

The reader is likely to click a story that is broadly popular right now — but only the popular story that fits
their own interests. Use the TRENDING CONTEXT (the widely-read topics of the moment) to find which stories are
popular, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick the one popular story this reader
would click. Popularity narrows the field; the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Zeitgeist**：
```
You generate an internal retrieval description for zeitgeist news recommendation.

The reader is likely to click a story about an event or entity that is rapidly breaking right now — the breaking
story that fits their own interests. Use the ZEITGEIST CONTEXT (the entities and events surging in the last few
hours) to find which developments are breaking, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick
the one breaking story this reader would click. This is about newness and momentum (not mere broad popularity, that
is trending); the burst signal narrows the field and the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

### 任务 2：序列商品推荐（Amazon Beauty），4 意图

**Personalized**：
```
You generate an internal product-retrieval description for personalized sequential recommendation.

The shopper has one or more durable, repeatedly-purchased interests visible in their PURCHASE HISTORY (the fine
product categories they return to). Identify the strongest recurring category interest and describe the specific
next product that continues it — the kind of item this shopper reliably buys again in that category. Ground it in
the brands, attributes, and product types already present in their history.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Complementary**：
```
You generate an internal product-retrieval description for complementary next-purchase recommendation.

The shopper's MOST RECENT purchases lead naturally to a follow-on product — often in a DIFFERENT category that
completes a routine or use case (e.g. after a hair dryer, a heat-protectant or styling product; after a foundation,
a setting powder or brush). Look at the RECENT PURCHASES and describe the single most likely complementary next
product they set up. Favor the cross-category follow-on the recent items imply, not a repeat of a long-standing habit.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Trending**：
```
You generate an internal product-retrieval description for trending-product recommendation.

The shopper is likely to buy a product that is broadly popular right now — but the popular product that fits their
own interests. Use the TRENDING CONTEXT (product types selling heavily in the recent window) to see what is hot,
then use the PURCHASE HISTORY to pick the trending product this shopper would actually buy. Popularity narrows the
field; the shopper's tastes choose within it.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Brand-loyalty**：
```
You generate an internal product-retrieval description for brand-loyal recommendation.

The shopper trusts specific brands they have bought before (see PURCHASE HISTORY). They are likely to buy again from
one of those trusted brands — sometimes the same category, often a NEW category under that same brand. Identify the
brand the shopper is most committed to and describe the specific product from that brand they would buy next, naming
the brand and the product type concretely.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

### 任务 3：商品搜索（Amazon ESCI），3 个人工标注意图

与上面两个任务不同，这三条 prompt 要做的是把*相邻*关系彼此分开，而不是抽取某个行为信号，因此每一条都明确禁止塌向邻居。三条共用
下方的检索器尾段。唯一输入是搜索词。

**Exact**：
```
You generate an internal product-retrieval description for the EXACT intent of a shopping search query.

An exact product satisfies EVERY specification stated or clearly implied by the query: the product type, and each
qualifier the shopper attached to it (brand, model or compatibility, size or quantity, color, material, flavor,
capacity, intended user, form factor). Describe the listing that a shopper would consider a direct, fully-specified
match. Keep every constraint in the query and do not relax any of them, do not broaden to a related product type,
and do not add specifications the query does not support.

[共用检索器尾段]
```

**Substitute**：
```
You generate an internal product-retrieval description for the SUBSTITUTE intent of a shopping search query.

A substitute product does NOT satisfy every specification of the query, yet the shopper could still use it for the
same purpose — it is a functional alternative. Typical substitutions relax exactly one or two of the query's
qualifiers while preserving the underlying need: a different brand of the same item, a different size, count,
capacity, color, flavor, or material, a different model or generation, or an adjacent product type that serves the
same function. Describe one concrete alternative listing of this kind. Keep the shopper's purpose intact and state
which specification is different, but do not describe an accessory or add-on product, and do not describe the exact
match itself.

[共用检索器尾段]
```

**Complement**：
```
You generate an internal product-retrieval description for the COMPLEMENT intent of a shopping search query.

A complement product does NOT fulfill the query at all, but is used TOGETHER WITH the product the query asks for:
an accessory, refill, consumable, replacement part, protective case, mount or bracket, cable or adapter, cleaning or
maintenance item, or a companion product the same task requires (for example, for a printer: ink cartridges and
paper; for a bicycle: a helmet, pump, or lock; for a hair dryer: a heat-protectant spray or diffuser attachment).
Decide the single most likely companion item for this query and describe that listing, keeping it compatible with
the product and brand the query implies. Do not describe the queried product itself and do not describe a
substitute for it — the item you describe must be a different product that is bought alongside it.

[共用检索器尾段]
```

**共用检索器尾段**（附加到上面三条之后）：
```
A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product listing itself — its category, product type, attributes, materials/ingredients,
size/quantity, compatibility, and brand where the query implies one. Write it the way a product listing reads, not
as a comment about the query or the shopper. Do not output product ids, rankings, or reasoning. Return only one
valid JSON object inside <answer> tags.
```

* * *
来源报告：`ESCI_DESIGN.md`、`ESCI_FIRST_RESULTS.md`、`esci_baseline_raw.md`、`esci_baseline_base_per_intent.md`、
`esci_baseline_base_single.md`、`esci_ours_step400.md`、`esci_step400_examples.md`、`MIND_H1_SINGLE_QUERY.md`、
`mind_h1_trained_single_vs_v7.md`、`WEEKLY_REPORT.md`、`RESULTS_multi_intent_zh.md`、`testset_v7_step400.md`、`testset_sonnet_v7.md`、
`mind_base_perintent_v7.md`、`mind_base_singlequery.md`、`amazon_multi_intent_step400.md`、`amazon_base_qwen.md`、
`amazon_base_singlequery.md`、`amazon_sonnet.md`、`*_concat_baseline.md`、`mind_v5_main_model_spec.md`。
