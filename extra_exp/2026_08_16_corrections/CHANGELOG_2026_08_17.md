# 论文改动记录 2026-08-17

*承接同目录 `PAPER_UPDATE_2026_08_17.md`(四指标 + 两项补充消融)。本文件记录之后对
`paper/main.tex` 与 `paper/main_zh.tex` 的进一步改动。旧文档一律未改。*

英文版 20 页,中文版 17 页,均编译通过、零错误、零未定义引用。
备份:`scratchpad/main.tex.bak`(四指标更新前)、`main.tex.pre-esci-removal`、`main_zh.tex.bak`。

---

## 1. ESCI 完全移除

**理由(用户判断,我同意并在数据上确认):**

1. **不是序列推荐。** 输入是购物者自己打的一条搜索词,没有用户、没有历史、没有序列。而论文自己写着
   "generalisation evidence covers sequential recommendation over item catalogs",ESCI 站在这个范围之外。
2. **机制前提不成立。** E/S/C 是候选商品相对于查询的**相关性关系**,不是"用户此刻并存的多个意图"。
   购物者只有一个意图,是商品分三类。论文的核心机制("并存意图揉进一条 query 会互相稀释")在 ESCI 上无从谈起。
3. **提升有限到不存在。** 三个关系里两个是零(Exact +0.0015,Substitute −0.0008),整个 MACRO 的
   +0.0113 全部来自 Complement 一个关系,而它只占人工判断的 2.3%。自然频率加权是死平
   (0.4328 vs 0.4322);全量 2,723 query 无标签口径下**显著为负**(−0.0020 p=0.016 @10,
   −0.0041 p<0.001 @100);400 query 的发表协议上 +0.0032 本来就不显著(p=0.059)。

**删除范围:** §Task 3 整节(55 行)+ 两张 ESCI 结果表;附录 `bad ESCI on the full test split` 与
`warn 手写 pipeline` 两小节(8 行);意图分布表与消融表的 ESCI 列;reward 定义里的 `R_ESCI` 与多正例规则;
34 处正文措辞(摘要/引言/相关工作/方法/消融/分析/限制/附录)。

**三处不是简单删除,是重写:**

* **分析节整段重写。** 原来的 "null action" 证据(Exact/Substitute 上输出从 47 词缩到 4–5 词)完全依赖
  ESCI,后面几句还在引用它。改成用 Beauty 讲同一个点:同一策略在一条 lane 上紧贴观察到的品牌、在另一条上
  完全离开观察到的类目——**分歧是逐意图的,单查询无法同时朝两个方向走**。这是全文改动最大的一段。
* **跨检索器"六个测量"→"四个"。** 现为 Beauty +0.0022/+0.0273、MIND +0.0320/+0.0285,两任务 × 两检索器全正。
* **Limitations 第 (ii) 条删除**,并在 (viii) 加了一句范围说明:

  > We also built the pipeline on a product-search dataset with third-party relevance labels, where one
  > typed query carries one intent so the coexisting-intent premise does not hold; decomposition gave no
  > reliable gain over the shopper's own query string there, and we exclude it rather than report it as
  > a third task.

  **这句是我主动加的。** 理由:"跑了但删了"和"说明为什么不适用所以不报"是两回事,前者是选择性报告。
  代价接近零,却挡掉"是不是藏了不好看的结果"。如认为多余可删。

**连带修正的过时表述:** "three tasks / all three" 共 6 处;`\ref{tab:esci}` 等悬空标签引用已清零。

---

## 2. 新增附录:分解不依赖长历史(`app:history-slice`)

**定位是稳健性,不是冷启动优势。** 表 `tab:history-slice` 按用户可见历史长度切分分解边际。

| 任务 | 历史 | n | ΔN@10 | ΔN@100 | ΔR@10 | ΔR@100 |
|---|---|---|---|---|---|---|
| Beauty | 3–5 | 859 | +0.0378\*\*\* | +0.0438\*\*\* | +0.0646\*\*\* | +0.0960\*\*\* |
| | 6–10 | 739 | +0.0224\*\*\* | +0.0340\*\*\* | +0.0392\*\*\* | +0.0995\*\*\* |
| | 11–20 | 300 | +0.0141\* | +0.0265\*\*\* | +0.0233 | +0.0917\*\*\* |
| | 21+ | 141 | +0.0102 | +0.0194\* | +0.0284 | +0.0780\* |
| MIND | 3–5 | 244 | +0.0365 | +0.0211 | +0.0615\* | −0.0041 |
| | 6–10 | 284 | +0.0538\*\* | +0.0463\*\* | +0.0423 | +0.0070 |
| | 11–20 | 359 | +0.0068 | +0.0066 | +0.0046 | +0.0028 |
| | 21+ | 948 | +0.0224\* | +0.0141 | +0.0332\* | −0.0042 |
| 四个泛化数据集 | 3–5 | 3,502 | +0.0093\*\*\* | +0.0113\*\*\* | +0.0123\*\*\* | +0.0250\*\*\* |
| | 6–10 | 2,670 | +0.0068\*\*\* | +0.0082\*\*\* | +0.0092\*\* | +0.0147\*\* |
| | 11–20 | 1,279 | −0.0004 | +0.0049 | +0.0044 | +0.0305\*\*\* |
| | 21+ | 599 | +0.0139\*\*\* | +0.0116\*\* | +0.0220\*\* | +0.0075 |

**能主张的:** Beauty 上边际随历史长度单调下降(+0.0378 → +0.0102),最短档在四个指标上都最显著;
四个泛化数据集合并后最短档四指标全部显著为正。而且**短历史正是训练分布的众数**——Beauty 训练行中
55.5% 历史长度为 3–5,训练历史中位数是 5,所以这不是分布外的意外表现。

**不能主张的:** "越短越好"是普遍规律。MIND 峰值在中档,Clothing/Steam 在很长档反弹,合并后最短档与
最长档之差 +0.0052、**p=0.121**。

**必须注明的三点:**

1. **不是冷启动。** Amazon Reviews 2023 我们用的是官方 `5core` 划分,定义上每用户至少 5 次交互;
   Steam 用 SASRec 的 leave-one-out。真正的新用户在数据源头就不存在,要拿到就必须脱离官方划分,
   而所有已发表对照数字都建立在那个划分上。诚实的叫法是 **short-history users**。
2. **不是对 ID-based 模型的优势声明。** 匹配基线是我们自己的单查询臂。交互稀少时真正会退化的是
   ID-based 序列模型,但我们没有它们在该切片上的数字。
3. **桶间不可横比绝对值**(随历史变长两个 arm 都下降,因为长历史用户买的东西更杂),只能比桶内的 Δ。

**n≥100 的报告门槛是事先定的**,写在表注里。唯一的负数原本出现在 MIND 极短 0–2 档(n=50,
ΔR@10 = −0.0600),按该规则不报——理由是样本量,不是方向不利。

### 这一节过程中修掉的一个错误

第一版的 MIND 切片是错的(曾报"长档 −0.0172、很长档 +0.0094")。dump 里的 `row_id` 是
`common.sample_key()` 生成的键(MIND 上等于 `anchor_impression_id`,最大值 156,893),我却当成测试集的
位置索引去取 `n_history`,`int(k) < len(nh)` 这个保护把 **88% 的行直接丢掉**,剩下 12% 还是按错误索引取的。
用正确映射后配对样本从 164 涨到 1,885,**命中率 100%**,分布与结论都完全不同。上表是修正后的。

---

## 3. 中文版同步

`main_zh.tex` 的 ESCI 移除与四指标表此前已由另一窗口完成(ESCI 计数为 0)。本次补齐了唯一缺的一节
——附录"分解并不依赖长历史",附录小节数两版对齐(各 15 节)。caption、表头(任务/历史)、
"四个泛化数据集"已本地化;专有名词(held-out、cutoff、bootstrap、leave-one-out、$5$-core)保留原文,
与文件内其他小节一致。

---

## 4. 未做与待定

| | 状态 |
|---|---|
| E1(Beauty 单查询长度惩罚重训) | 论文自己写着 "it is the experiment this comparison needs",需约 10 小时训练,按"跳过长训练"的约定未做。**便宜的替代未查证**:那个 run 的中间 checkpoint 若还在,可逐个评测挑未被破坏的最好一个,每个约 15 分钟 |
| 朴素单查询 zero-shot 复现 Beauty 的 0.011 | 约 15 分钟,可随时补,见 `BEAUTY_SINGLE_QUERY.md` |
| 跨检索器 / B_controls 扩到四个泛化数据集 | 建议跳过,理由见 `PAPER_UPDATE_2026_08_17.md` §6 |
| VG 的 joint-training 臂 | 需训练。正文若提联合训练,须注明只在 Clothing 和 Sports 上做了 |
| Qwen3-30B-A3B zero-shot(Beauty + MIND,per-intent 与单查询) | **进行中**,模型下载后自动跑;回答"分解的收益是不是小模型的补偿手段" |
| `checkpoints/mind_v14_nocand_intent_400step`(936G) | v14 不进论文且边际已无法计算,可清理 |

## 5. 生成脚本

`scripts/rebuttal/` 下:`history_length_slice.py`、`make_generalisation_tex.py`、
`generalisation_four_metrics.py`、`chain_metrics_refresh.sh`、`chain_qwen30b.sh`。
产物:`results/rebuttal/HISTORY_SLICE.md`、`GENERALISATION_FOUR_METRICS.md`、
`paper/{generalisation_tables,labelfree_table,history_slice_table}.tex`。
