# 泛化实验:五个新数据集 + 第三族检索器(2026-08-12 ~ 08-15)

回答的是审稿人一定会问的那句:**这个方法是不是只在 Amazon Beauty 上有效**。

三条线,结论按可信度排:

1. **跨类目 / 跨数据集**(本文档主体)—— 分解的收益在 4 个新数据集上训练后全部显著为正;Beauty 训好的策略零重训迁移过去也全部显著。
2. **跨检索器** —— 分解增益的符号在 Qwen3-Embedding-4B 与 BLAIR-large 上六次测量完全一致,而两者绝对分数能差 10 倍。
3. **Amazon-C4**(见 `C4_RESULTS.md`)—— 达到与 Rec-R1 相当的水平,但机制分析显示分解的价值随训练衰减;该任务无用户上下文,不在方法适用范围内,建议不进主表。

---

## 1. 四个新数据集

整条 pipeline 从 Beauty 参数化复刻,**意图规则、阈值、prompt 文本一字未改**:
`personalized_topk=3`、`complementary_lift=2.0`、`trending_window_days=7`、`history_cap=30`。

| 数据集 | 交互 | 用户 | 检索池 | 池覆盖 | 文档长度 |
|---|---|---|---|---|---|
| Beauty(已有) | 6,624,441 | 677,572 | 43,982 | — | 1,102 字符 |
| Video Games | 814,586 | 94,762 | 25,612 | 100.0% | ~1,100 |
| Clothing | 23,102,537 | 2,524,981 | 43,982 | 55.2% | ~1,100 |
| Sports | 3,472,020 | 409,772 | 43,982 | 72.0% | ~1,100 |
| **Steam(非 Amazon)** | 4,714,857 | 459,249 | 15,130 | 100.0% | **206 字符** |
| **Yelp(非 Amazon)** | 4,749,285 | 376,395 | 43,982 | 82.4% | **202 字符** |

三处对齐,任何一处偏了就不可比:

* **benchmark 变体**用行数反查确认是 `5core/timestamp`(Beauty 本地文件 4,837,882 行),该 repo 另有 7 个变体;
* **文档截断**统一用模型自己的 tokenizer 截到 480 token(embedding 服务硬上限 512);
* **检索池上限设为 Beauty 的 43,982**,使目录规模不成为解释。

意图分布差异很大,这对测试是好事——同一套规则在不同类目上激活模式完全不同:

| | personalized | complementary | trending | brand_loyalty |
|---|---|---|---|---|
| Beauty | 20% | 29% | 36% | 14% |
| Video Games | 25% | 10% | 53% | 12% |
| Clothing | 15% | 22% | 51% | 12% |
| Sports | 12% | **52%** | 26% | 10% |
| Steam | 24% | 6% | 52% | 17% |

### Yelp:第一个必须**更换**意图而非沿用的数据集

三条沿用,prompt 逐字节相同(已验证):`personalized` / `complementary` / `trending`,它们都键于物品的细分类目,而商家类目的行为和商品类目一致。

**`brand_loyalty` 被 `locality` 替换**,因为 Yelp 根本没有品牌字段。两个常见替代都不对:连锁店名只覆盖少数商家;回访同一家店是**重复消费**而非品牌忠诚,而且在 Yelp 上信号强到会把整张表虚高。

`locality` 被选中的判据不是"只剩它",而是**它逼模型写出别的 lane 写不出的东西**:三条沿用 lane 都在描述"什么类目",locality 必须描述"在哪个城市、哪个片区",落在商家文档的不同字段(City / Name)。C1 的结论是最优动作相同的 lane 会塌缩,所以一条 lane 值不值得留,判据是它是否被迫写不同的内容。

**半径由实测决定,不是拍的。** 量的是目标到该用户历史坐标**中位数**的距离(用中位数而非均值:一次出城旅行会把均值拽偏、翻转其余所有行的标签):

| 分位 | p10 | p25 | p50 | p75 | p90 | p95 |
|---|---|---|---|---|---|---|
| km | 0.76 | 2.34 | 6.50 | 16.21 | 375.72 | 1152.43 |

| 半径 | 1 km | 2 km | **5 km** | 10 km | 20 km | 50 km |
|---|---|---|---|---|---|---|
| 命中率 | 12.8% | 22.2% | **42.7%** | 62.4% | 79.3% | 89.0% |

按"命中率 ≥25% 的最小半径"选中 **5 km**——1km 只有 12.8% 太稀疏训不动,10km 到 62.4% 开始失去区分度。

字段覆盖:经纬度 **100%**、场合属性 78.9%、价位 83.1%。

### Steam 的两处特殊处理(必须在正文写明)

* **没有官方切分。** Amazon benchmark 自带 train/valid/test;Steam 没有,用 SASRec 提出的 leave-one-out by time(最后一个交互 test、倒数第二个 valid)。
* **字段映射按实测基数选定,不是拍脑袋。** `cat_fine ← tags[0]`(211 个取值 / 99.5% 覆盖,对标 Beauty 的 545;`genres[0]` 只有 22 个取值、89.8% 覆盖,太粗且会让 10% 的行掉出三条 intent);`brand ← publisher`,缺则 `developer`(~92% 覆盖)。
* 解析正确性验证:交互数 7,793,069 与用户数 2,567,538 **与 SASRec 论文报的数字逐位一致**。

---

## 2. 主结果

Macro NDCG@10 over 四条 intent,oracle 路由(正文主表口径)。配对 bootstrap 10,000 次重采样,两个 arm 共用同一批 `(用户, 目标)`。

| | Video Games | Clothing | Sports | **Steam** | **Yelp** |
|---|---|---|---|---|---|
| 分解(base 未训练) | −0.0004 | −0.0001 | −0.0011 | **+0.0401\*\*\*** | +0.0011 |
| 分解(Beauty 迁移) | +0.0002 | +0.0094\*\*\* | +0.0070\*\* | +0.0094 | **+0.0086\*\*\*** |
| **分解(本域专训)** | **+0.0038\*** | **+0.0050\*** | **+0.0104\*\*\*** | **+0.0119\*\*\*** | **+0.0106\*\*\*** |
| **迁移收益(零重训)** | **+0.0061\*\*\*** | **+0.0156\*\*\*** | **+0.0147\*\*\*** | **+0.0855\*\*\*** | **+0.0173\*\*\*** |
| 专训 vs 迁移 | +0.0014 | −0.0033 | −0.0008 | **+0.1753\*\*\*** | **+0.0100\*\*\*** |

*\* p<0.05 · \*\* p<0.01 · \*\*\* p<0.001;n ≈ 2,000 行/格*

### 2.1 分解在四个数据集上训练后全部显著

+0.0038 / +0.0050 / +0.0104 / +0.0119,四次独立测量。这是核心主张目前最广的证据面。

### 2.2 训练可零重训迁移,四次全部显著

Beauty 训好的策略直接用在没见过的类目上就有显著提升。学到的是**按意图分解历史的能力**,不是某个类目的词汇——意图分布差异那么大(complementary 从 Sports 的 52% 到 Steam 的 6%)仍然成立。

### 2.3 分解的收益依赖训练,不是独立的加法项

三个 Amazon 类目在 base 模型上分解增益**一致为零**(−0.0004 / −0.0001 / −0.0011,p 全部 >0.6),训练后才出现。这和 C4 上观察到的机制互为印证:分解提供的是"可被训练利用的结构",本身不产生收益。

（Steam 是例外,base 上就有 +0.0401;见 2.4。Yelp 与三个 Amazon 类目一致,base 上 +0.0011 不显著。）

### 2.4 最后一行分成两组,这是本轮最精确的发现

* **三个 Amazon 类目:专训不比迁移更好**(+0.0014 / −0.0033 / −0.0008,全不显著)。同一域族内,一个策略通吃。
* **两个非 Amazon 数据集:专训显著优于迁移**(Steam +0.1753、Yelp +0.0100,均 p<0.0001)。

分组是干净的 3 对 2,不是单点例外。VG/Clothing/Sports 都是 Amazon 实体商品,文档结构与词汇同源;Steam 是游戏、Yelp 是本地商家,文档格式和词汇都不同。合起来的主张比"一个策略通吃"更准确:**域内可迁移,跨域需重训,而跨域重训的收益极大。**

---

## 3. 跨检索器(G2 扩展)

复用已生成的 query,只换编码器;文档文本逐字复用各任务自己的构建函数,id 顺序也与原索引一致(三个任务都验过)。Qwen 那一列直接从 dump 里存好的 rank 重算,**两列唯一的变量就是检索器**。

分解增益 = INTENT-Q(训练后 per-intent)− 训练后 single-query,oracle 路由 MACRO 口径。

| 任务 | 分解增益 @ BLAIR-large | 分解增益 @ Qwen3-Emb-4B |
|---|---|---|
| Beauty | +0.0022 | +0.0273 |
| ESCI | +0.0085 | +0.0360 |
| MIND | +0.0320 | +0.0285 |

**六个测量符号全部一致(全正)**,而绝对分数天差地别(Beauty 上 BLAIR 只有 Qwen 的 1/10)。BLAIR 是带强反向归纳偏置的领域专精检索器(评论↔商品页预训练),比 G2 现有的 bge/e5 两个通用检索器更极端。基座模型上同样全部为正或持平(BLAIR +0.0009/+0.0068/+0.0215,Qwen −0.0008/+0.0128/+0.0212)。

> **2026-08-15 更正。** 此表此前记为 Beauty +0.0022/+0.0218、ESCI +0.0061/+0.0141、MIND −0.0081/−0.0134,并据此写了"MIND 上分解为负,两个检索器一致"。那不是 oracle 路由的数。`g2_blair_rerank.py` 按 **lane** 分桶做 macro,而 dump 里 per-intent arm 的每一行都跑满了四条 lane(2,048 行 × 4 = 8,192 条),于是每行都被三条本不服务它的 lane 打了分;single arm 每行只有一条 query,不受影响。该口径按构造惩罚分解,且惩罚随 lane 数增长,MIND 因此出负。
>
> 改为 oracle 路由(只保留 `lane == gold_intent`,再按 gold intent 做 macro)后,重算**逐位复现 Table A**:INTENT-Q 0.4379 对已发布的 0.4379,base per-intent 0.4066 对 0.4065。所以是旧口径错,不是两个口径都可疑,也不存在"两个口径在 MIND 上结论相反"的问题——A1 无标签融合与 oracle 路由现在同号。
>
> 同一脚本还有个静默陷阱:`BLAIR_MODEL` 默认 roberta-**base**(768 维)而索引是 **large**(1024 维),不设环境变量会在 matmul 处崩。现已改为先探维度再报错。
>
> 重算产物:`results/rebuttal/G2_blair_{amazon,esci,mind}_routed.json`。

### 3.1 Beauty 上四个编码器,A1 无标签融合口径(rrf60)

上面那张表用的是 oracle 路由 MACRO,和 G2 原表口径不同,不能并排。这张是同一口径的完整版:

| 编码器 | INTENT-Q | trained single | **Δ** | p |
|---|---|---|---|---|
| bge-base-en-v1.5 | 0.0362 | 0.0098 | **+0.0265** | <0.001 |
| e5-large-v2 | 0.0347 | 0.0111 | **+0.0236** | <0.001 |
| Qwen3-Embedding-4B *(训练所对)* | 0.0362 | 0.0107 | **+0.0254** | <0.001 |
| **BLAIR-large** *(领域专精,反向偏置)* | 0.0031 | 0.0012 | **+0.0019** | **0.003** |

四个编码器全部显著。BLAIR 的绝对值只有其余的 1/10,分解优势仍在。

**一处不一致,已查清(2026-08-15):** 旧 `NOTES.md` 里 Qwen 的 `base per-intent` 是 0.0271,这次重算是 0.0212 —— **两个都对,融合策略不同**。`A1_fusion/amazon/table.md` 里同一 arm across 策略:zmax 0.0271、rrf10 0.0241、interleave 0.0222、rrf60 0.0212、budget_split 0.0201。旧表按"报最好的融合"记 zmax,本表按固定策略记 rrf60。其余三个 arm 逐位吻合正是因为它们只有一条 query、不经融合,不存在策略依赖。**并排时必须锁同一个融合策略**。

---

## 3.5 联合训练:一个策略能不能覆盖多个类目

Beauty + Video Games + Clothing 三类目混合训练,**Sports 完全留出**。训练预算锁死在 12,800 行 / 400 步,与每个单类目训练完全一致——变的只是数据的**混合方式**,不是数据量。

技术上需要一个能按行路由索引的 reward(联合训练的行来自三个不同索引,而已发表的 reward 从单个环境变量取目录)。实现方式是**导入已发表的 `score_one`,只替换它的 `cache()` 查找**,而不是重写评分——重写会漂移,那样 joint-vs-single 就变成了两个 reward 函数的比较。

| Sports(留出,从没训过) | Δ | p |
|---|---|---|
| **分解增益(联合训练后)** | **+0.0085** | **0.0002** |
| 联合训练 vs Sports 专训 | −0.0018 | 0.34 |
| 联合训练 vs Beauty 单类目迁移 | −0.0026 | 0.17 |

| Clothing(在训练混合里) | Δ | p |
|---|---|---|
| **分解增益(联合训练后)** | **+0.0141** | **<0.0001** |
| 联合训练 vs Clothing 专训 | +0.0038 | 0.06 |
| 联合训练 vs Beauty 单类目迁移 | +0.0004 | 0.85 |

**结论:在哪训都一样。** 四种训练方式(Beauty 单类目、三类目联合、目标类目专训、以及联合训练用于混合内类目)在同一个类目上全部打平,六个对比 p 从 0.06 到 0.85;而**分解增益在每一种方式下都显著为正**。

这比"联合训练更好"更有价值:训练教会的是**按意图分解购买历史的通用能力**,不是类目知识。部署含义是不需要为每个领域收集数据重训,也不需要凑多类目数据集。

**必须标注:** 联合训练只跑到 **step 350**(第 399/400 步收尾时 DataLoader worker 被杀,step 400 的 checkpoint 没落盘),其余模型都是 step 400。这个混杂对联合训练不利,而它仍然打平——所以"打平"的结论是稳的;若反过来是联合训练赢了,这个混杂才需要担心。

---

## 3.6 Steam 对照已发表的序列推荐模型

去掉 oracle 路由,改用 A1 的无标签融合(四条 lane 全生成 → rrf60 融合 → 对真实购买打分),并按 `(用户, 目标)` 去重,使一次触发多条规则的购买只算一个测试样本。

发表数字来自 Petrov & Macdonald 2023(*Turning Dross Into Gold Loss*),Steam 全库不采样排序:

| | NDCG@10 | HR@10 |
|---|---|---|
| BPR-MF | 0.0223 | 0.0431 |
| SASRec | 0.0506 | 0.0981 |
| GRU4Rec | 0.0610 | 0.1138 |
| SASRec+ | 0.0641 | 0.1191 |
| **BERT4Rec** | **0.0662** | **0.1242** |
| 我们:base 4B,4 lane 融合 | 0.0554 | 0.0850 |
| **我们:Steam 训练后,4 lane 融合** | **0.1458** | **0.1709** |

**测试集口径已对齐**:上表用的是**全部 459,249 个测试购买**,不再只测意图规则命中的那 75.5%。

补这一项是必要的,因为筛选会明显抬高分数:

| | 筛选口径(75.5%) | 全测试集(100%) |
|---|---|---|
| base | 0.0693 | **0.0554** |
| 训练后 | 0.1755 | **0.1458** |

两个 arm 各掉约 20%。更要紧的是 **base 从 0.0693(高于 BERT4Rec 的 0.0662)掉到 0.0554(低于)**——不补这一项就会得出"未训练的 base 就赢了"这个错误结论。训练后仍是 BERT4Rec 的 **2.2 倍**(NDCG@10)、**1.38 倍**(HR@10)。

**剩下的唯一不可比是预处理**:他们 281,428 用户 / 13,044 商品,我们 459,249 / 15,130。更大的目录对我们不利(检索更难),用户数的方向不明。按惯例注明即可;2.2 倍的差距不像是预处理差异能解释的。

---

## 3.7 MIND:候选池写在 input 里,压掉了多少分解空间

MIND 的 prompt 有 52%(17,087 字符里的 8,955)是当次 impression 的 36 条候选新闻,**答案就在里面**。别的数据集都是"从历史推断一个看不见的目标",MIND 变成了"从这些里挑一个并描述它"。答案可见时一条 query 就能指过去,多条 lane 只能分掉概率质量——这会系统性压低分解的收益上限。

消融只删候选块,别的一律不动:检索仍在 impression pool 内排序,ground truth 不变,所以**任务是同一个,变的只是 prompt 里有没有答案**。无候选 prompt 由正则现剥,与预建的 `data/processed/mind_nocand` 在 300/300 共享行上逐字节相同(验证过,非假设)。四个 cell 共用同一批 1,500 个 impression、同一次模型加载、贪心解码。基座模型,parse 率 0.998。

| 口径 | 有候选 | 无候选 | Δ |
|---|---|---|---|
| MACRO per-intent | 0.3898 | 0.3867 | −0.0031 |
| MACRO single-query | 0.3763 | 0.3547 | **−0.0216** |
| **MACRO 分解边际** | +0.0135 | **+0.0320** | **+0.0185** |
| A1 融合 lane | 0.4032 | 0.3936 | −0.0096 |
| A1 single-query | 0.3668 | 0.3586 | −0.0081 |
| A1 分解边际 | +0.0364 | +0.0350 | −0.0014 |

**收走答案后 single-query 掉 0.0216,per-intent 只掉 0.0031**,正是"答案可见时一条 query 就够"所预测的不对称;分解边际因此从 +0.0135 升到 +0.0320。

两条限制必须一起写:

* 结论**只在 MACRO 口径成立**。A1 口径下边际 0.0364 → 0.0350,基本没动。所以能说的是"候选池压缩了分解的收益空间",**不能**说"候选池是 MIND 表现异常的原因"——§3 更正后 MIND 本来就不异常。
* 本节的 A1 与 `results/rebuttal/A1_fusion/mind/table.md` **不是同一协议**(这里只融合该 impression 实际激活的 lane、按各行自己的 target 打分;发布版融合全部 lane、对该 impression 的所有点击打分),只能列内对比,不能并排。

事前先量过"不给候选模型是不是就完全不知道当天有什么新闻":目标新闻的类目在 session/trending/zeitgeist 块里出现率 94.7%,标题词重叠 77.5%,所以模型不是在凭预训练猜 2019 年 11 月,只是被收走了答案。

顺带核过一次:生产训练脚本 `max_prompt_length=9216`,实测 prompt p50=4,040 / p95≈7,000 / max=10,828,超限的只有 train 0.20%、test 0.07%,动不了任何已有结论。

---

## 4. 产出

| 文件 | 内容 |
|---|---|
| `results/rebuttal/CATEGORY_TRANSFER_{vg,cl,sp,st,yl}.md` | 五个数据集各三档模型 × 两种 arm + 配对 bootstrap |
| `results/rebuttal/transfer_{vg,cl,sp,st,yl}__*.json` | 上表每个 arm 的逐意图分数 |
| `results/rebuttal/G2_blair_{amazon,esci,mind}_routed.json` | 跨检索器,oracle 路由口径(§3 更正后的正确版) |
| ~~`results/rebuttal/G2_blair_{amazon,esci,mind}.json`~~ | 作废:按 lane 分桶,非 oracle 路由,见 §3 更正 |
| `results/rebuttal/mind_cand_ablation__base.{json,_rows.parquet}` | §3.7 候选池消融,2×2 逐 impression |
| `results/rebuttal/G2_cross_retriever/table.md` | 四编码器,A1 无标签融合口径 |
| `results/rebuttal/fusion_st__*.json` | Steam 无 oracle 融合,对照发表数字 |
| `results/rebuttal/transfer_{sp,cl}__jointtrained_*.json` | 联合训练 |
| `src/compute_joint_multi_intent_reward.py` | 按行路由索引的 reward |
| `scripts/rebuttal/category_fusion_eval.py` · `chain_joint_after_train.sh` | 联合训练与无标签评测流程 |
| `results/rebuttal/transfer_*_rows.parquet` | 逐行 NDCG,可复算 |
| `src/build_category_dataset.py` · `build_steam_dataset.py` | 数据集构建 |
| `src/prepare_category_{multi_intent,single_query}_data.py` | 意图标注(参数化) |
| `scripts/rebuttal/build_category_index.py` · `build_blair_index_task.py` | 索引 |
| `scripts/rebuttal/category_transfer_{eval,report}.py` · `g2_blair_rerank.py` | 评测 |
| `scripts/rebuttal/chain_{sports,clothing,steam}*.sh` | 全链路 |
| `checkpoints/{vg,cl,sp,st}_multi_intent_merged_step400` | 四个类目训练后模型 |
| `checkpoints/joint_multi_intent_merged_step350` | 三类目联合训练模型(step 350,见 3.5) |
| `checkpoints/yl_multi_intent_merged_step400` | Yelp 训练后模型 |
| `src/build_yelp_dataset.py` · `yelp_multi_intent_prompt.py` · `prepare_yelp_{multi_intent,single_query}_data.py` | Yelp 数据与 locality 意图 |
| `results/rebuttal/YELP_LOCALITY.md` | locality 半径的实测依据 |
| `results/rebuttal/fusion_st_all__*.json` | Steam 全测试集,对照发表数字 |

---

## 5. 过程中修掉的坑

| 问题 | 影响 | 修法 |
|---|---|---|
| **两个 arm 独立抽样** | per-intent 抽 2,048 行、single 抽 512 行,按 `(用户,目标)` 配对后**只剩 82 行重合**。不只 bootstrap 不可靠,连聚合数都是两批不同的行算的 | 先抽键、两 arm 共读;共享行 82 → 1,958。修复后结论也变了(base 上分解从"2 倍优势"变成 0) |
| 第一版只存聚合均值 | 2 倍级别的差一个显著性检验都做不了 | 逐行 NDCG 落盘 |
| 单query行对应多个意图 | 归属方式不明会算错 per-intent 列 | 按正文 B4 的做法,归属到它的每个激活意图 |
| BLAIR 在 Ray worker 里权重留在 meta device | 训练启动后才在 worker 里炸,连炸四次 | 从 config 建真实模型再拷权重;`to_empty()` 会清掉 `position_ids` buffer 导致查表越界,不能用 |
| `pkill -f` / `pgrep -f` 自匹配 | 命令把执行自己的 shell 杀掉,后续步骤静默不执行(踩了两次) | 避开自匹配写法 |
| 报告对比列表写重 | 出现两行 `per-row values not available` | 用别名把各类目的专训 arm 归一,去重 |
| 报告把四条意图名写死 | Yelp 打印出全 nan 的 `brand_loyalty` 列,`locality` 反而不显示 | 意图名改为从数据读取 |
| Yelp 的 single-query 行用了通用 prep | 它只算 Amazon 三条规则,导致 single 的 macro 是 3 条均值、per-intent 是 4 条,两个 macro 不是同一个量 | 写 Yelp 专用 single prep,四条规则一致 |
| 重建 single 数据后只重跑了 single arm | `sample_rows` 从 multi ∩ single 的交集抽键,交集变了而 per-intent 仍按旧交集抽样,配对后只剩 **526/2,000** 行 | 两侧一起重跑,n 回到 2,045 |
| 评测脚本用同一个 prefix 找行和找索引 | `--prefix st_all` 去找不存在的 `st_all` 索引,Steam 全测试集两个 arm 整夜失败 | 拆成 `--prefix` 与 `--index-prefix` |
| `g2_blair_rerank.py` 按 **lane** 而非 gold intent 分桶做 macro | dump 里每行跑满四条 lane,于是每行被三条不服务它的 lane 打分;single arm 每行只有一条 query 不受影响。该口径按构造惩罚分解,**MIND 因此出负号**,并据此在 §3 写了错误结论 | 改为 oracle 路由(`lane == gold_intent`),重算逐位复现 Table A |
| 同一脚本 `BLAIR_MODEL` 默认 roberta-base(768)而索引是 large(1024) | 不设环境变量就在 matmul 处崩,报错信息与真实原因无关 | 先探一次维度,不匹配直接说明要设哪个变量 |

**一条方法论教训:** 冒烟测试必须复现目标环境的真实条件。BLAIR 那个 bug 我前三次分别错在环境(verl2 而非 verl_old)、缺 meta 默认设备、只测加载不测前向,每次"修好了"都只修掉了当时能复现的那一层。

---

## 6. 未跑

| | 成本 | 能回答什么 |
|---|---|---|
| Steam 按他们的预处理重建 + 重训 | ~8 小时 | 最后一处不可比(281,428/13,044 vs 我们的 459,249/15,130) |
| Yelp 对照已发表数字 | ~1 小时 | Yelp 也是 SASRec/BERT4Rec 的标准基准之一,同样可以做 3.6 那种对照;现在只有我们自己的 arm 对比 |
| Goodreads | 半天 + 训练 | 第二个非 Amazon 数据集;作者忠诚度对应 brand_loyalty,信号可能比 Steam 的 publisher 更强 |
| ~~核对 G2 旧表里 Qwen `base per-intent` = 0.0271 的来源~~ | — | **已查清**:zmax vs rrf60 的融合策略差异,两个数都对,见 §3.1 |
