# 论文结果更新 2026-08-17:四指标 + 两项补充消融

*本文件记录对 `paper/main.tex` 的实际改动。旧文档一律未改;凡是被取代的数,下面写明"哪个文件、哪张表、旧值 → 新值"。*

跑了 28 个评测任务(26 个 + Steam fusion 补跑 2 个),8 卡并行约 40 分钟,**无训练**,零失败。

---

## 1. 全部改报 NDCG@{10,100} + Recall@{10,100}

原表只有 NDCG@10。四个指标必须重跑,因为旧的逐行 parquet 只存了 `ndcg10`,而其中的 0 代表"秩大于 10",无法反推 @100。**新版存的是秩和 query 文本,今后加任何指标都免费。**

### 重跑对已发表数字的影响

重跑复现了旧表:Δ 分解(训练后)NDCG@10 旧 `+0.0038 / +0.0050 / +0.0104 / +0.0119`(VG/CL/SP/ST),新 `+0.0039 / +0.0052 / +0.0087 / +0.0112`,**显著性星号完全一致**;Beauty 的 `+0.0273***` 逐位相同。

绝对值有小幅漂移,最大 0.0035,多数在 0.0016 以内,无符号变化。原因是**贪心解码并非逐位可复现**——batch 组成不同会改变归约顺序,近似平局处翻一个 token 就会级联。整张表全部取自新跑,没有任何一格跨 run 混用。

个别需要记录的旧值 → 新值(`paper/main.tex` 表 `tab:generalisation`):

| 位置 | 旧 | 新 |
|---|---|---|
| Steam,Δ 分解 base(正文行文) | +0.0401 | **+0.0386** |
| Steam,Δ 域内训练超过迁移 | +0.1753 | **+0.1754**(并补 Recall@100 +0.1792) |
| VG base per-intent | 0.0080 | 0.0074 |
| CL base per-intent | 0.0248 | 0.0232 |
| SP 训练后 single | 0.0329 | 0.0364 |

### 新增的实质发现:收益不在头部

三个 Amazon 类目上,训练后的分解边际**从 @10 到 @100 大约翻倍**(Clothing +0.0052 → +0.0105,Sports +0.0087 → +0.0137),到 Recall@100 更大(+0.0365 / +0.0439)。

zero-shot 行在两端符号相反:Recall@10 上每个 Amazon 列都略负,Recall@100 上却为正,Sports 显著(**+0.0257\*\*\***)。

**四路独立检索先把目录中更宽的区域捞进候选集,训练之后才学会在其中排序。只报 NDCG@10 会把这件事记成"无效果"。**

---

## 2. 补充消融 A:无标签融合协议(P1)

原来只有 Steam 有,VG / Clothing / Sports 三个没有——而正文泛化表**整张都是 oracle 路由**,即读 gold intent 决定评哪条 lane,这是全表最容易被攻击的设计。

现在四个数据集全覆盖。**分解在每个数据集上都领先配对的单查询臂**,且除一处外在每个 cutoff 上都领先。

那一处例外值得写进正文:**VG 在 NDCG@10 上两臂完全打平(0.0106 vs 0.0106)**,而 Recall@100 领先(0.0913 vs 0.0796)——和 oracle 路由行是同一个头尾分裂。

## 3. 补充消融 B:no-generation 地板(P2)

四个数据集原本一个都没有。用与已发表 Beauty 地板**逐字节相同的 span 提取**(复用 `common.concat_context`),不经过 LLM。

| 数据集 | concat 地板 (N@10) | INTENT-Q (N@10) | 倍数 |
|---|---|---|---|
| Video Games | 0.0017 | 0.0106 | 6.2× |
| Clothing | 0.0024 | 0.0092 | 3.8× |
| Sports | 0.0016 | 0.0132 | 8.3× |
| Steam | 0.0183 | 0.1761 | 9.6× |

顺带得到一次免费的一致性检查:concat 在 base 行和 trained 行几乎完全相同(VG 0.0020/0.0017,CL 0.0023/0.0024,Steam 0.0184/0.0183),**因为它不经过策略**,本就该相同。

---

## 4. 一处必须改的措辞:E1

加上 @100 之后,原句站不住了。`main.tex` 原文:

> even at its best checkpoint the trained baseline is **indistinguishable from generating nothing** ($0.0107$ against $0.0109$, $p=0.930$)

只在 NDCG@10 上是"打平"。四个指标一起看,训练后的单查询臂**在每个更深的 cutoff 上都低于 no-generation 地板**:

| | trained single | no-generation |
|---|---|---|
| NDCG@10 | 0.0107 | 0.0109 |
| NDCG@100 | **0.0226** | 0.0254 |
| Recall@10 | **0.0215** | 0.0220 |
| Recall@100 | **0.0830** | 0.0962 |

已改为"ties at NDCG@10 ... and falls below the no-generation floor at every deeper cutoff"。这不损害我们的主张(反而更说明那个基线被 RL 破坏了),但**只报 @10 然后说"打平",审稿人一算 @100 就会发现**。

---

## 5. `main.tex` 的具体改动

| 改动 | 位置 |
|---|---|
| `tab:generalisation` 换成四指标版(metric 作行分组) | 原表 27 行 → 新表 |
| 新增 `tab:generalisation-deltas`(四组 Δ × 四指标 + bootstrap) | 紧随其后 |
| 新增 `tab:generalisation-labelfree`(无标签融合 + concat 地板) | 泛化结果小节 |
| 新增一段讲"收益在尾部不在头部" | 分解那段之后 |
| 新增一段讲无标签协议与 concat 地板 | 迁移那段之前 |
| E1 措辞改正(见上) | 消融节 |
| Steam +0.0401 → +0.0386,+0.1753 → +0.1754 | 正文行文 |

编译通过,21 页,零错误、零未定义引用。备份在 `scratchpad/main.tex.bak`。

生成脚本:`scripts/rebuttal/make_generalisation_tex.py`、`generalisation_four_metrics.py`、`chain_metrics_refresh.sh`。完整数字见同目录 `GENERALISATION_FOUR_METRICS.md`。

---

## 6. 仍未做

| | 为什么没做 |
|---|---|
| 跨检索器扩到四个新数据集 | 要为四个目录各建 BLAIR 索引,约 3–4 小时;retriever-independence 已在 3 个主任务 × 4 个编码器上做过 |
| B_controls(路径数 vs 意图信息)扩到新数据集 | 机制主张,不是泛化主张,三个主任务上已足够 |
| VG 的 joint-training 臂 | 需要训练。正文若提 §3.5 联合训练,须注明只在 Clothing 和 Sports 上做了 |
| 朴素单查询 zero-shot 复现 Beauty 的 0.011 | 见 `BEAUTY_SINGLE_QUERY.md`,约 15 分钟,可随时补 |
