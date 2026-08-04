# Handoff — 写 mid-term 文档（2026-07-27）

给接手写作的上下文用。这份文档**只负责交接写作任务**：`reports/MIDTERM.md`（英文，572 行）和
`reports/MIDTERM_zh.md`（中文，487 行）已经是完整的第 N 版，两份**结构逐节对应**，任何修改都必须
同步改两份。你的活是：把 **ESCI（第三个数据集）** 并进去，并按下面的清单核对若干处已知待更新点。

--------------------------------------------------------------------------------

## 0. 先读什么（按顺序）

| 文件 | 作用 |
|---|---|
| `reports/MIDTERM.md` / `MIDTERM_zh.md` | 要改的正文，结构见下 |
| `reports/ESCI_DESIGN.md` | ESCI 的设计依据（intent 划分 / 输入 / reward），要写进 §6 §7 的素材都在这 |
| `reports/ESCI_FIRST_RESULTS.md` | ESCI 最终数字 + 「学会不改写」这个核心发现 |
| `reports/MIND_H1_SINGLE_QUERY.md` | MIND H1 trained-vs-trained 的完整说明 + 一个已修的评测 bug |
| `reports/MORNING_2026_07_27.md` | 今天的进展总览（含我自己造成的一次 OOM 事故记录） |
| `reports/esci_step400_examples.md` | ESCI 真实生成例子，写 §8.3 / §9 要用 |

原始数字表（都是 `reports/` 下的小 md，不要重算）：
`esci_baseline_raw.md`、`esci_baseline_base_per_intent.md`、`esci_baseline_base_single.md`、
`esci_ours_step400.md`、`esci_ours_step220.md`、`mind_h1_trained_single_vs_v7.md`、
`mind_aligned_unbiased_v7.md`、`amazon_multi_intent_step400.md`。

--------------------------------------------------------------------------------

## 1. MIDTERM 现有结构（英/中一一对应）

```
Abstract / 摘要
1 Introduction          2 Related Work        3 Problem Statement
4 Hypotheses and Status（H1 / H2 / H3 + 一个 Open finding）
  4.1 The global-rank reward, precisely
5 Method               6 Intent Design (per domain)   ← 目前只有 MIND(4) + Amazon Beauty(4)
7 Experimental Setup（含 Baselines 列表）
8 Results   8.1 MIND   8.2 Amazon Beauty   8.3 Query examples   ← 需要新增 8.3 ESCI，原 8.3 顺延
9 Worked Examples: Ours vs a Single Query（2 个例子）
10 Discussion, Limitations, and Second-Half Plan
Appendix: Full System Prompts (all 8 intents)   ← ESCI 3 个 prompt 要不要加是个决定，见 §5
```

写作约定（已经贯彻在正文里，请沿用）：
- **术语是 "global-rank reward"**，不是 "AUC reward"。旧名已全部清理完（两份文件各 0 处残留），
  别写回去。
- 摘要里**不用破折号**（用户明确要求过），正文可以用。
- 每个 hypothesis 都要带一个 **Status 判决**（CONFIRMED / MIXED / ADOPTED）。
- 不 over-claim。用户明确审过一遍摘要专门查 over-claim，凡是没测的东西不要写成做过。

--------------------------------------------------------------------------------

## 2. 主要任务：把 ESCI 并进去

### 2.1 为什么值得单独占篇幅（这是写作的主线论证）

MIND 和 Beauty 的 intent 都是**我们自己用规则挖的**，审稿人可以说「分解之所以有效，是因为
intent 是你们自己发明的」。ESCI 的三个 intent 直接用**人工标注的 Exact / Substitute / Complement
关系标签**，是第三方 ground truth。这是加 ESCI 的**唯一理由**，写的时候要把这个动机顶在前面。

### 2.2 设计（写进 §6 Intent Design + §7 Setup）

- **Intent = ESCI 自带的三个人工关系标签** Exact / Substitute / Complement。Irrelevant 不作为
  intent，那些商品留在库里当负样本。只保留**同时带三种关系**的 query（7,479 train / 2,723 test），
  所以三个 intent 是在**完全相同的 query 上**训练和评测的。
- **输入 = 只有购物搜索词，不给候选池。** 和 MIND 不同（MIND 的 impression 天然带候选列表），
  ESCI 被标注的池子**就是答案集**，给了就是泄漏。所以 ESCI 走 Beauty 那种全库生成式检索。
  另外 ESCI 没有 user / session / history，唯一的「context」就是那条平均 3.5 词、严重欠定的
  query —— 这个欠定性本身就是多意图共存的原因，这句话很适合放进 §6。
- **Reward = `0.6·NDCG@500 + 0.4·global_rank + 0.02·format`**，在**全部 205,594 个商品**上算。
  关键决定：intent *i* 的正样本只有人工标了关系 *i* 的商品，**同一 query 其他关系的商品留在库里
  当 hard negative**。没有这一条，三个 intent 会全部塌成「检索 Exact」。NDCG 是**多正样本**版本
  （用该行正样本数对应的 ideal DCG 归一化），这点和 MIND/Beauty 的 leave-one-out 单目标不同，
  §4.1 或 §7 里要交代一句。
- prompt 在 `src/esci_multi_intent_prompt.py`：Complement 的 prompt 明确禁止描述被查询商品本身或
  其替代品，Substitute 的 prompt 禁止描述配件。

### 2.3 结果（新的 §8.3，400 test query × 3 intent，全 205,594 库，NDCG@10）

| run | exact | substitute | complement | MACRO |
|---|---|---|---|---|
| raw search query（只用检索器，无 LLM） | 0.5272 | 0.1463 | 0.0859 | 0.2531 |
| base 4B, one query per intent（zero-shot） | 0.3978 | 0.1224 | 0.0965 | 0.2056 |
| base 4B, one blended query（zero-shot） | 0.3799 | 0.1279 | 0.0520 | 0.1866 |
| **ours, GRPO step 400** | **0.5287** | **0.1455** | **0.1188** | **0.2644** |

来源 `esci_ours_step400.md` 等。step 220 的中间结果（macro 0.2282）**不要放进正文**，那只是早上
赶 deadline 的快照，需要的话放脚注。

### 2.4 ESCI 的核心发现：**RL 学会了「什么时候不要改写」**（这是 ESCI 最值得写的一段）

增益**全部来自 complement**（0.0859 → 0.1188，+38%）；exact +0.0015、substitute −0.0008，跟
raw query 打平。原因是生成长度从 zero-shot 的 47 词，降到 step 400 的 **4 / 5 / 34 词**
（exact / substitute / complement）：

```
raw query: "table top bandsaw for metal"
  exact:      "Table top bandsaw for metal"          ← 几乎原样复制
  substitute: "Table top bandsaw for metal"          ← 几乎原样复制
  complement: "Table Top Bandsaw for Metal - Compatible with metal cutting tasks, this
               precision-cutting blade ... Fits standard 1/4-inch to 3/8-inch bandsaw wheels
               ... Brand: MetalCut Pro."              ← 写出一个真正不同的商品
raw query: "aqua vac 650"
  complement: "Aqua Vac 650 Compatible Replacement Filter Cartridge"
```

要点，按重要性：
1. **模型学会了何时不扩写。** zero-shot 逐 intent 改写在 exact 上白丢 0.13 NDCG（0.5272 → 0.3978），
   训练后靠近乎复制原 query 全部拿回来（→ 0.5287，median best rank 1）。**reward 里没有任何长度
   项**，这是学出来的克制。
2. **该扩写的地方它扩写。** complement 上写的是另一个商品（滤芯、配件套装），这是唯一超过 raw
   query 的 intent，+38%。
3. **substitute 是平局**，而且它也收敛到了复制。和 zero-shot 的结论一致：substitute 和 exact 靠
   同一个表面串就能服务，所以逐 intent 分解在这里没有额外可加的东西。
4. 训练信号：train reward 0.656（step 41）→ 0.700（step 361）；final val reward 0.6659，其中
   retrieval 项 0.4152、global-rank 项 0.9918。**global-rank 饱和到 0.99 而 retrieval 只有 0.42**，
   说明正样本被稳定拉到 20 万库的前部但没进 top-10 —— 和 test recall 完全对应（complement
   R@500 0.771 vs R@10 0.181）。这条是 H3（global-rank reward）在第三个数据集上的独立证据，值得写。

**必须保留的 caveat（不要写成全面胜出）**：macro 只赢 +0.011，且完全由 complement 撑起，exact 和
substitute 是平局，审稿人有理由把那两列叫平手。ESCI 能支撑的表述是：

> 在我们没有参与设计的人工标注 intent 上，意图分解 + RL 在 Complement 上取得大幅提升、且在
> Exact/Substitute 上没有代价；模型还学会了逐 intent 判断该不该改写。

### 2.5 ESCI 对 H1 / H2 / H3 的影响（§4 要改）

- **H1**：目前 ESCI 只有 **zero-shot** 的分解 vs 混合对比（per-intent 0.2056 > blended 0.1866；
  complement 0.0965 vs 0.0520，≈1.9×）。**trained-vs-trained 的 ESCI H1 还没有**（正在排队跑，
  见 §4）。写 H1 的 ESCI 部分时**必须说清楚是 zero-shot 对比**，因为 MIND 那边我们刚刚才把
  「拿未训练的 single query 比训练过的 multi」这个混淆修掉（见 `MIND_H1_SINGLE_QUERY.md`），
  不能在 ESCI 上又犯一遍。
- **H2**（RL 教出 zero-shot 达不到的能力）：ESCI 给了一个**新形态的正面证据**，但和 Beauty 的
  complementary 不是一回事。Beauty 是「学会跨品类的转移」；ESCI 是「学会何时不要改写 + 在
  complement 上写出另一个商品」。可以合起来说成：RL 学到的是**逐 intent 的策略选择**，包括
  「不动」这个动作。这条建议写成 H2 的一个补充段落，而不是硬塞进原来的判决句。
- **H3**（global-rank reward）：ESCI 是第三个 full-catalog 域（205k，比 Beauty 的 44k 更大），
  global-rank 项 0.99 / retrieval 项 0.42 的分解是很干净的支持证据。

### 2.6 §7 Setup 和 Baselines 列表要加的东西

- 数据集从「两个域」变成**三个域**。英文 `grep -n "two domains" reports/MIDTERM.md` 有 **2 处**
  （摘要 + §1 附近），中文 `grep -n "两个领域\|两个域" reports/MIDTERM_zh.md` 同样 **2 处**，
  全部要改；顺带查 §4 / §10 里「both domains / 两个域上均」这类措辞。
- ESCI 的 baseline 多一个 MIND/Beauty 没有的：**raw search query**（直接把用户搜索词丢进检索器）。
  这是 ESCI 特有的 no-generation floor，而且是个**很强**的 baseline，要在 Baselines 列表里单列，
  别和 "Concat-ctx" 混为一谈。
- ESCI 训练规模：400 步 × 48（16 query × 3 intent），单轮 5:09:17，51.55 s/it，8×A100。

--------------------------------------------------------------------------------

## 3. 除 ESCI 之外的已知待办 / 待核对

1. **附录 prompt 标题写的是 "all 8 intents"（MIND 4 + Beauty 4）。** 加了 ESCI 的 3 个 intent 后，
   要么改成 11 并把 `src/esci_multi_intent_prompt.py` 的三段 prompt 补进附录，要么明确说明附录只
   收录前两域。**这是个需要问用户的决定**（篇幅问题），别自己默默加 3 页 prompt。
2. **§10 的 second-half plan 第 5 条是「第三个域（Amazon Toys 或 Sports）」** —— ESCI 已经把这条
   兑现了（而且是更强的形式：人工标注的 intent）。这条要从「计划」移到「已完成」，并把 plan 换成
   新的东西（见下）。
3. **§10 的 limitation「query 冗长」现在有了新证据，方向是正面的**：MIND 的 single-query policy
   越训越啰嗦（71 → 98 词，甚至撞 384 token 上限），而 ESCI 的 policy 自己收敛到了 4–5 词。
   对比说明**长度纪律在 reward 说得清的时候是可学的**，MIND 上的冗长更像是 reward 没有区分
   「多写」和「写对」。这个对比是新的、而且对第二阶段计划有指导意义，建议写进 §10。
4. **MIND single-query 的 0.113 已经作废**，正确数字是 base 0.3874 / trained 0.3967（strict）。
   两份正文里 `0.113` / `0.371` 已经查过，均 0 处残留 —— 只是你重排 §8 的时候别把旧数字写回去。
5. **Amazon single-query 的最终数字今天下午会出来**（见 §4），出来后 §8.2 的 "Base single-query
   0.011" 那一行旁边应该多一行 **trained** single-query，这样 Amazon 的 H1 也变成
   trained-vs-trained，和 MIND、ESCI 三个域口径统一。**写作时先留占位**。

--------------------------------------------------------------------------------

## 4. 还在跑的东西（会影响文档，别提前写死数字）

用 `ps -eo pid,etime,cmd --no-headers | grep -E "[c]hain_|[b]in/python -m verl"` 看状态。

| 任务 | 状态（2026-07-27 14:10） | 产出后影响 |
|---|---|---|
| Amazon single-query 消融（H1 trained baseline） | 训练中 ~321/400，62.7 s/it，约 15:15 完成。`scripts/chain_amazon_single_resume.sh` 在跑 | §8.2 加 trained single-query 一行 |
| ESCI single-query 消融（H1 trained baseline） | **排队**，等 Amazon 退出后自动启动（`scripts/chain_esci_single_query.sh`）。400 步，约 6–7 小时 | §8.3 加 trained blended 一行，H1 的 ESCI 部分从 zero-shot 升级为 trained-vs-trained |

两者都会写 `checkpoints/<exp>/global_step_*`，评测脚本分别是
`scripts/eval_amazon_single_query_base.py`（`--checkpoint` 指向 merged_hf）和
`scripts/eval_esci_multi_intent.py --mode single`。

**重要的机器纪律（踩过坑，别重犯）**：
- 只有 8 张 A100，训练任务在跑的时候**卡上没有空闲整卡**。要跑 eval 就传一个**小的绝对**
  `gpu_memory_utilization`（0.17 ≈ 13.5 GB 够 4B 权重 + 短 prompt 的 KV），**不要**用
  「当前占用 + headroom」这种相对公式 —— 这个 vLLM 版本是拿**空闲显存**做启动校验，相对公式
  今早四次尝试挂了三次；更早一个版本的相对公式还把两个训练任务 OOM 杀了。可以直接用
  `scripts/run_esci_eval_step400.sh` 作模板。
- **不要用 pattern 批量 `pkill`** 去停训练任务（`verl.trainer.main_ppo` / `ray::` / `VLLM::Worker`
  这类）—— 权限层会拒，而且用户从没授权停 Amazon 那个 run。要串行就等，别杀。
- embedding server 在 `http://127.0.0.1:8001`（`Qwen/Qwen3-Embedding-4B`，TP=8，每卡 ~10 GB），
  **必须一直活着**，所有 reward 和 eval 都依赖它。
- FSDP checkpoint 分片是 `world_size_8`，resume 必须用**恰好 8 张卡**。
- python 用 `/home/ubuntu/miniconda3/envs/verl_old/bin/python`。

--------------------------------------------------------------------------------

## 5. 建议的动作顺序

1. 读 `ESCI_FIRST_RESULTS.md` + `ESCI_DESIGN.md` + `esci_step400_examples.md`，再读 MIDTERM 的
   §4 / §6 / §7 / §8 / §10 —— 这五节是全部要动的地方。
2. 先改**英文** `MIDTERM.md`，跑通一遍逻辑；再把同样的改动**同步**到 `MIDTERM_zh.md`。两份必须
   节号、表格、数字一致。
3. 附录要不要收 ESCI 的 3 个 prompt —— **问用户**（§3.1）。
4. Amazon / ESCI 的 single-query 数字出来之前，那两行**留占位**，别编。
5. 全文最后自查：`two domains` 是否都改成三个域、有无 `AUC reward` 残留、有无 `0.113` / `0.371`
   残留、摘要里有无破折号、有无没测过却写成做过的表述。

--------------------------------------------------------------------------------

## 6. 一句话交接

**MIDTERM 的英文和中文版都已完整且互为镜像；现在要做的是把 ESCI 作为第三个数据集并进 §4/§6/§7/§8/§10，
它的价值在于 intent 是人工标注的第三方 ground truth，它的核心发现是 RL 学会了「在 Exact/Substitute
上不要改写、只在 Complement 上扩写」，它的诚实边界是 macro 只赢 0.011 且全部来自 Complement；
Amazon 和 ESCI 的 trained single-query 基线今天下午到明早陆续出来，先留占位。**
