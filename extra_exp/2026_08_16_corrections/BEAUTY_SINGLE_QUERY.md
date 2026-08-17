# Beauty `base single-query`: 0.011 vs 0.0227 — 两个数是两个 arm,不是两个口径

*2026-08-16。本文件更正 `paper/main.tex` §A.2 的归因,以及 `results/rebuttal/A1_fusion/amazon/table.md`
里 `base single-query` / `trained single-query` 两行的标签。旧文档一律不改,按新文档记录。*

## 结论

论文 Table 2(`tab:beauty`)与 rebuttal 表里的 `base single-query` **测的不是同一个 arm**。两个数各自都对。

| | 论文 Table 2 | `results/rebuttal/raw/amazon__base_single.jsonl` |
|---|---|---|
| prompt | 朴素单查询(`mode="single"`,`SINGLE_OBJECTIVE`) | **多意图单查询(`mode="singlemulti"`,`SINGLE_MULTI_OBJECTIVE`)** |
| base N@10 / N@100 | 0.011 / 0.020 | **0.0227 / 0.0376** |
| trained checkpoint | 朴素臂 **step 240** | `amazon_single_query_multi_400step` **step 400** |
| trained N@10 / N@100 | 0.012 / 0.019 | 0.0107 / 0.0226 |

证据在 `scripts/rebuttal/chain_dump_a1.sh:39-40` —— 两个 single 臂的 mode 都是 `singlemulti`;
`scripts/rebuttal/common.py:188,210` 把该 mode 映射到 `SINGLE_MULTI_SYSTEM` +
"Next-purchase (weigh all intents)",即 H1 消融那条"一条 query 塞进全部四个意图"的 prompt。

方向也自洽:多意图单查询带上了四个意图的全部信息,zero-shot 高于朴素单查询是预期内的,这正是
H1 要隔离的量。trained 两行数值接近是巧合——朴素臂在 step 400 崩溃(格式有效率 0.109,解析零行,
得分 0.0000,见 `main.tex:452`),论文因此报 step 240;多意图那个 run 没崩,0.0107 恰好落在同一区间。

## §A.2 现有归因不成立

A.2 目前写的是"macro-averaging the single-query list over the four intent subsets gives 0.0227,
above the 0.011 reported in Table 2, which aggregates that arm differently"。**聚合方式解释不了这个差。**

2,048 行样本按意图均衡抽取,所以三种聚合在数学上就是同一个数。从 dump 重算(NDCG@10 / @100):

| arm | 子集大小 | macro | flat | per-purchase |
|---|---|---|---|---|
| base_single | 512/512/512/511 | 0.0227 / 0.0376 | 0.0227 / 0.0376 | 0.0224 / 0.0373 |
| single_trained | 512×4 | 0.0107 / 0.0226 | 0.0107 / 0.0226 | 0.0108 / 0.0226 |
| base_perintent | 512/511/512/511 | 0.0218 / 0.0380 | 0.0218 / 0.0380 | 0.0218 / 0.0378 |
| concat | 512×4 | 0.0109 / 0.0254 | 0.0109 / 0.0254 | 0.0107 / 0.0249 |
| intentq | 512×4 | 0.0380 / 0.0590 | 0.0380 / 0.0590 | 0.0375 / 0.0584 |

macro 与 flat **对所有 arm 都到小数点后四位相同**。不存在把 0.0227 变成 0.011 的口径。

另一处佐证:Table 2 里**其余每一行**都和重算逐位吻合(concat 0.012/0.026 对 0.0109/0.0254,
base per-intent 0.022/0.038 对 0.0218/0.0380,INTENT-Q 0.039/0.060 对 0.0380/0.0590)。对不上的
恰好是论文里逐意图格子写 `n/a` 的那两行——也就是唯一两个用了 `singlemulti` 的臂。若真是全局口径差异,
应当所有行一起偏移。

## 连带影响

`main.tex:420` 那句 "the base-model difference there is $-0.0009$ rather than what
Table~\ref{tab:beauty} would imply" 的解释同样要改。$0.0218 - 0.0227 = -0.0009$ 减掉的是
**H1 多意图臂**,不是朴素单查询;这不是"口径不同",是基线换了。

`A1_fusion/amazon/table.md` 里 Table A 的 "Δ vs single-query" 整列、以及 B4 表的
`base single-query` 行,标签都应改为"多意图单查询(H1)"。ESCI 与 MIND 的对应行同理
(`chain_dump_a1.sh:45,47,52,53` 也都是 `singlemulti`)。

## 未验证的一点

以上对"dump 用的是哪个 arm"是确定的(代码证据)。但**没有**独立跑一遍朴素单查询 zero-shot 去复现
0.011 —— 8 卡正被 v14 训练占用,不宜插队。要彻底钉死,需在同样的 2,048 行上用 `mode="single"`
跑一次 base,预期落在 0.011 附近;约 15 分钟,训练结束后可补。

在此之前,camera-ready 的安全做法是**保留两个数并各自标明 arm**,而不是选一个:

- 朴素单查询,base 0.011 / trained(step 240)0.012
- 多意图单查询(H1),base 0.0227 / trained(step 400)0.0107
