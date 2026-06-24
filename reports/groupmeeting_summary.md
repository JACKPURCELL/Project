# 组会一页总表 — SFT 数据 + Baseline（MIND-small）

> 多意图 query 生成。一个 ≤2B policy，一次为多个并存意图各生成 query；冻结 BGE 当 retriever，
> recall 当 reward。本页 = 数据现状 + baseline 数字 + 待定项。**模型尚未训练。**

## 1. 接口（joint，一次出多条）

```
[PROFILE]  LLM 总结的 ~80 词自然语言画像（训练用这个；标签/一句话另存备 ablation）
[SESSION]  最近 ≤3 次点击（可空→"none"）
[CONTEXT]  TRENDING(当时段热门类目) + ZEITGEIST(当时事件 burst)；按时间、全用户共享
[INTENT]   Personalized, Exploratory, Trending, Zeitgeist   ← 列出全部意图（强制覆盖、防塌缩）
   ↓ 一个 policy → 每个意图若干条 query（动态分配，下见）
```

## 2. 当前数据量（截至 2026-06-17）

| 阶段 | 产出 | 数量 |
|---|---|---|
| Week1-2 源 target | impressions | **156,965** |
| Step2 joint 行（= user-moment） | `sft_inputs` | **105,681** |
| Step2b +合成冷启动 | `sft_conflict_samples` | **125,681** |
| Step3 反构造 query（4源） | `sft_pseudo_queries` | **769,154 条 query**（平均 6.12/行） |
| Step4/5 | `sft_filtered` / `sft_train.jsonl` | ⚠️ **仅冒烟 1,188**（跑了前1500行子集，非全量） |
| profile 已生成 | `user_profiles` | ⚠️ **仅 200**（pilot；全量 ~49K 待批，约 $250） |

**三类样本占比**（保证模型见到冲突/缺失，教 H2）：
| 类型 | 占比 | 作用 |
|---|---|---|
| 延续型 Continuation | 60.9% | 基线多数 |
| 会话偏移 Session-shift | 23.2% | H2 冲突：画像还可靠吗 |
| 冷启动 Cold-start（合成） | 15.9% | H2 缺失：无画像只能靠 session |

## 3. 目标 + 动态分配（2026-06-16 定）

- **Target = 用户接下来 ≤5 次点击**（不是只 next-1）；评估 Recall/NDCG @1/3/5。
- **动态分配**：每个意图出 `clamp(未来5次里属该意图的点击数, 1, 3)` 条 query → 变长 completion
  （每行 4–11 条，均 ~6）。每意图 **≥1 条**（不塌缩，保 H1）；数量随近期需求浮动。
- 实测：未来5次点击平均跨 **3.47 个类目**（50.7% 跨≥4类）→ 近期需求确实多意图，分配该浮动。

## 4. Baseline（候选池内 rerank；retriever 各用各的，不统一）

> 公平靠「相同 top-K + 相同 ground-truth」。我们/B1/B3/B4 用 **BGE**；B2=Rec-R1 用 **BM25**（其原生形态）。

**口径 A — Rerank（MIND 标准，主指标，可对标 Rec-R1/GLoSS）** — target=当前impression点击, pool=当前~24候选

| 方法 | R@5 |
|---|---|
| B1 扁平画像 (BGE) | 0.471（聚合） |
| B2 Rec-R1 长query (BM25) | 0.411（聚合） |
| **B3 模板分意图** | P 0.377 / E 0.321 / T 0.415 / Z 0.403 |
| **B4 上限·粗 div0.8** | P 0.470 / E 0.556 / T 0.559 / Z 0.574 |
| **B4 上限·细 div0.2** | **P 0.592 / E 0.647 / T 0.635 / Z 0.652** |

（R@20 达 0.86–0.91，符合 reranker 预期）

**口径 B — Retrieval（我们多意图主张）** — target=未来5点击, pool=未来impression候选并集(中位~60)

| 方法 | R@5 |
|---|---|
| B1 (BGE) / B2 RecR1(BM25) | 0.255 / 0.206（聚合） |
| **B3 模板** | P 0.166 / E 0.141 / T 0.148 / Z 0.139 |
| **B4 上限·细 div0.2** | **P 0.332 / E 0.429 / T 0.321 / Z 0.385** |

## 5. 三个结论（数据已坐实）

1. **细粒度抬高上限**：B4 细(div0.2) 全面 > 粗(div0.8) > B3 → 值得训模型用 subcategory 级。
2. **B3→B4 差距大** = SFT/RL 要填的空间；我们的模型应落在 B3 与 B4 之间，越近 B4 越好。
3. **Rec-R1 不可怕**：它那条唬人长 query 的优势来自 BM25+抄词；诚实形态(不抄target)在 BM25 上连
   B1 都没赢；且单目标在 Exploratory/Zeitgeist 上 ≈0，我们 per-source 直接覆盖。

## 6. 待定 / 待批

- **全量 profile 生成**（~49K 用户，Bedrock Sonnet 4.6，约 **$250 / ~2.5h**）— 待批。
- **全量 Step4+5**（现仅冒烟 1188）— profile 跑完后接着跑。
- 目标量级：~10K/源（4源约 40K joint 行）— 数据池(105K行)足够，采样时保三类占比。
- 开放：B2 是否要做得更"狠"以更严苛对标；session-shift ~23% 偏高（MIND 无逐次时间戳所致）需否收紧。
