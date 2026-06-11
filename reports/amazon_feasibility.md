# Amazon Beauty 副战场 — 源构造可行性报告

> 对应 `amazon_beauty_task_spec.md` Step 4。回答三个 GO/NO-GO 问题：
> (1) 符合 setting 吗？ (2) 三源各能挖多少、够训练吗？ (3) **Trending 在电商上行不行？**
>
> 数据：Amazon Reviews 2023, **Beauty and Personal Care, 5-core benchmark**（`McAuley-Lab/Amazon-Reviews-2023`）。
> 全程不训练、不生成 query，仅数据探查 + 源构造。leave-one-out（每用户最后一次购买为 target，其余为 history，自行从时序推导，未依赖 benchmark split 标签）。

---

## 1. Setting 符合度（Step 1）

| 维度 | 值 | 判断 |
|---|---|---|
| 唯一 user | 729,576 | ✅ 充足 |
| 唯一 item | 207,649（meta 覆盖 100%） | ✅ |
| 总交互 | 6,624,441 | ✅ |
| timestamp 精度 | **13 位毫秒级** unix | ✅ 够做 Trending 窗口 |
| 时间跨度 | 2000–2023，**22.7 年**（2014+ 才密集） | ✅ |
| 序列长度 | mean 9.08 / median 7，**100% 用户 ≥3** | ✅ leave-one-out 充足 |
| category 层级 | 4–5 级，最细一级 **545 个**类目，0% 空 | ✅ 够细做 Exploratory |
| 每用户细类目覆盖 | mean 7.37 / median 6，**99.8% 用户 ≥2 类目** | ✅ Exploratory 有信号 |

**结论：完全符合 setting。** user/item/timestamp/category 四要素齐备，粒度和密度都够构造源。

---

## 2. 三个源的数量表

| 源 | target 实例 | 覆盖率 | 与 Personalized 重叠 |
|---|---|---|---|
| **Personalized** | 117,083 | 16.0% | — |
| **Exploratory** | 583,152 | 79.9% | 0%（定义互斥） |
| **Trending（T-A 7天，采用）** | 112,411 | 15.4% | 13.2% |

> 覆盖率 = 占全部 729,576 个 leave-one-out target 的比例。P/E 互斥（top-K 历史 vs 历史外），故 overlap=0。

**每源是否达训练量级（参考 ≥5K 安全线）：** 三源分别 11.7万 / 58.3万 / 11.2万（Trending 用 7天），**全部以 20–100× 超过安全线**，量级与 MIND 同级（MIND 各源 4万–13万）。

⚠️ **分布特点**：Exploratory（80%）≫ Personalized（16%），与 MIND 相反。原因：电商 leave-one-out 的"最后一次购买"绝大多数是历史没买过的细类目（novelty 中位数=1.0）。对 Exploratory 是信号极充足的好消息；Personalized 偏少但 11.7 万仍足够。

---

## 3. Trending 三方案对比 + 推荐（★任务核心★）

| 方案 | 窗口/定义 | #trending | 覆盖率 | ∩Personalized | 重叠% |
|---|---|---|---|---|---|
| T-A | 前 7 天，≥95 分位 | 112,411 | 15.4% | 14,878 | 13.2% |
| **T-B** | **前 30 天，≥95 分位** | **185,680** | **25.5%** | **25,483** | **13.7%** |
| T-C | 静态累积人气 top-5%（对照） | 310,372 | 42.5% | 42,604 | 13.7% |

**窗口密度（证明 95 分位有意义、不是稀疏噪声）：**
- 47.8% 的 target 在前 7 天有同品购买；**73.7% 在前 30 天**有。
- cnt（窗口内同品购买数）非零均值：7天=3.7、30天=9.9，max 分别 105 / 358。→ 30 天窗口购买分布足够稠密，分位阈值有效。

**face validity（抽查 T-B trending item 均为真实热销）：** La Roche-Posay 洁面、Beetles 美甲套装(cnt=140)、Saviland 蘸取粉(cnt=39)、Eucerin Q10 面霜等 —— 都是购买时刻确有热度的真实商品。

### ★ Trending GO/NO-GO 结论 ★

**Trending 在电商上可行（GO）**，任务书最担心的两个失败都没发生：

1. **数量够** —— T-B 18.6万、T-A 11.2万，远超训练所需。
2. **与 Personalized 可区分** —— 这是最关键的检验。三方案与 Personalized 重叠都仅 **~13%**，即 **~87% 的 Trending target 并非用户历史偏好品类**。电商 Trending 是一个**独立于 Personalized 的信号**，不是"热销品=大众口味"的退化。

**最终采用 T-A（7天窗口）。** 理由：trending 的语义是「当下突然火」，30天窗口偏向「近期持续流行」、把慢热也算进来，离「当下」更远；7天更贴 trending 本意。代价是数量略少（11.2万 vs 18.6万）、窗口略稀疏（47.8% target 在前7天有同品购买），但 11.2万远超训练所需，且与 Personalized 重叠最低（13.2%）。T-C 是静态累积人气（非"当下热度"，泄露未来、覆盖虚高），仅作对照不用于训练。

> 决策记录：window 在 7d/30d 间权衡过——30d 分布更稠密、阈值更稳，但语义偏「近期」而非「当下」；7d 语义更准，数据量与区分度也都达标。**选 7d。**（`config_amazon.yaml: trending.chosen_window = "A"`）

---

## 4. 总 GO/NO-GO 结论

**Amazon Beauty 能支撑 3 个源（P / E / T），不是预想的 2.5 个。**

- ✅ **Personalized**（11.7万）：强。
- ✅ **Exploratory**（58.3万）：极强（电商复购→跨品类的天然结构）。
- ✅ **Trending**（T-A 7天 11.2万，与 P 仅 13.2% 重叠）：**超出预期**——原以为电商 Trending 信号弱/与 P 不可分，实测可区分且量足。
- ❌ **Zeitgeist**：无（电商无现实事件对应物，按任务书不构造）。

**对项目的意义**：
- Amazon 副战场原定位"对齐领域 + 蹭 baseline + 证普适"，现确认能干净实例化 **3 个源**，比 research_report §D.4 预估的"2.5 个"更好。
- research_report §D.5 表格中 "Amazon Trending ⚠️弱" 的判断**偏保守**，实测 T-B 与 P 仅 13.7% 重叠，可上修为"中等、可用"。
- 核心多意图 claim 仍建议放 MIND（4 源全、含 Zeitgeist、区分度更高），Amazon 作"换领域换源仍成立"的普适性证据 —— 这个分工不变。

---

## 5. 产出文件

| 文件 | 内容 |
|---|---|
| `src/load_amazon.py` | Step 1 加载 + 探查 |
| `src/build_sources_pe.py` | Step 2 Personalized / Exploratory |
| `src/build_trending.py` | Step 3 Trending 三方案 |
| `src/build_amazon_dataset.py` | **合并 → train-ready 宽表** |
| `data/processed/amazon_interactions.parquet` | 662万交互（user/item/rating/ts/dt） |
| `data/processed/amazon_item_meta.parquet` | 20.8万 item（title/categories/cat_fine/brand/price/rating_number） |
| `data/processed/amazon_targets_pe.parquet` | P/E target + novelty_score |
| `data/processed/amazon_targets_trending.parquet` | Trending A/B/C + 窗口计数 |
| **`data/processed/amazon_dataset.parquet`** | **最终 train-ready 宽表（见下）** |
| `config_amazon.yaml` | 所有路径与阈值 |

---

## 6. Train-ready 合并表（`amazon_dataset.parquet`）

**729,576 行，每行一个 leave-one-out target。字段：**
`user_id` · `target_item/title/cat` · `is_personalized/is_exploratory/is_trending`(7天) · `novelty_score` · `profile`[{item,title,cat}…] · `session`[{item,title,cat}…] · `profile_len` · `session_len` · `has_session`

**Profile / Session 切分（互斥，避免 session ⊂ profile）：**
- **PROFILE** = 全历史**去掉** session（长期偏好），title+category 文本，上限 50（99% 用户远低于此）。长度 mean 6.9 / median 5，**≥3 个占 91.1%**。
- **SESSION** = 最后 ≤3 次购买 **∩** 最近 30 天（近期兴趣代理，**可空**）。**38.6% 用户非空**，61.4% 空。

**合并表关键统计：**
- 源覆盖：**96.5% target 至少命中 1 源**，14.8% 命中 ≥2 源，仅 3.5% 零源。
- 兴趣漂移：**83.4%** target 是 profile 从未出现的品类 → Exploratory 信号极强。
- H2 precondition：session 非空的 28.2 万用户中，**90.5% 的 session 引入了 profile 没有的新品类** → Amazon 上的（有偏）H2 shift 样本。

**诚实标注（已写入数据语义与脚本）：**
1. interactions = **写过评论的购买**（幸存者偏差 + 正偏：79% ≥4 星）。序列残缺，但整条线（GPT4Rec/GLoSS/Rec-R1）都用这套，对比公平。
2. session 受评论偏差 + Amazon 无浏览流 + 历史短（median 7）三重限制 → **H2 主证据留 MIND**；Amazon 的 session 空/非空作天然 cold-start 对照。
3. 维持 5-core，不加严阈值（护住与 baseline 的可比性）；「用户价值不均」改用 profile 厚度**分桶**处理，不砍用户。

---

## 7. 已定决策

| 项 | 决定 |
|---|---|
| Trending 窗口 | **T-A 7 天**（语义贴「当下」；与 P 重叠仅 13.2%） |
| Personalized | top-K=5 历史细类目 |
| Exploratory | binary（历史外新细类目）；连续 novelty 备用，因 binary 已 58 万足够 |
| Session | 最后≤3 次 ∩ 30 天；互斥于 profile；可空 |
| H2 | **不在 Amazon 验**（数据三重限制）；留 MIND |
| 用户筛选 | 维持 5-core，不加严 |
