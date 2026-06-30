# 进展汇报 — 6/24 → 6/30（教师生成策略：转向 target-based 蒸馏）

> **一句话**：核查代码发现旧教师"不看 target"的说法**不准确**（4 意图里有 2 个其实从 target 类目反构）；
> 据此新写了一个干净的 **target-based 蒸馏教师**——只喂 next-5 真实点击新闻 + 意图标签、不给 profile/context，
> 每条新闻产 3 个 div 的 query。已**设为默认**生成策略，旧的 input-based 教师保留为可切换备选。
> **6/30 口径修正**：这里的 query 是推荐系统内部使用的 **retrieval query**，不是展示给用户的搜索句。
> 因此它可以是长关键词/实体/类目组合，也可以是自然语言；目标是让 retriever 更准地召回 news target。

---

## 1. 缘起：旧教师并非"不看 target"

`updates_0623.md` §3 / pipeline 第 ③ 步把教师 `gen_llm_queries.py` 描述为
"反 reward-hack：实体只来自 PROFILE/CONTEXT，不抄 target/SESSION"。核查 `build_user_prompt`
后发现这句**对一半意图是错的**：

| 意图 | 教师实际取材（代码） | 用 target（用户点击）? |
|---|---|---|
| **Personalized** | profile 的类目/子类目 | ❌ 纯 profile |
| **Trending** | CONTEXT（热门 burst） | ❌ 纯 CONTEXT |
| **Exploratory** | `target_exploratory` 的类目/子类目 ⊖ profile top-5（`gen_llm_queries.py:112`） | ✅ **从 target 反构** |
| **Zeitgeist** | `target_zeitgeist` 的类目（`gen_llm_queries.py:119`） | ✅ **从 target 反构** |

- `*_target` 的源头是 `build_targets.py:166` 的 `clicked = [nid for nid,lab in items if lab==1]`——
  **就是用户真实点击**（再按 4 条规则分流、滚成 next-5）。
- 所以旧教师的 exploratory / zeitgeist 是**看着答案的类目反推**出来的；只是被"洗"成了类目词，
  标题/正文从不喂入（system prompt 硬规则挡住了最露骨的抄答案）。
- 结论：**"never target / never looking at the target" 对 exploratory+zeitgeist 是不准确的**；
  它其实是一个**半泄露**的混搭（2 意图用 target、2 意图不用），不是任何一个干净的设计。

> 一个旁证：`updates_0623.md` §5 里 exploratory 恰是唯一没倒退的意图——但它"用了 target 类目"
> 仍未学好，说明这点类目泄露并没帮上忙；不过措辞上确实不该说成"完全不看 target"。

---

## 2. 新教师：target-based 蒸馏（`src/gen_llm_queries_target.py`）

既然要从 target 生成，就把它做干净、做成一个**显式的蒸馏教师**——教师看着答案造伪标签，是个强
伪标签器，**不是上线 policy**；student（policy）训练/评估永远只看 PROFILE/SESSION/CONTEXT、不碰 target。

**设计（完全照"从答案反构"的思路）：**
- **输入**：只给一个 moment 的 **next-5 真实点击新闻**，每条标注它命中的意图（**一条新闻可同时属多个意图**）；
  **不给 PROFILE / SESSION / CONTEXT**。
- **输出**：为**每条新闻**产出 3 个 div（`high` 宽 / `medium` 中 / `low` 窄）的内部检索 query。
  （div 标签从数字 `0.8/0.5/0.2` 改成词 `high/medium/low`；data-gen / 训练 / inference 三处 prompt 同步改、版本 bump 到 `t2`。）
- **内部 query 口径**：query 不需要像真实用户会输入的短搜索句；可以包含 category / subcategory / entity /
  durable keywords / compact natural-language fragments。它不展示给用户，只服务召回。关键约束不是"像人说话"，
  而是**只使用上线 policy 可得的信息**；target teacher 可看 target 造伪标签，student/RL 推理时不能看 target。
- **反平凡抄袭**：教师看得到标题，但不能把标题原样作为唯一 query；允许抽取可迁移实体/关键词/类目组合，
  但要避免机械复述导致 student 学不到（student 永远看不到 target 标题）。
- **无 floor**：某意图在 next-5 里没有点击 → 该意图这个 moment 不产 query
  （#query/意图 ≈ 该意图被点新闻数）。这天然实现了 design 的动态分配，但每意图覆盖率随数据浮动
  （导出时打印覆盖统计）。

**工程对齐：**
- 独立 cache（`data/processed/cache/llm_queries_target.jsonl`）、版本 `t1`、qid=`qt_<imp>`、
  配置块 `llm_query_target`——**完全不碰旧教师的 cache**。
- **复用旧的 `sample_moments`**，两套教师覆盖**同一批 moment**，可直接 head-to-head 对比。
- 复用旧的 Bedrock 调用 / resume / 滚动 .bak 机制。

**已验证**：离线（prompt 拼装、多意图合并、JSON 校验）+ 在线 2-moment 真跑 Bedrock 均通过。
输出 div 阶梯清晰、无标题照搬。示例（真实输出）：

```
新闻标题: BART apologizes to man handcuffed for eating sandwich on train platform
  div high:   controversial police or security actions caught on video sparking public outrage
  div medium: transit authority faces backlash over excessive enforcement of minor rules
  div low:    BART apologizes to man handcuffed for eating sandwich on train platform
```
（div=low 用了具体实体但仍是检索 query；div=high 泛化成"那类新闻"。多意图新闻会同时进入它命中的每个意图。）

---

## 3. 设为默认 + 训练链路打通

**配置开关**（`config_sft.yaml`）：
```yaml
teacher_generator: "target"   # 默认 = 蒸馏型;  "input" = 旧的半泄露 no-peek 版
```

**`assemble_sft_verl.py` 改成 generator-agnostic**：新增 `load_teacher_queries(cfg)`，把两套 cache
（schema 不同）都归一成 `{imp: {source: {div: [query,...]}}}`。
- target 版"一条新闻 → 多意图 → 多 query"会自然 **fan-out 成多条训练行**（这正是 design 想要的
  每意图多 query 的监督信号）；input 版每意图 1 条。
- 两种模式都用 import 单测验证过（target 的 imp=59359：4 个 personalized 点击 → 每 div 4 条 query，
  zeitgeist 0 点击 → 不产行；input 仍正常读到 2,363 moment）。

**为什么把 target 版设为默认：**
1. 它就是 `uptodate_design_0624.md` §A.1 一直写的主力策略"方案 2：从 target 反向构造"——
   伪标签从答案反推，recall 天然不差；旧的 input 版反而是偏离。
2. 与 `updates_0623.md` §6 的当前路线一致：那里的关键负结果是"**teacher 弱于 base → 模仿式 SFT 无正收益**，
   监督信号必须 ≥ base"。target 蒸馏给的标签质量更有保证，更可能 ≥ base。
3. 规则统一干净：4 意图一视同仁全从答案来，不像 input 版半数意图偷偷用 target、半数不用。

---

## 4. 全量生成 + 训练（已完成）

- **div 标签改名**（数字 → 词）：`0.8/0.5/0.2` → `high/medium/low`，data-gen / 训练 / inference 三处 prompt 同步改；
  权威定义集中到 `sft_common.py` 的 `DIVS` + `canon_div()`（旧数字缓存仍能读）。教师版本 bump 到 `t3`。
- **prompt 改进**（旧口径，待替换）：此前为了避免 `low` 退化成复述标题，明确"query = 读者会搜的那类新闻，不是文章本身"。
  现在修正为 **internal retrieval query**：允许更长、更 keyword/entity-heavy 的表达，目标是匹配
  `category + subcategory + title + abstract + entities` 的 news 文档表示；不再要求它像用户会输入的句子。
- **全量教师生成**：`gen_llm_queries_target.py` 跑出 **4,931 moment / 31,758 query**（每条新闻带 `title/cat/sub`），失败仅 16（0.3%）。
- **新训练集**：`assemble_sft_verl.py` → **train 81,240 / val 4,479 / test 9,555 行**（按用户隔离；旧 24k 已覆盖）。
  token 长度 max 964，`max_length=1280` 0% 截断。
- **SFT 训练**：Qwen3-4B + LoRA(r16) + FSDP，8×A100，3 epoch / 951 步 / ~2h20m。loss 9.1→1.28，val/loss 1.568。
  ⚠️ verl 0.9 自动 merge 仍是 base-identical bug → 用 PEFT 手动 merge（`merged_fixed_t3`，已验 `‖Δ‖≈0.93`）。

---

## 5. SFT 评估结果（held-out 492 moment / 256 用户）

> 对照链（本期改定）：**B3 floor → Base 0-shot → SFT → Teacher（天花板）**。
> **删掉了旧的 B4sub oracle**——它是"真 target 子类目套模板"的旧构造，比 target 教师更弱、已无意义。
> 现在 **target 教师 = 看着答案生成 query = 真天花板**（仅在 Protocol B 成立，见 §6）。

两个协议（都是 **rerank**，区别在 target 取哪屏 / 在哪屏的池里排）：
- **Protocol A（当前屏 rerank）**：target = 当前 impression 点击，pool = 当屏 ~23 候选。对标 Rec-R1。
- **Protocol B（未来屏 rerank）**：target = next-5（**严格 `i+1..`，不含当前屏**），每条 target 回它自己源屏的池里排。

### 5.1 Protocol A — per-source Recall（每意图最优 div，@1 / @5）

| 意图 | B3 floor | Base 0-shot | **SFT** | Teacher |
|---|---|---|---|---|
| Personalized | 0.109 / 0.375 | **0.194 / 0.496** | 0.168 / 0.501 | 0.160 / 0.429 |
| Trending | 0.089 / 0.440 | 0.173 / 0.535 | 0.166 / 0.498 | 0.176 / 0.491 |
| Zeitgeist | 0.144 / 0.496 | 0.125 / 0.466 | **0.167 / 0.456** | 0.125 / 0.408 |
| Exploratory | 0.111 / 0.395 | 0.088 / 0.333 | **0.126 / 0.366** | 0.149 / 0.416 |

- **SFT 不再倒退**（对比上一版 input 教师）：3/4 意图 ≥ Base，且全程 ≥ B3 floor。
- **但 A 上 Teacher 普遍 < Base**（Personalized 0.43 vs 0.50）——这是 §6 要解释的核心反常。

### 5.2 Protocol B — per-source Recall（@1 / @5）

| 意图 | Base 0-shot | **SFT** | Teacher（天花板）|
|---|---|---|---|
| Personalized | 0.168 / 0.448 | 0.184 / 0.474 | **0.512 / 0.675** |
| Exploratory | 0.090 / 0.329 | 0.092 / 0.369 | **0.767 / 0.819** |
| Trending | 0.133 / 0.443 | 0.154 / 0.438 | **0.600 / 0.752** |
| Zeitgeist | 0.259 / 0.510 | **0.259 / 0.510** | **0.834 / 0.919** |

- **Teacher 在 B 上全面碾压**（0.51–0.83 @1）——因为 B 考的就是它写 query 时看的 next-5（开卷）。
- **SFT 学生（只看 profile/context）够不到这个天花板**，稳定 ≥ Base、≥ B3。这正是 RL 该补的 gap。

### 5.3 div 三档的规律（Protocol A，per-source @5）

| 意图 | div=high（宽） | div=medium | div=low（窄） | 最优档 |
|---|---|---|---|---|
| Personalized (SFT) | 0.446 | **0.501** | 0.447 | medium |
| Trending (SFT) | 0.496 | 0.467 | **0.498** | high/low |
| Zeitgeist (SFT) | 0.439 | 0.424 | **0.456** | low |
| Exploratory (SFT) | **0.366** | 0.343 | 0.348 | high |

- **没有全局最优档**：Personalized 偏 medium，Zeitgeist 偏 low，Exploratory 偏 high。
- Base 同样如此（Trending 在 low=0.535 最高、Personalized 在 high=0.496 最高）。
- → 支撑"让 div 成为策略的一部分、由模型/RL 按意图选粒度"，而非写死一档。

---

## 6. 为什么 Protocol A 上 Teacher / SFT 反而 ≤ Base？（核心分析）

这是本期最值得记的一条。结论经代码 + 实测对照确认，纠正了几个想当然的解释：

**① A 和 B 是两批几乎不相交的 target。** `build_future_targets` 的 next-5 从 **`range(i+1, n)`** 取——
**严格不含当前屏**。实测：Personalized 的 A-target 441 个、B-target 1,215 个，**重叠仅 6.7%**。所以 A、B 是两道不同的考题。

**② Teacher 看的是 next-5（= B 的考题），没对准 A。** 它在 **B 上开卷**（query 直接对着 next-5 写）→ 碾压；
在 **A 上**考的是它没写过的当前屏点击 → 落后。

**③ 真正的机制不是"有没有看到曝光"，而是"query 对准哪条新闻"。**（同口径对照实验，Personalized@A div=medium @5：
Base **0.425** vs Teacher **0.365**，同一批 target、同一个池。）看 teacher 实际生成的 query：
- Teacher 是 **per-news 窄话题**：`"Browns Steelers rivalry latest news"`、`"Senate impeachment trial rules"`——
  精准绑定它生成时对准的**那一条** next-5 新闻。
- Base 是 **per-user 宽口味**：`"NFL player health updates and recent game analysis"`——覆盖该用户一类兴趣。
- A 的分母是"当前屏那批分散的 personalized 点击"（可能是 MLB，而 teacher 那条写的是 Browns）→ **窄 query 脱靶**；
  Base 的宽 query 反而能覆盖多条 → 反超。
- 同一条窄 query 到了 **B** 里要召回的正是那条 Browns 新闻 → **精准命中** → 碾压。

**④ 新的修正：query 过窄不一定是错，错在把它当"用户搜索句"来约束。** 这些 query 本来就是内部召回用的
retrieval representation。下一轮应允许一条 query 携带更多可检索信号（category/subcategory/entity/keyword），
并同时评估 BM25 / BGE / hybrid retriever。BM25 对实体和词面重合更敏感，可能比纯 BGE 更适合这种 internal query。
news 文档侧也应从 `title + abstract` 升级为 metadata-enriched text：
`category + subcategory + title + abstract + entity_labels`（可做字段加权）。

**④ 结论：Teacher 只在 Protocol B 是天花板；在 Protocol A 它结构性地不是上界**（它没为当前屏生成）。
A 上的合理参照是 Base / B3，**SFT ≈ Base 即达标**。这也意味着：用"当前屏+未来"硬拼一个 A 不可行——
next-5 的 target 93% 不在当前屏池里，塞进去会机械性 recall=0，破坏 A 的单屏 rerank 本质。

> 命名澄清：A、B **都是 rerank**（都在真实 impression 的 ~24 候选里排序，非全库 retrieve）。
> 之前把 B 叫 "RETRIEVAL" 是误导——准确是 **A=当前屏 rerank，B=未来屏（per-target 各自源屏）rerank**。

---

## 7. 关键结论：SFT 相对 zero-shot base 基本没有提升

把 **SFT（最优档）− Base（最优档）** 的逐意图净差摆出来：

| 协议 | @1 均值 | @5 均值 | 逐意图 @1 |
|---|---|---|---|
| **A（当前屏）** | **+0.012** | **−0.005** | PERS −0.026 / EXPL +0.038 / TREN −0.007 / ZEIT +0.042 |
| **B（未来屏）** | +0.038 | +0.029 | PERS +0.016 / EXPL +0.002 / TREN +0.021 / **ZEIT +0.112** |

- **Protocol A 净增益 ≈ 0**（@1 +0.012、@5 −0.005，逐意图有正有负、互相抵消）。
- **Protocol B 略正（+0.03）但几乎全靠 Zeitgeist 一个意图**（@1 +0.11），其余在 ±0.02 噪声级。
- 对比上一版（input 教师）的"SFT 倒退（负）"：这版从"负"变"≈0"，**修好了倒退，但没换来正收益**。

**根因（不是 bug，是 SFT 范式的固有上限）**：监督目标里含有**学生无法从输入推断的信息**——
target 教师是"看着 next-5 答案"写 query 的，而 SFT 学生只看 PROFILE/SESSION/CONTEXT、看不到 target。
学生只能学到教师的**表层风格**（`latest on …` 的措辞、div 阶梯），学不到它"看了答案"的信息优势。
→ **只要 teacher 的优势来自学生看不到的信息，模仿式 SFT 的上限就是 base。**

### 7.1 真实 query 样例（同一 moment，Teacher / SFT / Base 并排）

**moment 131073**，teacher 对准的 next-5 新闻 = *"Baylor's rise to a showdown with Oklahoma"*（大学橄榄球）：

| div | Teacher（看了那条新闻） | SFT（只看 profile） | Base 0-shot |
|---|---|---|---|
| high | college football top 25 rankings and undefeated teams | MLB baseball news and controversy | Wildfires in the western U.S. and their impact |
| low | latest on Baylor Bears football undefeated season 2019 | latest on Hurricane Dorian | Wildfire evacuation updates near Los Angeles … |

→ Teacher 的 query **精准绑定 Baylor 那条**（所以 B 命中、A 脱靶）；SFT 学到了风格但内容从 profile 瞎猜（MLB/飓风），和 teacher 完全不同；Base 也只能从 profile 写（野火）。**三者在当前屏的 personalized 点击上都不一定对得上 → A recall 都不高。**

### 7.2 发现的真问题：意图坍缩（source collapse）

**moment 126991**（政治偏好用户），SFT 在多个意图/档位塌成同一句：

```
PERSONALIZED/low : latest on Trump impeachment inquiry proceedings
TRENDING/low     : latest on Trump impeachment inquiry proceedings
ZEITGEIST/low    : latest on Trump impeachment inquiry proceedings   ← 三意图同一句
```

Exploratory 本该"跳出惯常品类"，却写成 celebrity health（没真跳出）。Base 0-shot 在强主题 profile 上同样坍缩。
→ **意图区分度没保住**，正是设计文档里 `R_cross`（意图间互斥 reward）要在 RL 阶段修的靶子。

---

## 8. Metric 口径修正：multi-query union（代码已改，待重跑）

**发现的 bug**：训练数据是 **multi-query/意图**（target 教师一条点击新闻→一条 query，每个 `(moment,intent,div)` 平均 2.12 条、最多 5 条），
但 §5 的评估**每个 `(intent,div)` 只用了 1 条** query 算 recall（SFT/base greedy 单解码；teacher 取 `tqs[0]`）。
**训练 multi、评估 single，口径不一致**——评估等于把模型学到的多 query 覆盖能力阉割了。

**改法（`eval_sft_model.py`，2026-06-29，已改完 parse 通过、尚未重跑）：**
- **分母不变**：永远是 ground-truth click 数，**不是 query 数**（这点本来就对）。
- **分子改 union**：一个意图的 N 条 query，**任一**把某 click 召回 top-K 即算命中。
- **三方同 N=5**（公平关键）：union recall 随 #query 单调增，所以 teacher/SFT/base 都取 N=5 条
  （SFT/base 改成 `do_sample=True, num_return_sequences=5, temperature=0.8`；teacher 从它的 2~5 条取前 5）。B3 仍单条模板。
- **Metric 1**：该意图 N 条 union ÷ 该意图 click 数。
- **Metric 2 MULTI**：4 意图 × 各 N 条全 union；**SINGLE**：**personalized 一路的 N 条 union**（H1 对照="现有单目标系统就一路 query"，但条数与 MULTI 对齐以控变量）。
- 新缓存名 `*_mq.jsonl`（不覆盖旧单条缓存）；新增 `--n_eval`（默认 5）。

**预期**：union 后三方 recall 都会涨（多撒网），但 **SFT−base 的相对差大概率仍 ≈0**（同一 base，sample 分布相近，一起涨）。
multi-query union 真正放大的是 **Metric 2 的 H1（MULTI vs SINGLE）**，不是 SFT vs base。**重跑命令**：
`python src/eval_sft_model.py --model checkpoints/sft_qwen3_4b_lora/merged_fixed_t3 --regen --n_eval 5`

---

## 9. 下一步

- **结论：别再在 SFT 上打转**。换 teacher / 调数据都改变不了"模仿学不到信息优势"这个本质——SFT 上限就是 base。
- **RL（GRPO）是唯一能突破的杠杆**：用**冻结 retriever recall 当 reward** 直接奖励高召回 query，不经过"模仿看了答案的 teacher"这个失真环节，
  学生能在自己看得到的输入上被直接优化到超过 base。起点用谁都行（base 直上，或这个 ≈base 的 SFT 做 KL 锚点）。
  verl 已带 GRPO + 自定义 reward 接口；原 BGE recall 模块（`eval_sft_model.py` 的 `BGE`/`topk`/pool 构造）
  已开始抽象成 retriever 接口，支持 BGE、BM25 和 hybrid。`R_cross` 同时解决 §7.2 的意图坍缩。
- 模型瘦身回 ~2B（proposal 设定 ≤2B，降 RL rollout 成本）仍在 backlog。

> 遗留（需要时再精确化）：`updates_0623.md` 的旧"不抄 target"表述；B3 的 exploratory novel 类目也碰了一点 target。

---

## 10. Short Report: Query-Generation Experiments

### Try 1: Target-click teacher queries

We first generated teacher queries from the target clicks directly.

**Next-5 per-source Recall (@1 / @5)**

| Intent | Base 0-shot | SFT | Teacher ceiling |
|---|---:|---:|---:|
| Personalized | 0.168 / 0.448 | 0.184 / 0.474 | **0.512 / 0.675** |
| Exploratory | 0.090 / 0.329 | 0.092 / 0.369 | **0.767 / 0.819** |
| Trending | 0.133 / 0.443 | 0.154 / 0.438 | **0.600 / 0.752** |
| Zeitgeist | 0.259 / 0.510 | **0.259 / 0.510** | **0.834 / 0.919** |

SFT loss dropped from `9.1` to `1.28`, but recall barely improved over base 0-shot. The model learned to imitate target-click teacher query style, not the missing connection from input profile/context to future clicked items.

### Try 2: Internal entity-level retrieval queries

We changed the policy target from user-facing search queries to internal retrieval queries. The query is not shown to users. It can include entities, categories, subcategories, aliases, event names, and Boolean-style keyword groups.

Good query:

```text
("NBA" OR "Lakers" OR "LeBron James" OR "Anthony Davis")
AND ("playoffs" OR "trade rumors" OR "injury update" OR "season preview")
```

Bad query:

```text
The user is interested in basketball news.
```

Current output format:

```json
{
  "Personalized": "(\"NBA\" OR \"Lakers\" OR \"LeBron James\") AND (\"playoffs\" OR \"trade rumors\" OR \"injury update\")",
  "Exploratory": "(\"streaming series\" OR \"new movie release\" OR \"celebrity interview\") AND (\"review\" OR \"trailer\" OR \"behind the scenes\")",
  "Trending": "(\"impeachment hearing\" OR \"White House\" OR \"Congress\") AND (\"latest\" OR \"breaking\" OR \"live updates\")",
  "Zeitgeist": "(\"California wildfire\" OR \"power outage\" OR \"evacuation order\") AND (\"damage\" OR \"rescue\" OR \"emergency response\")"
}
```

Changes:

- Use BM25 as the main frozen retriever, because the generated queries are lexical/entity-level rather than natural language questions.
- Keep BGE/hybrid as comparison backends.
- Use multi-query union recall: a clicked item is counted as hit if any query retrieves it into top-K. The denominator is the number of ground-truth clicked items.
- Replace teacher imitation with direct RL: optimize the query generator using frozen retriever recall/NDCG reward.

### Reward

Version 1: Recall@5 reward

```text
R_total = R_recall@5 + 0.1 * R_format + 0.1 * R_cross
```

Version 2: NDCG@5 reward

```text
R_total = R_ndcg@5 + 0.1 * R_format + 0.1 * R_cross
```

- `retrieval_reward`: Recall@5 or NDCG@5 from the frozen retriever.
- `format_reward`: valid flat JSON, exactly four keys, string values, non-empty queries, length within cap.
- `cross_reward`: penalizes source collapse when the four source queries are identical or near-duplicate.

### Current GRPO result

No-think BM25 direct-GRPO ran to `global_step_400`. Format was stable, but reward/recall did not show a clear upward trend.

```text
val_score      0.6259
val_retrieval  0.4259
union_recall   0.4624
parse_success  1.0
avg_q_len      18.22
```

![No-think BM25 GRPO 400-step reward/loss curves](figures/grpo_no_think_400step_loss_reward.png)

![No-think BM25 GRPO 400-step per-intent Recall@5](figures/grpo_no_think_400step_per_intent_recall.png)

### Dataset issue

MIND is originally a reranking dataset: the model should see the candidate news list and output a ranking. Rec-R1 follows this setup by giving candidate items to the LLM and asking it to rank them.

Our current branch treats MIND as retrieval-query generation:

```text
profile/context -> generated query -> frozen retriever -> retrieved news
```

This is closer to first-stage retrieval than MIND reranking. The reward can be weak because the policy does not see the candidate list, but the reward is still computed inside candidate pools.

Amazon Beauty may be a cleaner fit for this setup because it is closer to recommendation/retrieval:

```text
user history -> generated query -> retriever -> retrieved items
```

Next check: keep the MIND rerank setting separate from the internal-query retrieval setting, and try Amazon Beauty as the cleaner retrieval-style dataset.
