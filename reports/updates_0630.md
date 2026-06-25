# 进展汇报 — 6/24 → 6/30（教师生成策略：转向 target-based 蒸馏）

> **一句话**：核查代码发现旧教师"不看 target"的说法**不准确**（4 意图里有 2 个其实从 target 类目反构）；
> 据此新写了一个干净的 **target-based 蒸馏教师**——只喂 next-5 真实点击新闻 + 意图标签、不给 profile/context，
> 每条新闻产 3 个 div 的 query。已**设为默认**生成策略，旧的 input-based 教师保留为可切换备选。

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
- **输出**：为**每条新闻**产出 3 个 div（0.8 宽 / 0.5 中 / 0.2 窄）的检索 query。
- **反平凡抄袭**：教师看得到标题，但被硬性要求写"可泛化的那类新闻"的 query，**绝不照抄/复述标题**
  （student 永远看不到标题，抄了也学不会）。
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
  div 0.8: controversial police or security actions caught on video sparking public outrage
  div 0.5: transit authority faces backlash over excessive enforcement of minor rules
  div 0.2: BART apologizes to man handcuffed for eating sandwich on train platform
```
（div0.2 用了具体实体但仍是检索 query；div0.8 泛化成"那类新闻"。多意图新闻会同时进入它命中的每个意图。）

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

## 4. 状态与下一步

- ✅ 新教师写完 + smoke-test 通过；配置开关 + assembler 接入完成、双模式单测通过。
- ⏳ **未跑全量**：target cache 目前只有 2 条 smoke-test moment。跑全量
  `python src/gen_llm_queries_target.py`（~2,363 moment，调 Bedrock）后，再跑 `assemble_sft_verl.py`
  才会生成基于 target 的新训练集。
  - ⚠️ 注意：现在直接跑 assembler 会**覆盖 6/23 那份真实的 24,012 行训练 parquet**——必须先把全量 target
    教师跑出来再 assemble。
- ⏭️ 之后接 `updates_0623.md` §6 的路线：用新教师数据做（self-distill 兜底的）SFT warm-start，
  或直接进 GRPO RL（recall 当 reward）。

> 备注：`updates_0623.md` 的 pipeline 图 / §3 里"不抄 target"的旧表述，以及 B3 baseline 的 exploratory
> novel 类目（top-3 ⊖ profile top-5，也碰了一点 target）需要时可一并精确化；本期先把教师生成这条主线讲清。
