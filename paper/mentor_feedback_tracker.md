# Pritom Akash 反馈追踪

## Abstract（9月3日 12:56pm）

| # | 原话 | 问题本质 | 改了什么 | 状态 |
|---|------|----------|----------|------|
| A1 | "The biggest gap is that our central finding isn't in it. The abstract describes what we built but never says that the gain comes from intent structure rather than path multiplicity." | Abstract 只说了 method，没说 finding；reviewer 看不到跟 ComiRec+Rec-R1 的区别 | 加了 "The central finding is that the gain comes from intent structure, not bare path multiplicity: a compute-matched baseline...trails by 58%" | ✅ 已改 |
| A2 | "Interpretability is doing a lot of work here — 'cannot be inspected, named, or presented per intent,' and 'human-readable.' But we never evaluate it." | Interpretability 没有评测（没有 user study，数字跟 gibberish query 一样） | 删掉了 "cannot be inspected, named, or presented per intent" 和 "human-readable"；全文不再把 interpretability 当卖点 | ✅ 已改 |
| A3 | "There are also no numbers anywhere. Not the 4× on Beauty, not the +41% on Exploratory." | 没有 headline figure，reviewer skim 抓不到重点 | 加了 "4× NDCG@10 over the trained single-query baseline on Beauty" 和 "Exploratory intent gains +41%" | ✅ 已改 |
| A4 | "At 276 words this is long for any venue — most abstracts land around 150–200." | 太长，头重脚轻 | 从 ~276 词缩到 ~175 词；砍掉了 reward 细节和重复的 method 描述 | ✅ 已改 |

## Introduction（9月3日 3:16pm）

### 1. RQ2 和 interpretability

| # | 原话 | 问题本质 | 改了什么 | 状态 |
|---|------|----------|----------|------|
| I1 | "RQ2 asks whether the decomposition can be effective 'while remaining interpretable,' and points to §4.1. But §4.1 gives qualitative examples rather than an evaluation, so the RQ doesn't have a section that answers it." | RQ2 没有对应的实验回答 | RQ2 改为 "Does the gain come from explicit intent structure or merely from running multiple retrieval paths (§5.2)?"；§5.2 有 Table 6 + MQ-RL controlled experiments 能真正回答 | ✅ 已改 |
| I2 | "The deeper issue is that readability isn't load-bearing anywhere in the paper. Every number we report would be unchanged if the policy emitted unreadable strings." | Readability 不是 load-bearing 的，不该当贡献 | 全文删掉了 interpretability/readability 作为卖点的表述 | ✅ 已改 |
| I3 | "I think we're conflating two properties...Being text-based is what genuinely separates us from multi-interest methods, and we already demonstrate its payoff in the transfer table." | 真正的 differentiator 是 text-basedness（能 transfer），不是 readability | Intro: "human-readable queries that reveal what each lane is searching for" → "the text-based formulation enables cross-catalog transfer without retraining"；Related work 同步替换 | ✅ 已改 |
| I4 | "If we want to keep readability at all, §4.1 already has the honest version of it — catalog field layout, 42% shorter — that's readability aiding error analysis, a claim we can defend." | §5.1 的 qualitative analysis 本身没问题，只是不该挂在 RQ 上 | §5.1 保留不动，但 RQ2 不再指向它；它变成纯 analysis，不承担回答 RQ 的责任 | ✅ 不需要改 |
| I5 | "at ICLR, 'interpretable' without a measurement attached tends to draw a cheap criticism that's hard to rebut in rebuttal." | 防守建议 | 全文去掉了 "interpretable" 这个词 | ✅ 已改 |

### 2. Contributions 缺 central finding

| # | 原话 | 问题本质 | 改了什么 | 状态 |
|---|------|----------|----------|------|
| I6 | "The contributions omit the paper's central finding...The conclusion says it: 'The central finding is that the gain comes from intent structure, not from bare path multiplicity.' ...the novelty argument is missing from both places a reviewer looks for it" | Central finding 没出现在 abstract 和 contributions 里，reviewer 会把论文归类为 method paper | Contributions 加了第3条："Controlled experiments isolating intent structure from path multiplicity: a compute-matched multi-query baseline without intent labels recovers only a fraction of the decomposition margin" | ✅ 已改 |

## 额外联动修改（非 Pritom 直接要求，但逻辑上必须同步）

| 位置 | 改了什么 | 原因 |
|------|----------|------|
| §5.2 正文 | 新加 "Compute-matched setting" 段落介绍 MQ-RL | 新 RQ2 指向 §5.2，原来只有温度采样和 zero-shot 两种 control，缺少最强的 compute-matched control |
| §5.2 末句 | "Both settings" → "All three settings" | 加了第三种 setting |
| Conclusion | "ablations that preserve..." → "both temperature-sampled multiplicity controls and a compute-matched MultiQuery-RL baseline..." | Conclusion 原来只提了温度采样 control，没提 MQ-RL |
| §4.1 Results 引用 | "(\msec{app:b2} reports sharper controls)" → "(\msec{sec:multiplicity} isolates this further)" | 正文 §5.2 已经包含 MQ-RL，不需要让读者翻 appendix |
| Related work "prompting" | "readable interface" → "text-based interface" | 跟 intro 对齐 |
| Related work "multi-interest" | "readable, per-intent queries rather than opaque latent vectors" → "per-intent queries through a pre-trained encoder rather than opaque latent vectors, and a single trained policy transfers across catalogs without retraining" | 用 transfer（有实验支撑）替代 readable（没有评测） |

## 未改 / 需要讨论

| 项目 | 说明 |
|------|------|
| experiment_summary.md / experiment_summary_zh.md | 还是旧的 RQ2 (Interpretability)，需要手动同步 |
| §5.1 Per-Intent Behavior 标题 | 保留不动。原来是 RQ2 的 landing section，现在是纯 analysis，内容本身 Pritom 认可（"the honest version"） |
| Figure 1 caption | 没有 interpretability 相关措辞，不需要改 |
