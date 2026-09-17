# BibTeX 逐条核对记录

核对日期：2026-09-17。范围：`paper/main.tex` 与 `paper/main.bib`。

共 54 条，正文引用 51 条；没有缺失或重复引用键。未引用的 3 条为 `reddy2022esci`、`ni2019justifying`、`cormack2009rrf`，也进行了核对。`main.tex` 未改动。

45 条已从指定论文的 arXiv 或会议官方页面取得原始 BibTeX，并直接用于 `main.bib`。9 条 ACM 官方导出均返回 HTTP 403，未取得标题匹配的 arXiv BibTeX；这 9 条原样保留，并明确标为未确认，不能宣称其与官方 bib 一样。没有根据搜索摘要、DOI 注册元数据或记忆自行拼装 BibTeX。

来源数量：`aclanthology.org`：7 条；`arxiv.org`：33 条；`proceedings.neurips.cc`：2 条；`proceedings.mlr.press`：2 条；`www.ijcai.org`：1 条。

只作了必要的格式处理：保持现有 citation key；将未转义 `&` 转为 `\&`，将 `S^3-Rec` 转为 `S$^3$-Rec`；将 `Hye-young Kim`、`Kuang-chih Lee` 分别写为等价的 `Kim, Hye-young`、`Lee, Kuang-chih`，避免 BibTeX 把小写连字号名字误当作姓氏前缀。没有增加、删除作者或自行补写 bibliographic 字段。每条的处理记录见 `audit.json`。

“与官方一致”指上述处理之后，整条内容与保存的官方导出逐字符一致。来源原始文本见 `sources.json`，改动前的完整文件见 `original.bib`。`verify.py` 可复验已下载的 45 条、未改的 9 条以及正文引用完整性。

## 需要区分的差异

- 作者的 `姓, 名` 与 `名 姓` 是等价的 BibTeX 写法，不算作者错误。大小写保护、字段引号、会议名称缩写和补充 DOI/URL 等，也不能单凭文字不同认定原条目造假。
- 已发表论文在会议导出不可访问时使用对应的 arXiv 官方条目，因此部分 `inproceedings`/`article` 改为 `misc`，会议名称、页码等随来源改变；没有把两套条目合并。
- 本次下载的 arXiv 官方 BibTeX：LangPTune 为 2025，E5 为 2024，Rec-R1 为 2026，P5 为 2023，ONCE 为 2023；这些差异反映所选来源版本，并不证明原来的发表年份错误。
- BPR 的 arXiv 官方条目为 2012，原条目为 UAI 2009；2009 是会议发表年份，2012 是该 arXiv 来源年份。当前采用 arXiv 原条目，未将年份手改为 2009。
- Rec-R1 的 [TMLR 官方论文](https://openreview.net/attachment?id=YBRU9MV2vE&name=pdf) 标明 2025 年发表；其当前 arXiv 官方 BibTeX 为 2026。OpenReview 导出受验证页面限制，当前采用 arXiv 原条目。
- MIND 多兴趣网络：原条目把 Huan Zhao 放在 Pipei Huang 前面，arXiv 官方条目为 Pipei Huang 在前。已按所选官方来源的作者顺序采用。
- Qwen3：原条目用 `others` 截断作者，官方导出列出完整作者名单；当前保留官方名单。
- TIGER：NeurIPS 官方导出作者字段使用 `Hulikal Keshavan, Raghunandan`、`Tran, Vinh`、`Chi, Ed`；原条目不同。已保留官方导出的写法并补齐官方页码、卷号、DOI 等。
- BLaIR 的 ACL 2026 与 MQ4CS 的 EACL 2026 条目确实能从 ACL Anthology 下载；原来的会议年份、页码、DOI 和 URL 可确认，不因 citation key 含旧年份而修改 key。

## 54 条逐项记录

| 引用键 | 正文引用 | 结果 | 差异或限制 | 来源 |
| --- | --- | --- | --- | --- |
| `mehrotra2019intent` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留；取得注册元数据，但不能据此确认与官方 bib 相同 | [出版页面](https://dl.acm.org/doi/10.1145/3308558.3313613) |
| `benedict2023intent` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留；取得注册元数据，但不能据此确认与官方 bib 相同 | [出版页面](https://dl.acm.org/doi/10.1145/3606375) |
| `shi2017intent` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留 | [出版页面](https://dl.acm.org/doi/10.1145/3019612.3019761) |
| `kapoor2015novelty` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留；取得注册元数据，但不能据此确认与官方 bib 相同 | [出版页面](https://dl.acm.org/doi/10.1145/2792838.2800172) |
| `loyola2017session` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留；取得注册元数据，但不能据此确认与官方 bib 相同 | [出版页面](https://dl.acm.org/doi/10.1145/3109859.3109917) |
| `lyu2024llmrec` | 是 | 已采用官方 BibTeX | 字段：address, doi, editor, month, publisher, title, url | [官方导出](https://aclanthology.org/2024.findings-naacl.39.bib) |
| `liu2024once` | 是 | 已采用官方 BibTeX | inproceedings → misc；年份 2024 → 2023（来源版本不同）；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2305.06566) |
| `wongso2025genup` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2410.20643) |
| `li2023gpt4rec` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2304.03879) |
| `acharya2025gloss` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2506.01910) |
| `lin2025recr1` | 是 | 已采用官方 BibTeX | article → misc；年份 2025 → 2026（来源版本不同）；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2503.24289) |
| `gao2024langptune` | 是 | 已采用官方 BibTeX | article → misc；年份 2024 → 2025（来源版本不同）；字段：archiveprefix, author, eprint, journal, primaryclass, url | [官方导出](https://arxiv.org/bibtex/2410.18870) |
| `wang2025lettingo` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2506.18309) |
| `elkishky2023knnembed` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, doi, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2205.06205) |
| `wu2024gpr4dur` | 是 | 已采用官方 BibTeX | 字段：booktitle, doi, editor, publisher, title, url, volume | [官方导出](https://proceedings.neurips.cc/paper_files/paper/25967-/bibtex) |
| `kieu2025pnrllm` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2504.20452) |
| `shao2024deepseekmath` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2402.03300) |
| `yang2025qwen3` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2505.09388) |
| `zhang2025qwen3emb` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2506.05176) |
| `wu2020mind` | 是 | 已采用官方 BibTeX | 字段：address, booktitle, doi, editor, month, publisher, url | [官方导出](https://aclanthology.org/2020.acl-main.331.bib) |
| `reddy2022esci` | 否 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2206.06588) |
| `ni2019justifying` | 否 | 已采用官方 BibTeX | 字段：address, doi, editor, month, publisher, url | [官方导出](https://aclanthology.org/D19-1018.bib) |
| `jarvelin2002cumulated` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留 | [出版页面](https://dl.acm.org/doi/10.1145/582415.582418) |
| `hou2024blair` | 是 | 已采用官方 BibTeX | 字段：address, editor, isbn, month, publisher | [官方导出](https://aclanthology.org/2026.acl-long.147.bib) |
| `kang2018sasrec` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, url | [官方导出](https://arxiv.org/bibtex/1808.09781) |
| `sun2019bert4rec` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/1904.06690) |
| `klenitskiy2023dross` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, doi, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2309.07602) |
| `xiao2024bge` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2309.07597) |
| `wang2022e5` | 是 | 已采用官方 BibTeX | article → misc；年份 2022 → 2024（来源版本不同）；字段：archiveprefix, author, eprint, journal, primaryclass, url | [官方导出](https://arxiv.org/bibtex/2212.03533) |
| `cen2020comirec` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, url | [官方导出](https://arxiv.org/bibtex/2005.09347) |
| `li2019mind` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, url | [官方导出](https://arxiv.org/bibtex/1904.08030) |
| `shi2023mip` | 是 | 已采用官方 BibTeX | 字段：abstract, booktitle, editor, month, pdf, publisher, series, title, url, volume | [官方导出](https://proceedings.mlr.press/v202/shi23b.html) |
| `nguyen2026bach` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2607.08107) |
| `li2025multiinterest` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, url | [官方导出](https://arxiv.org/bibtex/2506.15284) |
| `jiang2025urm` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, url | [官方导出](https://arxiv.org/bibtex/2502.03041) |
| `abbasiantaeb2026mq4cs` | 是 | 已采用官方 BibTeX | 字段：address, booktitle, editor, isbn, month, publisher | [官方导出](https://aclanthology.org/2026.eacl-long.383.bib) |
| `korikov2024multiaspect` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2408.00878) |
| `zhang2019fdsa` | 是 | 已采用官方 BibTeX | 字段：booktitle, doi, month, publisher, url | [官方导出](https://www.ijcai.org/proceedings/2019/bibtex/600) |
| `zhou2020s3rec` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, doi, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2008.07873) |
| `rajput2023tiger` | 是 | 已采用官方 BibTeX | 字段：author, booktitle, doi, editor, eprint, pages, publisher, url, volume | [官方导出](https://proceedings.neurips.cc/paper_files/paper/22551-/bibtex) |
| `hou2025actionpiece` | 是 | 已采用官方 BibTeX | 字段：abstract, author, booktitle, editor, eprint, month, pdf, publisher, series, title, url, volume | [官方导出](https://proceedings.mlr.press/v267/hou25f.html) |
| `geng2022p5` | 是 | 已采用官方 BibTeX | inproceedings → misc；年份 2022 → 2023（来源版本不同）；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2203.13366) |
| `yue2023llamarec` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2311.02089) |
| `li2023e4srec` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, eprint, journal, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2312.02443) |
| `rendle2009bpr` | 是 | 已采用官方 BibTeX | inproceedings → misc；年份 2009 → 2012（来源版本不同）；字段：archiveprefix, author, booktitle, eprint, pages, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/1205.2618) |
| `hidasi2016gru4rec` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, primaryclass, url | [官方导出](https://arxiv.org/bibtex/1511.06939) |
| `jannach2024intentsurvey` | 是 | 已采用官方 BibTeX | article → misc；字段：archiveprefix, author, doi, eprint, journal, number, pages, primaryclass, url, volume | [官方导出](https://arxiv.org/bibtex/2406.16350) |
| `choi2024miasrec` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, doi, eprint, pages, primaryclass, url | [官方导出](https://arxiv.org/bibtex/2405.00986) |
| `desai2026inspire` | 是 | 已采用官方 BibTeX | inproceedings → misc；字段：archiveprefix, author, booktitle, eprint, primaryclass, title, url | [官方导出](https://arxiv.org/bibtex/2606.23889) |
| `cormack2009rrf` | 否 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留；取得注册元数据，但不能据此确认与官方 bib 相同 | [出版页面](https://dl.acm.org/doi/10.1145/1571941.1572114) |
| `gao2023hyde` | 是 | 已采用官方 BibTeX | 字段：address, booktitle, doi, editor, month, publisher, title, url | [官方导出](https://aclanthology.org/2023.acl-long.99.bib) |
| `wang2023query2doc` | 是 | 已采用官方 BibTeX | 字段：address, doi, editor, month, publisher, title, url | [官方导出](https://aclanthology.org/2023.emnlp-main.585.bib) |
| `carbonell1998mmr` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留 | [出版页面](https://dl.acm.org/doi/10.1145/290941.291025) |
| `santos2010xquad` | 是 | 未确认官方 BibTeX 一致 | ACM 导出 403；原条目保留；取得注册元数据，但不能据此确认与官方 bib 相同 | [出版页面](https://dl.acm.org/doi/10.1145/1772690.1772780) |

## ACM 未确认条目的辅助证据

`unresolved_sources.json` 保存每条 ACM 导出的请求地址、HTTP 状态以及取得的出版方注册元数据。注册元数据仅用于辅助核对，未转换或手工组装成 `main.bib` 条目。

## 验证

- `python paper/bib_audit/verify.py`：逐条验证官方原文一致性、未确认条目原样保留、54 个键与 51 个正文引用，以及 `main.tex` 的 SHA-256。
- `latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/tmp/intentq-bib-audit-build main.tex`（在 `paper` 目录执行）：通过，生成 23 页 PDF；最终日志无未定义引用，BibTeX 无错误或警告。
- 输出文件：`/tmp/intentq-bib-audit-build/main.pdf`；编译日志：`/tmp/intentq-bib-audit-build/main.log`、`main.blg`。
