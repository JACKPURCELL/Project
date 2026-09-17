\documentclass{article} % For LaTeX2e
\usepackage{iclr2027_conference,times}

% Shared packages and notation; load before amsthm to preserve its proof environment.
\input{prestuff.tex}

\usepackage{hyperref}
\usepackage{url}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{xspace}
\usepackage{amssymb}
\usepackage{multirow}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{wrapfig}
\usepackage{amsthm}
\usepackage{colortbl}
\definecolor{hlrow}{RGB}{255,230,230}
\definecolor{hlblue}{RGB}{220,235,255}
\newcommand{\pct}[1]{\,{\scriptsize, #1\%}}
\newtheorem{observation}{Observation}

\newcommand{\sys}{{\sc Intent-Q}\xspace}


\title{Intent-Q: Reinforced Query Generation for \\ Decomposed Multi-Intent Retrieval}

% Authors are hidden while \iclrfinalcopy remains commented out.
\author{Anonymous authors \\ Affiliation \\ \texttt{email}}

%\iclrfinalcopy % Uncomment for camera-ready version, but NOT for submission.
\begin{document}

\maketitle

\begin{abstract}
A recommendation context can support several plausible intents for the next interaction, while which one will drive that interaction is unknown when the query is written. Retrieval-based recommendation nonetheless compresses these possibilities into one generated query scored by a frozen dense retriever, and one embedding cannot align maximally with distinct intent regions. Where that compromise pushes a relevant item below the served cutoff, the retrieval no longer surfaces it. We present \sys, which gives each predefined intent its own generated query and its own retrieval from one shared ${\le}4$B policy, and rewards only the lane that the observed behavior identifies during GRPO training. Explicit structure, not path count, is what pays: on Beauty's full catalog of $43{,}982$ products, a compute-matched multi-query policy without intent labels reaches NDCG@10 of $0.0200$ against $0.0361$ for label-free \sys ($0.0473$ against $0.0580$ at NDCG@100). On MIND, whose impressions hold two dozen candidates, the margin is much smaller. Round-robin serves the lanes with no observed-intent annotation; the pipeline replicates on four further datasets and transfers across related catalogs without retraining.
\end{abstract}

\section{Introduction}
\label{sec:intro}

Retrieval-based recommendation increasingly relies on a language model to generate a natural-language query, which a frozen dense retriever embeds to score the catalog~\citep{li2023gpt4rec,acharya2025gloss,lin2025recr1}. The context such a system sees, however, rarely determines one next step.

A shopper who has just bought a foundation may be replenishing it, extending the look, or returning to a familiar brand, and nothing in the visible history settles which interpretation will drive the next interaction. At query time these remain plausible retrieval objectives rather than an observed intent label.

A single query must therefore compress several plausible retrieval directions into one embedding. Observation~\ref{obs:compromise} formalizes that compromise: unless the intent centers coincide, one unit embedding cannot align maximally with all of them, and the wording of the query faces the same trade-off (Figure~\ref{fig:overview}\,a). What the compromise costs in ranking is not settled by the geometry, since a target's rank depends on every competing catalog item. But where it leaves a relevant item below the cutoff at which recommendations are served, that retrieval direction fails to surface the item at all, and whether decomposing the retrieval direction improves on a single query is the first thing we test.

The natural remedy is to issue several queries, much as multi-interest recommenders serve distinct interests through independent retrievals, though with latent embeddings over fixed item IDs~\citep{li2019mind,cen2020comirec,wu2024gpr4dur}, while retrieval-grounded RL~\citep{acharya2025gloss,lin2025recr1,gao2024langptune} optimizes wording but keeps one direction. Path count alone, however, does not tell a policy what the several paths are \emph{for}. Temperature sampling can produce several texts but gives them no stable semantic responsibilities, while a multi-query policy trained against a fused list receives one shared advantage for all of its queries and therefore no path-specific credit about which retrieval objective each query should serve. Naming the paths breaks this symmetry by giving each path a semantic role and, crucially during training, enabling lane-specific reward assignment: once a lane stands for a declared intent, the observed behavior identifies which lane should have produced the target, and that row's reward goes there. Holding the base model, GRPO budget, and path count fixed, removing explicit intent structure and its associated lane-specific reward assignment reduces NDCG@10 from $0.0361$ to $0.0200$ on Beauty (\msec{sec:labelfree}).

\begin{figure}[t]
\centering
\includegraphics[width=0.95\textwidth]{figs/overview.pdf}
\caption{Overview of \sys. (a)~A single query embedding compromises between distinct intent regions. (b)~Rule-derived intent labels route retrieval rewards to train the shared query policy. (c)~Inference retrieves independently for each predefined intent and fuses the lists without observed-intent annotations. Queries and rankings are illustrative.}
\label{fig:overview}
\end{figure}

In \sys (Figure~\ref{fig:overview}), a single shared ${\le}4$B policy generates one query per intent through separate forward passes, each driving an independent retrieval against the frozen encoder. GRPO trains the policy with intent-specific ranking rewards; for large catalogs, where truncated NDCG returns zero for most rollouts, we add a continuous global-rank term that stays informative at every position. Observation~\ref{obs:compromise} motivates independent retrieval directions but does not predict ranking gains, which depend on the catalog and are tested empirically.

Intent categories and labeling rules are hand-designed once per domain and applied offline to observed behavior, never at request time; since the active intent is unobservable there, inference conditions the policy on each predefined intent in turn, and round-robin interleaves the resulting lists without observed-intent annotations, score combination, or tuned constants. How much the decomposition is worth depends on the task, and we report the limit as well as the favorable case: on MIND, where an impression has already narrowed the pool to a couple of dozen articles, the aggregate margin is much smaller than on Beauty's full catalog of tens of thousands of items.

Three questions structure our experiments. \textbf{RQ1}: Does per-intent decomposition improve retrieval over a single-query formulation under label-free serving (\msec{sec:labelfree})? \textbf{RQ2}: Does retrieval-grounded training improve intent-conditioned retrieval beyond carefully prompted zero-shot decomposition (\msec{sec:diagnostics})? \textbf{RQ3}: Does the gain come from explicit intent structure rather than simply issuing more retrieval queries (\msec{sec:labelfree}, \msec{app:structure-controls})?

Our main contributions are:
\begin{itemize}[leftmargin=1.5em,itemsep=1pt,topsep=1pt,parsep=0pt]
\item A per-intent GRPO pipeline in which each lane receives its own retrieval and its own reward, paired with a global-rank term that keeps the reward informative across the full catalog, motivated by the single-embedding compromise of Observation~\ref{obs:compromise}.
\item Controlled comparisons at fixed path count: a compute-matched multi-query policy without intent structure trails label-free \sys, showing that additional retrieval paths alone do not account for the gain.
\item Controlled training-free comparisons showing that GRPO improves the same-base, carefully prompted intent lanes beyond zero-shot decomposition, together with analysis showing that the learned specialization is functional rather than geometric (\msec{sec:diagnostics}, \msec{sec:lane-geometry}, \msec{sec:functional-cases}).
\item Consistent ranking gains on Amazon Beauty and MIND, replication on four further datasets, and transfer across related catalogs without retraining.
\end{itemize}

\section{Related Work}
\label{sec:related}

\textbf{Text-based retrieval for recommendation.} Prompting methods~\citep{lyu2024llmrec,liu2024once} expand item descriptions or summarize histories, while supervised fine-tuning~\citep{wongso2025genup} learns from target text. GPT4Rec~\citep{li2023gpt4rec} generates hypothetical item titles for BM25 retrieval; GLoSS~\citep{acharya2025gloss} adapts generation using semantic-search feedback. Rec-R1~\citep{lin2025recr1} establishes a general framework for optimizing LLM outputs with GRPO using ranking feedback from a fixed black-box recommender. Its sequential-recommendation formulation generates one next-item description from history. \sys assigns separate retrieval objectives to multiple behavioral intents within the same context. Other methods optimize textual user profiles~\citep{gao2024langptune,wang2025lettingo}, aggregating preferences into one profile without giving individual intents separate retrieval paths.

\textbf{Multi-interest representation.} In the ID-based paradigm, multi-interest methods~\citep{li2019mind,cen2020comirec,shi2023mip,nguyen2026bach,elkishky2023knnembed,wu2024gpr4dur,choi2024miasrec} learn multiple latent user embeddings, each retrieving candidates independently; a recent survey~\citep{li2025multiinterest} catalogues the growing line. This body of work shows the value of serving distinct interests through independent retrievals and is the structural inspiration for \sys. However, these representations are implicit and typically learned over a fixed set of item IDs, limiting direct transfer across catalogs.

\textbf{Intent-aware retrieval.} Modelling why a user visits a service is a well-established concern~\citep{jannach2024intentsurvey}. Explicit session-level intent taxonomies have been built from surveys or clickstreams for music~\citep{mehrotra2019intent,kapoor2015novelty}, video streaming~\citep{benedict2023intent}, and e-commerce~\citep{shi2017intent,loyola2017session}, with the detected intent serving as a context signal for satisfaction prediction or algorithm selection. All identify a single active intent per session and use it to modulate one scoring function rather than spawning separate retrieval paths. In e-commerce search, INSPIRE~\citep{desai2026inspire} augments queries with structured intent attributes extracted by an LLM and distilled into a lightweight student, yet retrieval still issues a single embedding per request.

\textbf{Query reformulation and result diversification.} Rewriting or expanding a request before retrieval, through a hypothetical document~\citep{gao2023hyde} or a pseudo-answer~\citep{wang2023query2doc}, enriches one retrieval direction rather than splitting it; diversification~\citep{carbonell1998mmr,santos2010xquad} re-orders one candidate list to cover distinct subtopics, whereas \sys produces distinct lists by construction and reads them in turn (\msec{sec:labelfree}).

\textbf{Multi-query decomposition for retrieval.} MQ4CS~\citep{abbasiantaeb2026mq4cs} decomposes a conversational request into aspect queries, and Aspect Fusion~\citep{korikov2024multiaspect} extracts conjunctive requirements from a query and aggregates review evidence to find items satisfying them jointly. Both start from an expressed information need and divide it into aspects. \sys instead addresses next-item recommendation from behavioral context: its decomposition represents different possible motivations for the next interaction, each an independent retrieval objective, and an item need not satisfy them all. Independent retrieval and list fusion are shared components; the object and purpose of decomposition differ. Multi-path retrieval also appears in industrial candidate generation~\citep{jiang2025urm}.

\sys interprets the same history through predefined behavioral intents (Complementary seeks items that extend recent purchases, Brand-loyalty items from familiar brands), each with its own query and retrieval path, and rule-derived labels route ranking rewards to train them within a shared policy.


\section{Intent-Q}
\label{sec:method}

We now describe \sys, which addresses the single-embedding compromise by decomposing each request into explicit intents, generating one text query per intent, and training the shared policy end-to-end with per-intent retrieval reward.

\subsection{Setup and independent retrieval}

Let $c$ denote the request context (interaction history, current session, and task-specific signals), $X$ a catalog of $N$ items, and $E$ a frozen text encoder onto $\mathbb{S}^{d-1}$. A policy $\pi$ produces free-form text; the retriever ranks every item $x$ by $\mathrm{sim}(q,x) = \langle E(q), E(x)\rangle$, giving $x$ the rank
\begin{equation}
\label{eq:rank}
r(x \mid q) \;=\; 1 + \big|\{\, x' \in X : \mathrm{sim}(q, x') > \mathrm{sim}(q, x) \,\}\big|.
\end{equation}
The conventional formulation generates a single $q = \pi(c)$ and returns the top-$k$ set $S_k(q)$. \sys instead takes an intent set $I = \{i_1,\dots,i_m\}$ and generates
\begin{equation}
q_j = \pi(c, i_j), \qquad j = 1, \dots, m,
\end{equation}
ranking the catalog independently under each $q_j$ and serving $\bigcup_j S_k(q_j)$, up to $mk$ items. The policy weights are shared, but each intent receives its own forward pass, query, retrieval, and reward (Figure~\ref{fig:overview}\,b), so nothing forces the $m$ rankings into a common neighborhood.

\textbf{The compromise of one query.} We characterize the geometry with a surrogate objective that maximizes weighted similarity to intent centers.

\begin{observation}[Single-embedding compromise]
\label{obs:compromise}
Let the items relevant to intent $i_j$ concentrate around $u_j \in \mathbb{S}^{d-1}$, and let $w \in \Delta^{m-1}$ weight the plausible intents. Assume $\bar{u}=\sum_j w_j u_j \ne 0$. Among all unit embeddings, the query embedding maximizing weighted similarity to the intent centers is
\begin{equation}
z^{\star} = \mathop{\arg\max}_{z\in\mathbb{S}^{d-1}} \sum_j w_j\langle z,u_j\rangle
= \frac{\bar{u}}{\|\bar{u}\|}.
\end{equation}
It delivers to intent $i_j$ the similarity
\begin{equation}
\label{eq:deficit}
\langle z^{\star}, u_j \rangle = 1 - \delta_j, \quad \delta_j \ge 0,
\end{equation}
where $\delta_j = 0$ for all $j$ iff $u_1 = \cdots = u_m$. In the same unconstrained embedding space, separate embeddings $z_j=u_j$ attain similarity $1$ to every intent's own center.
\end{observation}

\begin{proof}
The objective is $\langle z,\bar{u}\rangle \le \|\bar{u}\|$ by Cauchy--Schwarz, with equality at $z=\bar{u}/\|\bar{u}\|$. Two unit vectors have inner product $1$ iff they coincide, which gives the condition for all deficits to vanish. If $\bar{u}=0$, every unit embedding ties under the weighted objective, so there is no unique optimum.
\end{proof}

We state this as an observation rather than a theorem: it is a one-line consequence of Cauchy--Schwarz, and it describes a similarity compromise rather than a universal optimum for retrieval quality. A query can align fully with one center, but cannot attain unit similarity to distinct centers simultaneously. Text generation further restricts the attainable embeddings, so separate queries need not realize $E(q_j)=u_j$ exactly. Nor does a similarity deficit alone imply a rank loss: Equation~\ref{eq:rank} depends on the target's score relative to every competing catalog item, all of which can change with the query. The comparison is also not budget-matched, since $m$ embeddings return up to $mk$ items; we treat it as motivation, not as an argument about ranking quality at a fixed return size. \sys gives each intent an independent retrieval direction; the experiments test whether that freedom improves target ranks.

\subsection{Offline intent construction and inference}

Intent categories and labeling rules are hand-designed, rather than learned by an intent-discovery model or assigned manually to individual examples; labels are then generated automatically by applying the rules offline to observed behavior and item metadata. A task signal (e.g.\ global popularity, entity burst, category transition) proposes a candidate intent; the user history classifies the actual click or purchase; each candidate is checked for support and a clear interpretation; and a row of (context, intent, target item) is emitted. The observed target assigns supervision, while the query context contains only information available before that event. The policy learns intent-conditioned query generation; the taxonomy and rules remain fixed. Because rules are applied independently, $28.6\%$ of Beauty and $40.8\%$ of MIND test samples fire more than one rule; Table~\ref{tab:intent-dist} reports the resulting shares.


At serving time the future event is unknown: the system conditions generation on each predefined intent and runs all $m$ retrievals, without an annotation of the request's active intent, and fuses the lists when a single ranking is required. We use \emph{label-free} for this absence of an observed-intent annotation; the fixed intent names and descriptions remain in the query prompts. The intent set is a design choice made once, not a per-request classifier.

\subsection{GRPO training}

\textbf{Objective.} The query policy is Qwen3-4B-Instruct~\citep{yang2025qwen3} and the retriever is Qwen3-Embedding-4B~\citep{zhang2025qwen3emb}, frozen throughout. The desired query text is latent (we know which item should rank highly but not which wording achieves it), so we optimize the policy with GRPO~\citep{shao2024deepseekmath} against scalar retrieval rewards. A training row is a triple $(c, i, x^{\star})$; only the activated intent lane is scored, so the objective is
\begin{equation}
\label{eq:objective}
J(\theta) = \mathbb{E}_{(c, i, x^{\star}) \sim \mathcal{D}} \; \mathbb{E}_{q \sim \pi_\theta(\cdot \mid c, i)} \big[ R(q, x^{\star}) \big].
\end{equation}
The other $m{-}1$ lanes are not evaluated for reward and are excluded from the update for that row, because the observed behavior gives them no target. They are not treated as negative examples. The assignment need not be unique: an interaction that satisfies several rules contributes one training row per rule, each updating only its own lane, so the supervision keeps the plausible intents a context supports rather than collapsing them to a single label.


\textbf{Group normalization.} For each row we sample $G$ rollouts from $\pi_{\theta_{\mathrm{old}}}$ and normalize rewards inside the group:
\begin{equation}
\label{eq:advantage}
\hat{A}_g = \frac{R_g - \mathrm{mean}(R_{1:G})}{\mathrm{std}(R_{1:G}) + \epsilon}.
\end{equation}
The clipped surrogate is $\mathbb{E}\big[\tfrac{1}{G}\sum_g \tfrac{1}{|q^{(g)}|}\sum_t \min(\rho_{g,t}\hat{A}_g,\,\mathrm{clip}(\rho_{g,t},1{\pm}\varepsilon)\hat{A}_g)\big] - \beta\,\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}})$. Group normalization divides out the per-row scale, so rows of very different difficulty produce comparably sized updates.

\subsection{Dense retrieval reward}

With one relevant item per row, truncated NDCG~\citep{jarvelin2002cumulated} at cutoff $k$ reduces to $\mathrm{NDCG@}k(r) = \mathbb{1}[r \le k] / \log_2(1{+}r)$. Setting $k$ to the catalog size removes the zero region but not the problem: $1/\log_2(1{+}r)$ compresses the tail so severely that its sensitivity $|\partial/\partial r| \propto 1/\bigl(r\,\log_2^2 r\bigr)$ is negligible there. On Beauty ($N{=}43{,}982$), improving from rank $30{,}000$ to $20{,}000$ changes NDCG@$N$ by only $0.003$, against $0.23$ under a linear measure, so for a GRPO group whose rollouts all land in the tail the normalized advantage (Eq.~\ref{eq:advantage}) is dominated by noise.

We therefore pair the truncated metric with a linear global-rank term:
\begin{equation}
\label{eq:grank}
\mathrm{grank}(r) = 1 - \frac{r-1}{N-1},
\end{equation}
which maps rank $1$ to $1$ and the last position to $0$ with constant slope $1/(N{-}1)$. The terms are complementary: in the tail grank is $80$--$160\times$ more sensitive than the log-compressed NDCG, while at the head NDCG@$k$ is ${\sim}500\times$ more sensitive and supplies the discrimination the reported metric requires. The combined reward is
\begin{equation}
\label{eq:reward}
R(q, x^{\star}) = 0.6\,\mathrm{NDCG@}k(r) + 0.4\,\mathrm{grank}(r) + \lambda\,\mathrm{format}(q), \qquad r = r(x^{\star} \mid q),
\end{equation}
where $0.6/0.4$ are fixed across all datasets and $\lambda \in [0.01,0.02]$ penalises malformed output. We keep $k$ aligned with the evaluation cutoff ($10$ on MIND, $500$ on the full-catalog tasks) rather than setting $k{=}N$, so the truncated term rewards exactly the ranking region the metric scores. \msec{sec:reward-analysis} ablates the global-rank term.

\section{Experiments}
\label{sec:experiments}

We evaluate next-purchase retrieval on Amazon Beauty against the full catalog of $43{,}982$ products~\citep{hou2024blair}, and news recommendation on MIND within impressions of ${\sim}23$ candidate articles~\citep{wu2020mind}. Inputs contain only context available before the held-out purchase or click. We first compare final rankings under label-free serving, then use held-out intent labels for lane-level diagnostics.

\subsection{Main Label-Free Results}
\label{sec:labelfree}

At inference the active intent is unobserved. \sys generates and retrieves for all $m$ predefined intents, then serves one ranking without an observed-intent annotation. We use round-robin, taking each lane's next item not already contributed by another lane:
\begin{equation}
\label{eq:roundrobin}
\pi = \big(x^{(1)}_1, \ldots, x^{(m)}_1,\ x^{(1)}_2, \ldots, x^{(m)}_2,\ \ldots\big),
\qquad
x^{(j)}_t = \text{lane } j\text{'s } t\text{-th item not already in } \pi.
\end{equation}
The rule uses no weights, scores, or tuned constants; the fixed intent descriptions remain in the query prompts. Single-query methods already return one ranking, while MultiQuery-RL is scored after its own label-free fusion. Table~\ref{tab:labelfree} therefore reports system-level results rather than oracle-routed lane scores.

\begin{table}[ht]
\caption{Main system-level results under label-free serving. \sys produces multiple ranked lists and is evaluated after round-robin fusion; single-query methods require no fusion. Published methods are included as external references. A dash denotes an unavailable value.}
\label{tab:labelfree}
\centering
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lccc}
\toprule
& \multicolumn{2}{c}{Beauty} & MIND \\
\cmidrule(lr){2-3}\cmidrule(l){4-4}
Method & NDCG@10 & NDCG@100 & NDCG@10 \\
\midrule
\multicolumn{4}{l}{\textit{Single-query formulations}} \\
No generation (concat-ctx) & 0.0085 & 0.0198 & 0.4135 \\
Single query (zero-shot) & 0.0183 & 0.0317 & --- \\
Trained single query & 0.0204 & 0.0334 & 0.4371 \\
\midrule
\multicolumn{4}{l}{\textit{Ours}} \\
\rowcolor{hlrow} \sys (label-free fused) & \textbf{0.0361} & \textbf{0.0580} & \textbf{0.4596} \\
\midrule
\multicolumn{4}{l}{\textit{External published references}} \\
Rec-R1~\citep{lin2025recr1} & 0.0338 & --- & --- \\
PNR-LLM~\citep{kieu2025pnrllm} & --- & --- & 0.435 \\
\bottomrule
\end{tabular}
\end{table}

\textbf{System-level gains (RQ1).} On Beauty, \sys reaches NDCG@10 of $0.0361$ against $0.0204$ for the trained single query ($+77\%$), and NDCG@100 of $0.0580$ against $0.0334$ ($+74\%$). Absolute scores are small because each request holds one positive among ${\sim}44$k products. On MIND, the label-free gain is smaller: $0.4596$ against $0.4371$ at NDCG@10, a margin of about $0.0225$ ($+5\%$). An impression of ${\sim}23$ candidates leaves less room for decomposition to change the final ordering than full-catalog retrieval. Thus RQ1 is positive on both tasks, with a much larger effect in full-catalog retrieval. Round-robin requires no observed-intent annotation or tuned constant; alternative fusion strategies are reported in \msec{app:a1}.

\begin{table}[ht]
\caption{Matched structural control for RQ3. MultiQuery-RL and \sys use the same base model, GRPO budget, and number of query/retrieval paths. MultiQuery-RL removes predefined intent roles and trains its queries against the fused result; \sys uses named intent lanes with lane-specific credit assignment. All numbers are label-free system-level results.}
\label{tab:matched-control}
\centering
\footnotesize
\setlength{\tabcolsep}{7pt}
\begin{tabular}{lccc}
\toprule
& \multicolumn{2}{c}{Beauty} & MIND \\
\cmidrule(lr){2-3}\cmidrule(l){4-4}
Method & NDCG@10 & NDCG@100 & NDCG@10 \\
\midrule
MultiQuery-RL & 0.0200 & 0.0473 & 0.409 \\
\rowcolor{hlrow} \sys (label-free fused) & \textbf{0.0361} & \textbf{0.0580} & \textbf{0.4596} \\
\bottomrule
\end{tabular}
\end{table}

\textbf{Explicit structure at fixed path count (RQ3).} MultiQuery-RL is a matched control rather than a published external baseline. Its prompt asks for ``four different retrieval descriptions covering four different aspects,'' but without persistent intent identities; one fused reward supplies the shared training signal. Table~\ref{tab:matched-control} therefore asks a narrower question than Table~\ref{tab:labelfree}: given the same multi-query budget, does explicit intent structure add value beyond generic multi-query generation? Label-free \sys exceeds the control on Beauty ($0.0361$ against $0.0200$ at NDCG@10; $0.0580$ against $0.0473$ at NDCG@100) and MIND ($0.4596$ against $0.409$). Path multiplicity alone therefore does not account for the gain. We treat semantic roles and lane-specific reward assignment jointly as \emph{intent structure}, since lane identity enables target-specific credit assignment; this comparison does not isolate their individual effects. Additional multi-query controls are in \msec{app:structure-controls}.

\textbf{Why this control matters.} The comparison is not one query against four: both MultiQuery-RL and \sys issue four retrievals. It is four \emph{exchangeable} paths against four \emph{identified} paths. On Beauty, MultiQuery-RL ends essentially where the trained single query starts ($0.0200$ versus $0.0204$) despite the extra retrievals, so multiplicity by itself buys almost nothing at NDCG@10. The improvement appears only when the paths have stable semantic responsibilities that make path-specific credit possible.

\textbf{Published references.} Published methods answer a different question: whether the final system is competitive with prior work. Label-free \sys is at the level of the reported Rec-R1 and PNR-LLM results in Table~\ref{tab:labelfree}; these external numbers are not the mechanism-isolation experiment above. The Beauty difference from Rec-R1 is close to our measurement tie band (\msec{app:a3}). On the standard 2014 Amazon benchmarks, \sys matches or exceeds the size-matched GLoSS-3B on all six reported R@5/N@5 comparisons across Beauty, Toys, and Sports; we report the full comparison with GLoSS and standard sequential recommenders in \msec{app:amazon2014}.

\textbf{Replication.} The same label-free comparison remains positive on Video Games, Clothing, Sports, and Steam at both NDCG@10 and NDCG@100, while a Beauty-trained policy transfers to Clothing and Sports without retraining. We keep these as supporting evidence rather than a separate main-text question; full results and transfer analysis are in \msec{app:generalization}.

\textbf{Retriever robustness.} The learned queries are not tied to the encoder used for training. Re-encoding the same Beauty queries with bge-base and e5-large gives NDCG@10 of $0.0345$ and $0.0344$, close to $0.0361$ with Qwen3-Embedding-4B. The learned decomposition therefore transfers across general-purpose embedding spaces rather than relying on one retriever's quirks (\msec{app:g2}).

\subsection{Per-Intent Diagnostic Analysis}
\label{sec:diagnostics}
\label{sec:beauty}
\label{sec:mind}

To understand the aggregate gains in \msec{sec:labelfree}, we next use the rule-derived held-out intent only as a diagnostic routing signal. These are not serving results. A per-intent policy is scored using the corresponding lane; the trained single query is scored on the same intent-defined subset. Because the rules read the target, absolute scores are not comparable across lanes: Brand-loyalty, for example, identifies targets whose brands occur in history. We therefore use within-lane comparisons to ask RQ2 at fixed semantic responsibility, so fusion does not confound what training changes.

\textbf{Training-free counterpart (RQ2).} The zero-shot per-intent Qwen arm is the training-free counterpart of \sys: it uses the same predefined intent structure and carefully designed prompts, but no GRPO optimization. This is the direct test of what retrieval-grounded training adds beyond prompt engineering. Sonnet supplies a stronger zero-shot generator under the same per-intent setting.

\textbf{Beauty.}
The input is the shopper's purchase history before time $t$, with the next purchase held out. Four behavioral intents are defined offline: \emph{Personalized} (target fine category recurs in history), \emph{Complementary} (recent purchases predict the target category with ${\ge}2\times$ transition lift), \emph{Trending} (target fine category is among recent top sellers), and \emph{Brand-loyalty} (target brand appears in history). Complementary and Brand-loyalty replace a generic Exploratory intent that lacked an independent behavioral signal on this domain.

\begin{table}[ht]
\caption{Beauty oracle-routed diagnostics (NDCG@10). Columns use intent-defined held-out subsets; multi-lane arms are routed to that intent. These are diagnostic scores, not label-free serving results.}
\label{tab:beauty}
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcccc}
\toprule
Method & Pers. & Compl. & Trending & Brand-loyalty \\
\midrule
Trained single query & 0.0134 & 0.0160 & 0.0130 & 0.0565 \\
Base per-intent (zero-shot) & 0.0234 & 0.0048 & 0.0084 & 0.0507 \\
Sonnet per-intent (zero-shot) & 0.0306 & 0.0105 & 0.0091 & 0.0460 \\
\midrule
\rowcolor{hlrow} \sys (trained per-intent) & \textbf{0.0319} & \textbf{0.0325} & \textbf{0.0195} & \textbf{0.0908} \\
\bottomrule
\end{tabular}
\end{table}

Table~\ref{tab:beauty} makes the answer to RQ2 explicit. Zero-shot decomposition alone is insufficient on Beauty: its Complementary and Trending lanes fall below the trained single-query formulation. GRPO improves every same-base Qwen lane, including Complementary from $0.0048$ to $0.0325$ (roughly $7\times$), and trained \sys exceeds even Sonnet zero-shot in all four columns. Training therefore adds substantial value beyond the tuned prompt on this full-catalog task.\n\n\textbf{Reward ablation.} The dense global-rank term helps optimization but does not create the decomposition effect: with the same model and training budget, pure NDCG@500 reaches NDCG@10 of $0.0310$ versus $0.0362$ for the combined reward, while median target rank improves from $1{,}979$ to $1{,}784$. Pure NDCG already retains $86\%$ of the final score, so the dense term mainly improves learning in the catalog tail rather than rescuing an otherwise failed objective (\msec{sec:reward-analysis}).

\textbf{MIND.}
The reader's click history and candidate impression are supplied, with up to 100 history items. Four intents are defined: \emph{Personalized} (target sub-category appears ${\ge}3$ times in history), \emph{Exploratory} (target category outside history top-5 but in the current session), \emph{Trending} (target in top 5\% globally clicked in the prior hour), and \emph{Zeitgeist} (target under 24 hours old with ${\ge}3\times$ entity burst). Personalized keys on sub-category rather than broad category, reducing same-class competition from $8.9$ to $2.8$ articles per pool; Trending and Zeitgeist capture accumulated popularity and sudden entity burst, respectively.

\begin{table}[ht]
\caption{MIND oracle-routed diagnostics (NDCG@10), using the same within-lane diagnostic setting as Table~\ref{tab:beauty}. MultiQuery-RL has no named intent lanes and is evaluated only at the fused system level.}
\label{tab:mind}
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcccc}
\toprule
Method & Pers. & Exploratory & Trending & Zeitgeist \\
\midrule
Trained single query & \textbf{0.433} & 0.317 & 0.462 & 0.425 \\
Base per-intent (zero-shot) & 0.422 & 0.347 & 0.459 & 0.378 \\
Sonnet per-intent (zero-shot) & 0.410 & \textbf{0.466} & 0.490 & 0.476 \\
\midrule
\rowcolor{hlrow} \sys (trained per-intent) & 0.425 & 0.447 & \textbf{0.502} & \textbf{0.479} \\
\bottomrule
\end{tabular}
\end{table}

Training the blended single query chiefly strengthens Personalized retrieval, while Exploratory remains at $0.317$. With a dedicated intent lane it reaches $0.447$ ($+41\%$), the clearest diagnostic gain over the trained single query (Table~\ref{tab:mind}). Relative to the training-free Qwen arm, GRPO improves all four lanes, with Exploratory moving from $0.347$ to $0.447$. Sonnet zero-shot is already strong and exceeds trained \sys on Exploratory; its oracle-routed aggregate is $0.467$, close to \sys's $0.476$ (\msec{sec:generalisation}). Thus RQ2 is positive for the same-base 4B policy, but the MIND result also marks the boundary of the claim: a stronger zero-shot model can substitute for much of the training gain when the candidate pool is already small. These diagnostic aggregates are separate from the smaller label-free serving gain in \msec{sec:labelfree}.

\textbf{What training learns.} RQ2 is not a comparison between RL and a naive prompt: the zero-shot Qwen arm already receives the full intent taxonomy and the same carefully designed intent descriptions. GRPO changes only how those fixed objectives are realized as retrieval queries for the frozen encoder. Beauty shows the strongest benefit, while MIND marks the boundary: when a strong zero-shot model already searches a short candidate list well, the remaining training advantage is small.

\section{Analysis: What Does the Learned Decomposition Change?}
\label{sec:analysis}

\subsection{Training Does Not Increase Lane Separation}
\label{sec:lane-geometry}

We test whether GRPO succeeds by pushing the intent-specific queries farther apart. It does not: mean pairwise cosine distance changes by less than $0.01$ on either task, while Beauty's top-$10$ Jaccard overlap \emph{increases} from $0.130$ to $0.235$ (Table~\ref{tab:lane-geometry}). The gain therefore does not come from forcing the lanes into disjoint regions.

What changes more visibly is query form. On Beauty, catalog-layout adoption rises from $36.9\%$ to $73.9\%$ and mean query length falls from $43.5$ to $25.3$ words. The predefined intents preserve distinct retrieval objectives while GRPO learns shorter, catalog-aligned ways to express them. Observation~\ref{obs:compromise} motivates separate directions but does not predict orthogonal learned lanes: the specialization is functional rather than geometric.

\begin{table}[h]
\caption{Effect of training on lane geometry and query form. Distance is mean pairwise cosine distance; overlap is Jaccard@10; layout is the share following the catalog field order.}
\label{tab:lane-geometry}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lcc}
\toprule
Measurement & Base & Trained \\
\midrule
\multicolumn{3}{l}{\textit{Lane geometry and retrieval}} \\
Beauty, lane distance             & 0.4307 & 0.4375 \\
MIND, lane distance               & 0.5738 & 0.5824 \\
Beauty, list overlap (Jaccard@10) & 0.130  & 0.235  \\
\midrule
\multicolumn{3}{l}{\textit{Query form on Beauty}} \\
Catalog field layout adopted      & 36.9\% & 73.9\% \\
Query length (words)              & 43.5   & 25.3   \\
\bottomrule
\end{tabular}
\end{center}
\end{table}


\subsection{Explicit Intent Roles Produce Functional Specialization}
\label{sec:functional-cases}

The distinction from generic multi-query generation is functional: MultiQuery-RL has exchangeable paths, whereas each \sys path has a persistent semantic role and training responsibility. Table~\ref{tab:main-cases} illustrates this with one case per task; aggregate evidence remains Table~\ref{tab:matched-control}.

\begin{table}[ht]
\caption{Illustrative cases. Rank is target position (lower is better); MQ-RL reports its best of four queries.}
\label{tab:main-cases}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llp{7.2cm}r}
\toprule
Task / intent & Arm & Generated query (abbreviated) & Rank \\
\midrule
\multirow{3}{2.5cm}{Beauty / Complementary}
& \textbf{\sys} & Mascara $|$ Maybelline $|$ Lash Sensational, lengthening and volumizing & \textbf{4} \\
& MQ-RL & Serums $|$ Soapbox $|$ Argan Oil Smoothing Serum, anti-frizz & 7{,}464 \\
& Single & Hair Extensions / Hair Wigs Extension Kit for Women & 6{,}903 \\
\midrule
\multirow{3}{2.5cm}{MIND / Exploratory}
& \textbf{\sys} & A state trooper stops a driver operating a banana-themed 1993 Ford F-150 & \textbf{2} \\
& MQ-RL & A story about a Utah death-row inmate featured in a best-selling book & 25 \\
& Single & A college gymnast died in a training accident in Connecticut & 22 \\
\bottomrule
\end{tabular}
\end{table}

In Beauty, the Complementary lane retrieves the target mascara at rank~$4$, while MultiQuery-RL's best path targets an unrelated serum. In MIND, the Exploratory lane retrieves the off-pattern banana-truck story at rank~$2$, while the generic multi-query and single-query arms stay on salient serious-news themes. Together with \msec{sec:lane-geometry}, these examples illustrate functional specialization: named lanes learn stable retrieval objectives without requiring geometrically orthogonal embeddings.

\section{Conclusion}
\label{sec:conclusion}

\sys gives each explicit intent its own generated query and retrieval pass, relaxing the compromise a single embedding must make between distinct intent regions. That structure contributes beyond path multiplicity: on Beauty's full catalog, label-free \sys reaches NDCG@10 of $0.0361$ and NDCG@100 of $0.0580$ against $0.0200$ and $0.0473$ for compute-matched MultiQuery-RL. Training also adds value beyond the same-base zero-shot intent prompts, especially on the full-catalog Beauty task; on MIND, where each impression contains only a few dozen candidates, a stronger zero-shot model narrows that advantage. The learned specialization is functional rather than geometric: GRPO does not drive the lanes apart, but learns shorter, catalog-aligned formulations of stable intent-specific retrieval objectives. Serving needs no observed-intent annotation, and the pipeline replicates across additional catalogs; learning the intent set from data is the natural next step.

\subsection*{AI use statement}

% Large language models were used as general-purpose writing assistants for editing and formatting this manuscript. They were not used to generate research ideas, experimental designs, or results. All technical claims and numbers were produced by the authors' own experiments and verified by the authors.

\subsection*{Reproducibility statement}

% The policy model, retriever, intent labeling rules, dataset filtering, reward definitions, and evaluation protocol for both tasks are specified in \msec{sec:method} through \msec{sec:mind}, and the four replication datasets in \msec{sec:generalisation}. Hyper-parameters, the exact prompt and system-prompt templates, the format reward, the per-task NDCG cutoffs with the reason for each, and the intent-rule code are collected in the reproducibility appendix (\msec{app:repro}), since the main text states these only in summary. \msec{app:protocol} maps every number reported in the paper to the serving protocol and evaluation set it was measured under. All datasets are publicly available, and the retriever is frozen and unmodified. Code, the offline intent-construction pipeline, and the per-row scores behind every difference reported here will be released.

\bibliography{main}
\bibliographystyle{iclr2027_conference}

\appendix

\section{Limitations}
\label{sec:limitations}

% \textbf{Oracle routing reads the held-out event.} The rules that assign a test row to a lane are defined on the target itself, so per-lane scores mix how much the rule reveals with how well the lane retrieves, and are not comparable across lanes. We use them to compare a model against itself within a lane and treat oracle-routed aggregates as a diagnostic upper bound; every comparison against another method in this paper is label-free.

% \textbf{No budget-matched re-ranking baseline.} We do not compare against retrieving the top $mk$ items with a single query and re-ranking them with a cross-encoder. That design trades generation cost for re-ranking cost and is compatible with decomposition rather than an alternative to it, since each lane's list could itself be re-ranked. Our question is whether the retrieval direction should be decomposed, which is orthogonal to how a fixed candidate set is ordered.

% \textbf{Reward assignment differs from MQ-RL.} \sys routes each row's reward to one lane; MQ-RL has no label and shares one advantage across its queries. This asymmetry is intrinsic to the label-free setting rather than an artifact of our implementation, and part of the Beauty margin measures what the training-time labels buy (\msec{sec:multiplicity}).

% \textbf{The two components are not separated by a direct A/B.} Training with per-lane routing but no intent names is degenerate: the $m$ prompts would differ only by an index token, so the lanes start nearly identical and a routed reward has no asymmetry to amplify. Training with names but a fused reward collapses onto MQ-RL with names in the prompt, since one advantage is shared across all $m$ lanes, and the prompt's independent effect is already measured by the zero-shot row of Table~\ref{tab:multi}. The two arms we do report therefore bracket the design space, and what they leave unseparated is the interaction between names and routing.

% \textbf{The intent set is hand-designed.} Categories, rules, and thresholds are written once per domain, which is a real engineering cost and a source of designer bias: on Beauty we replaced a generic Exploratory intent with Complementary and Brand-loyalty after finding no independent behavioral signal for it. The cost is paid per domain family rather than per catalog, since the four replication datasets reuse Beauty's rules and thresholds unchanged, but it is not zero, and we do not learn the taxonomy from data.

% \textbf{Evaluation scale and serving cost.} The Beauty protocol scores $2{,}048$ rows, so at NDCG@10 ${\approx}0.036$ only a few hundred rows contribute to the metric; differences within $\pm 0.002$ are ties (\msec{app:a3}). Concurrent execution keeps latency at $1.24\times$ single-query, but four lanes occupy roughly four times the generation capacity, so the cost is throughput rather than latency (\msec{app:cost}).

% \textbf{Scope.} The frozen retriever means a need poorly represented by the embedding geometry cannot be repaired by policy training alone; personalization remains an information bottleneck; MIND leaves our policy level with a much larger zero-shot model rather than ahead of it; and the generalization evidence covers sequential recommendation over item catalogs only.

\section{Ablations and Controls}
\label{app:ablations}


\subsection{Additional Controls for Intent Structure}
\label{app:structure-controls}

\msec{sec:labelfree} uses the cleanest comparison available for RQ3: label-free \sys against compute-matched MultiQuery-RL, with base model, GRPO budget, and number of retrieval paths held fixed. Here we report additional diagnostics.

\textbf{Intent names without training.} We also cross intent naming with training in the zero-shot setting (Table~\ref{tab:multi}). Naming the intents without training is worth little on Beauty and more on MIND, while training without names leaves Beauty inside the tie band of \msec{app:a3} and moves MIND backwards. These numbers are diagnostic rather than a clean causal estimate of what the intent names are worth, because the labeled arms can use the rule-derived lane whereas the unlabeled arms must fuse their paths. We therefore do not rest the RQ3 claim on this comparison.

\begin{table}[ht]
\caption{Intent naming crossed with training, in natural-frequency-weighted NDCG@10. All four arms issue $m$ queries and $m$ retrievals from the same base model; the two trained arms share one GRPO budget. Labeled arms condition each path on a predefined intent, unlabeled arms ask for four different aspects. Decomposition uses oracle routing; unlabeled arms use fusion.}
\label{tab:multi}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{llcc@{\hskip 1.5em}c}
\toprule
& & Unlabeled & Labeled & $\Delta$ intent names \\
\midrule
\multirow{3}{*}{Beauty} & Zero-shot            & 0.0186 & 0.0206 & +0.0020 \\
                        & Trained              & 0.0200 & \cellcolor{hlrow}\textbf{0.0362} & +0.0162 \\
                        & $\Delta$ training    & +0.0014 & +0.0156 & \\
\midrule
\multirow{3}{*}{MIND}   & Zero-shot            & 0.415 & 0.436 & +0.021 \\
                        & Trained              & 0.409 & \cellcolor{hlrow}\textbf{0.476} & +0.067 \\
                        & $\Delta$ training    & $-$0.006 & +0.040 & \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\textbf{Temperature sampling.} We also draw $m$ temperature samples from the trained single-query policy and fuse them under the same serving rule. The generated texts are distinct across all seeds, so the arm is not degenerate. On Beauty it reaches $0.0101$, below the $0.0204$ of the single query it samples from; under round-robin (\msec{sec:labelfree}), the sampled lists tend to place the target in intermediate ranks where interleaving is expensive. On MIND it reaches $0.454$. We keep this arm only as a supplementary multiplicity control, since MultiQuery-RL is the stronger matched control: it is explicitly trained to produce multiple queries.

\textbf{Replication of the matched control.} With in-domain training, MultiQuery-RL's own label-free fused NDCG@10 is $0.0185$ on Video Games, $0.0235$ on Clothing, $0.0318$ on Sports, and $0.3672$ on Steam. These are additional same-path-count controls; they are separate from the oracle-routed diagnostic aggregates in Table~\ref{tab:oracle-summary}.

\subsection{Additional Lane-Geometry Diagnostics}
\label{app:lane-geometry}

\msec{sec:lane-geometry} reports the main measurements of how training changes the intent lanes; here we give the diagnostic setup and one further statistic. For each evaluation request we encode the $m$ generated lane queries and compute their mean pairwise cosine distance, where higher values indicate greater geometric separation, and independently the Jaccard overlap of the retrieved top-$k$ sets. The two quantities measure different objects: geometrically different queries can still retrieve overlapping catalog items, and small embedding changes can substantially reorder a dense catalog.

We additionally record which intent lane is nearest to the trained single-query embedding. If all directions were equally represented, the nearest-lane frequency would be about $25\%$ for four lanes. On Beauty, Trending is nearest on $42.6\%$ of rows, $1.7\times$ uniform, while the largest frequency on MIND is $28.8\%$, $1.2\times$ uniform, so the single-query formulation is more strongly attracted toward one dominant direction on Beauty.

Query length and whether the generated text follows the catalog's field ordering are textual rather than geometric diagnostics; they help distinguish learning a better query formulation from simply moving a query embedding away from the other lanes. All base-against-trained comparisons use identical evaluation rows. Observation~\ref{obs:compromise} is consistent with these measurements, since it concerns similarity to intent centers rather than the ordering of catalog items, but it does not predict them.

\subsection{Catalog-Exposure Metrics}
\label{app:catalog-exposure}

As an auxiliary system-level diagnostic, separate from the core mechanism analysis in \msec{sec:analysis}, we also measure catalog-level exposure on Beauty. For each of the $2{,}048$ evaluation requests we collect the final top-$10$ ranking and aggregate exposure counts over the $43{,}982$-item catalog. \emph{Distinct items} counts products appearing at least once and \emph{coverage} divides that count by catalog size; the exposure Gini coefficient is computed over exposed items, with lower values indicating a less concentrated distribution; category entropy measures the diversity of the exposed fine categories; and mean popularity is the average interaction-count percentile of exposed items among products observed in the log, with $1$ denoting the most popular. 
We do not read the corresponding MIND statistics the same way. MIND scores each request over a small externally supplied impression pool, so catalog-wide exposure is constrained before query generation ever happens. Beauty is therefore the cleaner setting for asking whether decomposed retrieval changes which parts of a large catalog are surfaced across requests.

\begin{table}[ht]
\caption{Beauty top-10 exposure over the $2{,}048$ evaluation requests, base single query against \sys. Coverage uses the $43{,}982$-item catalog; Gini uses exposed items; category entropy is in bits. Popularity averages interaction-count percentiles among log-observed items, with $1$ most popular.}
\label{tab:g5}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
Method & Distinct items & Coverage & Exposure Gini & Category entropy & Mean pop. percentile \\
\midrule
Base single query & 9{,}981 & 22.69\% & 0.416 & 6.07 & 0.904 \\
\sys & \textbf{11{,}478} & \textbf{26.10\%} & \textbf{0.340} & \textbf{6.47} & 0.907 \\
\bottomrule
\end{tabular}
\end{table}

The structured policy exposes a broader and less concentrated portion of the catalog across requests: distinct products rise from $9{,}981$ to $11{,}478$, coverage from $22.69\%$ to $26.10\%$, and exposure Gini falls from $0.416$ to $0.340$, while mean popularity is essentially unchanged. We keep this result in the appendix because it is a system-level side effect rather than evidence for the core mechanism.

\subsection{Reward Composition}
\label{sec:reward-analysis}
Table~\ref{tab:reward} isolates the global-rank term. The pure-NDCG arm reaches $86\%$ of the combined arm's N@10, so the dense term does not rescue a stalled optimization. What it buys is the deep tail: it separates the arms on median rank while most test rows tie outright. The dense term improves the reward but is not what makes optimization possible.

\begin{table}[ht]
\caption{Beauty reward ablation at a fixed model, dataset, and training budget. Only NDCG/grank weights vary; the final columns report target shares within the top 500 and top 100.}
\label{tab:reward}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccccc}
\toprule
Reward & N@10 & med.\ rank & mean rank & $\le$500 & $\le$100 \\
\midrule
$1.0\,$NDCG@500 (pure) & 0.0310 & 1{,}979 & 7{,}871 & 33.6\% & \textbf{19.4\%} \\
\rowcolor{hlrow} $0.6\,$NDCG@500 $+\ 0.4\,$grank (ours) & \textbf{0.0362} & \textbf{1{,}784} & \textbf{7{,}560} & \textbf{35.4\%} & 19.1\% \\
\bottomrule
\end{tabular}
\end{center}
\end{table}


\subsection{Per-Lane Rank Distributions}
\label{app:c4}

Decomposition improves the aggregate metric, but where does the improvement land inside a lane? For each evaluation sample we record the global rank of the target in the gold lane's own retrieved list, comparing the base with the trained policy. The measurement is oracle-routed: it asks what training did to a lane rather than what fusion delivers. On Beauty the weakest lane's share of targets reaching the catalog's top $100$ rises from $4.3\%$ to $18.2\%$ and the whole rank distribution shifts (Table~\ref{tab:c4}); on MIND the same measurement is nearly flat, the target already sitting near the top of a small impression pool.

\begin{table}[h]
\caption{Global rank of the target inside its own lane on Beauty, base against trained. Reachability is what moves; the shift is distributional rather than a few rows. Quartiles and the top-100 share are reported for Complementary only.}
\label{tab:c4}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcccc}
\toprule
Beauty lane & median rank & p25 & p75 & share in top 100 \\
\midrule
Complementary, base    & 4{,}740 & 1{,}510 & 15{,}614 & \phantom{0}4.3\% \\
Complementary, trained & \textbf{1{,}297} & \textbf{197} & \textbf{4{,}092} & \textbf{18.2\%} \\
Brand-loyalty, base    & 5{,}073 & --- & --- & --- \\
Brand-loyalty, trained & \textbf{1{,}445} & --- & --- & --- \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\subsection{Qualitative Case Studies}
\label{app:cases}

Tables~\ref{tab:case-beauty} and~\ref{tab:case-mind} present one case per intent, each from a different user. Every row shows the generated query and the target's rank under that arm; for MQ-RL the best-ranked of four queries is shown.

\begin{table}[ht]
\caption{Beauty case studies. Target rank under each arm (lower is better, catalog size $\approx 44$k). For MQ-RL the best-ranked of four queries is shown. Each case is a different user.}
\label{tab:case-beauty}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{p{1.1cm}lp{7.8cm}r}
\toprule
Intent & Arm & Generated query (abbreviated) & Rank \\
\midrule
\multirow{3}{1.1cm}{Person\-alized}
 & \textbf{\sys} & Hair Treatment Oil $|$ Organic $|$ Fractionated Coconut Oil or Jojoba Oil $|$ 100\% Pure $|$ \textbf{Brand: Handcraft Blends or Cliganic} & \textbf{2} \\
 & MQ-RL & Hair Treatment Oils $|$ Handcraft Blends $|$ Handcraft Fractionated Coconut Oil -- 100\% Pure \& Natural Premium Grade & 111 \\
 & Single & Hair serum for dry hair with moisturizing and repairing properties & 7{,}513 \\
\addlinespace
\multirow{3}{1.1cm}{Comple\-mentary}
 & \textbf{\sys} & Mascara $|$ \textbf{Maybelline} $|$ Lash Sensational Washable, Lengthening and Volumizing, Waterproof, Long-Wear Formula & \textbf{4} \\
 & MQ-RL & Serums $|$ Soapbox $|$ Soapbox Argan Oil Smoothing Serum, Anti-Frizz Serum For All Hair Types & 7{,}464 \\
 & Single & Hair Extensions Hair Wigs Extension Kit for Women Lightweight Natural Look & 6{,}903 \\
\addlinespace
\multirow{3}{1.1cm}{Trending}
 & \textbf{\sys} & False Lashes $|$ \textbf{Magnetic} $|$ 30-Count Set, Lightweight, Natural-Looking, Removable, Hypoallergenic & \textbf{4} \\
 & MQ-RL & False Lashes $|$ Luxillia $|$ Magnetic Eyelashes with Eyeliner & 36 \\
 & Single & False Lashes Kit with adhesive, soft and natural lashes, suitable for daily wear & 518 \\
\addlinespace
\multirow{3}{1.1cm}{Brand loyalty}
 & \textbf{\sys} & Eau de Parfum $|$ \textbf{Swiss Arabian} $|$ Shaghaf Oud, Long Lasting, featuring \textbf{oud notes}, premium fragrance & \textbf{2} \\
 & MQ-RL & Eau de Toilette $|$ Jesus del Pozo $|$ Jesus Del Pozo Halloween Man X Edt Spray & 3{,}390 \\
 & Single & Eau de Toilette Men Hair Conditioner Serum with Fresh Woodnote and Spice Fragrance & 1{,}753 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\textbf{Beauty.}
In the Personalized case, the shopper's history contains hair oils and body washes; the next purchase is a Cliganic hair oil.
\sys's Personalized lane names the exact product type and two plausible brands from history, reaching rank~$2$.
MQ-RL's best query copies a single history item (Handcraft coconut oil) verbatim, landing at rank~$111$; the single query abstracts to ``hair serum for dry hair,'' dropping all brand signal.
In the Complementary case, the shopper's recent purchases are eyeshadow, lip gloss, and mascara.
The Complementary lane generates a query for the same mascara brand, recognizing replenishment as the next step, while MQ-RL's four queries target unrelated items (argan serum, hair tinsel, lip gloss, sleeping cream) and the single query hallucinates ``hair extensions.''
In the Trending case, the shopper's history is shampoo and conditioner; the target is a set of magnetic false lashes.
The Trending lane identifies the trending product type, reaching rank~$4$; MQ-RL's best query also reaches false lashes but with a less precise description at rank~$36$, while its remaining three queries stay locked on shampoo. The single query finds the right category but with a generic description, landing at rank~$518$.
In the Brand-loyalty case, the shopper has purchased Swiss Arabian perfume before.
The Brand-loyalty lane anchors to this brand and its signature oud note, while MQ-RL's best query targets a different brand from history (Jesus del Pozo) and the single query produces a generic ``Eau de Toilette Men'' without any brand.

\begin{table}[ht]
\caption{MIND case studies. Target rank under each arm (lower is better, impression pool 47--152 articles in these examples). For MQ-RL the best-ranked of four queries is shown. Each case is a different user.}
\label{tab:case-mind}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{p{1.1cm}lp{7.8cm}r}
\toprule
Intent & Arm & Generated query (abbreviated) & Rank \\
\midrule
\multirow{3}{1.1cm}{Person\-alized}
 & \textbf{\sys} & A report on \textbf{MLB's offseason free agent movements}, focusing on top free agents and the Washington Nationals' \textbf{Stephen Strasburg} \ldots & \textbf{1} \\
 & MQ-RL & A high-profile sports story about the \textbf{Houston Astros' cheating scandal}, including allegations of sign-stealing \ldots & 4 \\
 & Single & Following a surge of interest in \textbf{impeachment-related developments}, a new report confirms that instructions for the inquiry came directly from President Trump \ldots & 69 \\
\addlinespace
\multirow{3}{1.1cm}{Trending}
 & \textbf{\sys} & \textbf{Dwayne Johnson} announces the 2021 release date for \textbf{`Black Adam'}, a major DC Universe movie, aligning with current trending interest \ldots & \textbf{1} \\
 & MQ-RL & A recent news report about a \textbf{family tragedy in Mexico} involving the killing of American citizens \ldots & 17 \\
 & Single & A family of American Mormons has been devastated by the \textbf{murder of nine members in northern Mexico} \ldots & 60 \\
\addlinespace
\multirow{3}{1.1cm}{Zeitgeist}
 & \textbf{\sys} & A new surge of stories centered on the \textbf{Houston Astros}, tied to the FBI and recent allegations of \textbf{sign-stealing} during the 2017 season \ldots & \textbf{1} \\
 & MQ-RL & A detailed dyno test of the \textbf{2020 Chevrolet Corvette} revealing its actual horsepower output \ldots & 18 \\
 & Single & A \textbf{2020 Chevrolet Corvette} was recently dyno-tested and found to produce significantly more power than previously reported \ldots & 42 \\
\addlinespace
\multirow{3}{1.1cm}{Explor\-atory}
 & \textbf{\sys} & A state trooper in Kalamazoo stops a driver operating a \textbf{banana-themed 1993 Ford F-150}, choosing a \$20 fine instead of a ticket \ldots & \textbf{2} \\
 & MQ-RL & A story about a \textbf{Utah death-row inmate} who killed his brother's wife and toddler, featured in a best-selling book \ldots & 25 \\
 & Single & A \textbf{college gymnast died} in a training accident in Connecticut after suffering a spinal cord injury \ldots & 22 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\textbf{MIND.}
In the Personalized case, the reader's click history contains baseball stories.
\sys's Personalized lane writes a query about MLB free agency and Stephen Strasburg, landing at rank~$1$.
MQ-RL's best query is sports-adjacent (the Astros cheating scandal) but does not match the specific interest; the single query collapses onto the session's dominant topic (impeachment).
In the Trending case, the target is the announcement of the Black Adam release date.
The Trending lane identifies the entertainment trend and reaches rank~$1$; both MQ-RL and the single query converge on the Mexico family tragedy, missing the entertainment signal entirely.
In the Zeitgeist case, the target is a breaking story about the Astros sign-stealing investigation.
The Zeitgeist lane captures the news cycle signal and reaches rank~$1$; both MQ-RL and the single query latch onto the reader's automotive interest (a Corvette dyno test), missing the breaking sports story.
In the Exploratory case, the target is a light, quirky story about a banana-shaped truck.
The Exploratory lane, designed to surface content outside the reader's habitual pattern, retrieves it at rank~$2$; MQ-RL and the single query both generate queries about serious topics (death-row inmate, gymnast death) that stay within the session's gravity.
These cases illustrate the mechanism behind the aggregate numbers: named intent labels steer each lane toward a distinct retrieval goal, while MQ-RL's unlabeled queries drift toward overlapping regions and the single query collapses onto the most salient historical signal.

\section{Generalization Evidence}
\label{app:generalization}

\subsection{Cross-Dataset Generalization}
\label{sec:generalisation}

\textbf{Setup.} We replicate the Beauty pipeline on three more Amazon categories~\citep{hou2024blair} and the non-Amazon Steam catalog~\citep{kang2018sasrec}, changing only the data: intent rules, thresholds, and prompt text are byte-identical to Beauty's, and the retrieval pool is capped at $43{,}982$ items. Steam is the most informative case, since its game pages carry developer, genre, and tag metadata unlike Amazon listings, yet the same rules transfer (genre loyalty maps to Brand-loyalty, cross-genre discovery to Complementary). The same four rules also fire in very different proportions, Complementary ranging from $52\%$ on Sports to $6\%$ on Steam, so this is four exercises of one rule set, not four copies of one experiment. \msec{app:datasets} gives per-dataset statistics.

\begin{table}[ht]
\caption{Aggregate diagnostics supporting the per-intent analysis. Multi-lane arms use oracle routing from the held-out event; single-ranking arms use the same diagnostic evaluation subsets. Scores are NDCG@10 except the Beauty N@100 column. These are not label-free serving results.}
\label{tab:oracle-summary}
\centering
\resizebox{\textwidth}{!}{%
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccccccc}
\toprule
& \multicolumn{2}{c}{Beauty} & MIND & Video Games & Clothing & Sports & Steam \\
\cmidrule(lr){2-3}
Method & N@10 & N@100 & N@10 & N@10 & N@10 & N@10 & N@10 \\
\midrule
No generation (concat-ctx) & 0.0085 & 0.0198 & 0.379 & 0.0014 & 0.0062 & 0.0077 & 0.0426 \\
Single query (zero-shot) & 0.0183 & 0.0317 & 0.406 & 0.0083 & 0.0195 & 0.0221 & 0.1259 \\
Trained single query & 0.0204 & 0.0334 & 0.438 & 0.0130 & 0.0309 & 0.0305 & 0.4421 \\
Base per-intent (zero-shot) & 0.0164 & 0.0309 & 0.430 & 0.0060 & 0.0174 & 0.0184 & 0.1631 \\
Sonnet per-intent (zero-shot) & 0.0191 & 0.0347 & 0.467 & 0.0099 & 0.0125 & 0.0234 & 0.1476 \\
\midrule
\rowcolor{hlrow} \sys (trained per-intent) & 0.0362 & 0.0561 & 0.476 & 0.0252 & 0.0406 & 0.0479 & 0.4574 \\
\bottomrule
\end{tabular}%
}
\end{table}

\begin{table}[ht]
\caption{Label-free system-level serving on all six datasets. No generation and the trained single query each produce one ranking; \sys is evaluated after round-robin fusion. No held-out intent is used for routing.}
\label{tab:labelfree-datasets}
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccc@{\hskip 1.5em}ccc}
\toprule
& \multicolumn{3}{c}{NDCG@10} & \multicolumn{3}{c}{NDCG@100} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Dataset & No gen. & Trained single & \sys & No gen. & Trained single & \sys \\
\midrule
Beauty & 0.0085 & 0.0204 & \cellcolor{hlrow}0.0361 & 0.0198 & 0.0334 & \cellcolor{hlrow}0.0580 \\
MIND & 0.4135 & 0.4371 & \cellcolor{hlrow}0.4596 & 0.5075 & 0.5263 & \cellcolor{hlrow}0.5400 \\
\midrule
Video Games & 0.0020 & 0.0106 & \cellcolor{hlrow}0.0188 & 0.0055 & 0.0257 & \cellcolor{hlrow}0.0402 \\
Clothing & 0.0044 & 0.0146 & \cellcolor{hlrow}0.0195 & 0.0114 & 0.0260 & \cellcolor{hlrow}0.0359 \\
Sports & 0.0020 & 0.0159 & \cellcolor{hlrow}0.0221 & 0.0094 & 0.0319 & \cellcolor{hlrow}0.0439 \\
Steam & 0.0270 & 0.2688 & \cellcolor{hlrow}0.2902 & 0.0436 & 0.2907 & \cellcolor{hlrow}0.3143 \\
\bottomrule
\end{tabular}
\end{table}

\textbf{Results.} Table~\ref{tab:labelfree-datasets} shows label-free decomposition is positive on all four replication datasets after in-domain training, at both cutoffs. Table~\ref{tab:oracle-summary} retains the separate diagnostic aggregates: before training, the margin ranges from $-0.004$ to $-0.002$ on the base model across the Amazon categories, so decomposition is structure that training exploits rather than an additive gain four retrievals buy over one. The training need not happen on the target catalog (Table~\ref{tab:transfer}): a Beauty-trained policy ties with in-domain training on Clothing and Sports, while Video Games gains $+0.0079$ from retraining. The boundary is domain, not catalog: on Steam, whose documents and vocabulary are unlike Amazon's, in-domain training is worth $+0.1478$ over the transferred policy.

\begin{center}
\captionof{table}{Retraining vs.\ transfer on three unseen Amazon categories.}
\label{tab:transfer}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{llccc}
\toprule
& & Video Games & Clothing & Sports \\
\midrule
\multirow{3}{*}{NDCG@10}  & Beauty-trained, no retraining & 0.0173 & 0.0414 & 0.0457 \\
                          & Trained on this category      & 0.0252 & 0.0406 & 0.0479 \\
                          & $\Delta$ retraining           & +0.0079\pct{46} & $-$0.0008\pct{-2} & +0.0022\pct{5} \\
\midrule
\multirow{3}{*}{NDCG@100} & Beauty-trained, no retraining & 0.0343 & 0.0622 & 0.0724 \\
                          & Trained on this category      & 0.0519 & 0.0650 & 0.0747 \\
                          & $\Delta$ retraining           & +0.0176\pct{51} & +0.0028\pct{5} & +0.0023\pct{3} \\
\bottomrule
\end{tabular}
\end{center}

\subsection{2014 Amazon Benchmarks}
\label{app:amazon2014}

The main experiments use the 2023 Amazon release~\citep{hou2024blair}; Rec-R1~\citep{lin2025recr1} is compared there (Table~\ref{tab:labelfree}), but most published sequential recommenders report on the widely used 2014 release. To benchmark against that broader field, we rebuild three catalogs (Beauty, Sports, Toys) from the 2014 release with unchanged intent rules, and evaluate under the label-free protocol of \msec{sec:labelfree}. The two releases differ substantially in scale: 2023 Beauty contains $43{,}982$ items and $677$k users with mean sequence length $9.7$, whereas 2014 Beauty contains $12{,}094$ items and $22$k users with mean sequence length $8.9$; Sports and Toys show a similar ratio, with $18$k and $12$k items and $36$k and $19$k users, respectively, in 2014. GLoSS-3B~\citep{acharya2025gloss} is the closest model in parameter count to \sys; baseline numbers are taken from that work.

\begin{table}[h]
\caption{The 2014 Amazon benchmarks against published sequential recommenders. Baseline numbers are as reported by \citet{acharya2025gloss}, whose Table~1 covers ID-based models and Table~2 LLM-based ones; GLoSS rows are their own. \sys\ is the label-free fused arm (all $m$ lanes generated from one context and read in the per-intent round-robin of Eq.~\ref{eq:roundrobin}, no observed-intent annotation used). Bold marks the cells where \sys\ exceeds GLoSS-3B, the size-matched model, by more than the $\pm 0.002$ tie band of \msec{app:a3}; GLoSS-8B is twice the parameters and is listed for reference.}
\label{tab:gloss-ref}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{Beauty} & \multicolumn{2}{c}{Toys} & \multicolumn{2}{c}{Sports} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Model & R@5 & N@5 & R@5 & N@5 & R@5 & N@5 \\
\midrule
\multicolumn{7}{l}{\textit{ID-based sequential recommenders}} \\
SASRec~\citep{kang2018sasrec}       & 0.0387 & 0.0249 & 0.0463 & 0.0306 & 0.0233 & 0.0154 \\
BERT4Rec~\citep{sun2019bert4rec}     & 0.0203 & 0.0124 & 0.0116 & 0.0071 & 0.0115 & 0.0075 \\
FDSA~\citep{zhang2019fdsa}         & 0.0267 & 0.0163 & 0.0228 & 0.0140 & 0.0182 & 0.0122 \\
S$^3$Rec~\citep{zhou2020s3rec}     & 0.0387 & 0.0244 & 0.0443 & 0.0294 & 0.0251 & 0.0161 \\
TIGER~\citep{rajput2023tiger}        & 0.0454 & 0.0321 & 0.0521 & 0.0371 & 0.0264 & 0.0181 \\
ActionPiece~\citep{hou2025actionpiece}  & 0.0511 & 0.0340 & n/a & n/a & 0.0316 & 0.0205 \\
\midrule
\multicolumn{7}{l}{\textit{LLM-based recommenders}} \\
P5~\citep{geng2022p5}           & 0.0503 & 0.0370 & 0.0648 & 0.0567 & 0.0272 & 0.0169 \\
GPT4Rec~\citep{li2023gpt4rec}      & 0.0653 & n/a & n/a & n/a & n/a & n/a \\
LlamaRec~\citep{yue2023llamarec}     & 0.0648 & 0.0450 & n/a & n/a & n/a & n/a \\
E4SRec~\citep{li2023e4srec}       & 0.0525 & 0.0360 & 0.0566 & 0.0405 & 0.0281 & 0.0196 \\
\midrule
GLoSS-1B~\citep{acharya2025gloss}     & 0.0456 & 0.0297 & 0.0677 & 0.0441 & 0.0226 & 0.0145 \\
GLoSS-3B     & 0.0653 & 0.0423 & 0.0728 & 0.0478 & 0.0294 & 0.0188 \\
GLoSS-8B     & 0.0681 & 0.0442 & 0.0796 & 0.0529 & 0.0364 & 0.0238 \\
\midrule
\rowcolor{hlrow} \sys         & \textbf{0.0679} & 0.0429 & \textbf{0.0774} & \textbf{0.0523} & \textbf{0.0372} & \textbf{0.0253} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\sys matches or exceeds GLoSS-3B on all six numbers (Table~\ref{tab:gloss-ref}); the Beauty N@5 difference of $0.0006$ is inside our measurement noise (\msec{app:a3}) and we count it as a tie, which is why that cell is not bolded. At R@5 it is ahead of every ID-based and LLM-based baseline on all three catalogs. GLoSS-8B, at twice the parameters, remains ahead on two of the three datasets.

\subsection{Rec-R1 Comparison}
\label{app:recr1}

Rec-R1~\citep{lin2025recr1} is the closest RL-for-retrieval baseline; the main text reports its published number alongside ours. This section gives the direct comparison under all three \sys serving protocols (oracle-routed, label-free round-robin, and label-free score-normalized) on Beauty.

\begin{table}[h]
\caption{Beauty NDCG@10.}
\label{tab:recr1}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lc}
\toprule
Beauty & N@10  \\
\midrule
Rec-R1 (external) & 0.0338 \\
\midrule
\sys, oracle-routed           & 0.0362 \\
\sys, label-free round-robin  & 0.0361  \\
\sys, label-free score-norm.  & 0.0361 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\sys is at or above Rec-R1's published number under all three serving protocols (Table~\ref{tab:recr1}), so nothing here depends on routing or fusion. The largest difference is $+0.0024$, which is close to the tie band of \msec{app:a3}. The usable statement is that a label-free \sys sits at the level of the closest published RL-for-retrieval system while returning four intent-separated lists instead of one.

\subsection{Steam vs.\ Published Baselines}
\label{app:steam}

Steam is a non-Amazon domain with structurally different metadata (game pages with developer, genre, and tag fields rather than product listings). Comparing against published baselines on the same catalog tests whether the pipeline generalizes beyond Amazon. We evaluate the Steam-trained policy on the full catalog with four-lane fusion; published baselines are from \citet{petrov2023dross}.

\begin{table}[h]
\caption{Steam, full-catalog ranking over all $459{,}249$ test purchases, four lanes fused. Published numbers from \citet{petrov2023dross}. }
\label{tab:steam-published}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcc}
\toprule
Steam & NDCG@10 & HR@10 \\
\midrule
BPR-MF~\citep{rendle2009bpr} & 0.0223 & 0.0431 \\
SASRec~\citep{kang2018sasrec} & 0.0506 & 0.0981 \\
GRU4Rec~\citep{hidasi2016gru4rec} & 0.0610 & 0.1138 \\
SASRec+       & 0.0641 & 0.1191 \\
BERT4Rec~\citep{sun2019bert4rec} & 0.0662 & 0.1242 \\
\midrule
Ours, base 4B, four lanes fused    & 0.0854 & 0.1284 \\
\rowcolor{hlrow} Ours, Steam-trained, four lanes fused & \textbf{0.1835} & \textbf{0.2163} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

The trained policy exceeds all published baselines by a wide margin (Table~\ref{tab:steam-published}).  Steam also carries three \sys numbers in this paper, measured under three protocols: $0.4574$ oracle-routed on the replication evaluation rows (Table~\ref{tab:oracle-summary}), $0.2902$ label-free round-robin on the same rows (Table~\ref{tab:labelfree-datasets}), and $0.1835$ label-free over all $459{,}249$ test purchases here. \msec{app:protocol} lists this mapping for every number in the paper.

\subsection{Cross-Retriever Robustness}
\label{app:g2}

The policy is trained against a fixed retriever (Qwen3-Embedding-4B). If the decomposition gain depends on learned quirks of that encoder, it would vanish under a different retriever. We take the generated queries from the trained policy and re-encode them with three alternative retrievers (bge-base 110M, e5-large, BLAIR-large), re-indexing the catalog with the same encoder each time. The retriever is the only variable; the queries, evaluation rows, and fusion are identical.

\begin{table}[h]
\caption{The same generated queries re-encoded by other retrievers, with the catalog re-indexed by the same encoder and identical rows scored, so the retriever is the only variable. The single-query column is the trained single-query policy, as elsewhere in the paper.}
\label{tab:g2}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcccc}
\toprule
Beauty, encoder & No generation & Single query & \sys & $\Delta$ \\
\midrule
Qwen3-Embedding-4B (trained against) & 0.0085 & 0.0204 & 0.0361 & +0.0157\pct{77} \\
bge-base-en-v1.5 (110M)~\citep{xiao2024bge} & 0.0159 & 0.0077 & 0.0345 & +0.0268\pct{348} \\
e5-large-v2~\citep{wang2022e5}       & 0.0087 & 0.0087 & 0.0344 & +0.0257\pct{295} \\
BLAIR-large~\citep{hou2024blair}     & n/a & 0.0012 & 0.0047 & +0.0035\pct{292} \\
\midrule
Decomposition margin, oracle-routed & \multicolumn{2}{c}{BLAIR-large} & \multicolumn{2}{c}{Qwen3-Embedding-4B} \\
\quad Beauty & \multicolumn{2}{c}{+0.0016} & \multicolumn{2}{c}{+0.0272} \\
\quad MIND   & \multicolumn{2}{c}{+0.0208} & \multicolumn{2}{c}{+0.0387} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

The decomposition margin holds on every encoder (Table~\ref{tab:g2}), including a model $36\times$ smaller and a domain-specialized retriever whose absolute scores are an order of magnitude lower. The large relative margins under bge-base and e5 should be read with care: they reflect the collapse of the single-query baseline under those encoders ($0.0077$ on bge-base, below even the no-generation arm's $0.0159$) rather than a gain in \sys, whose absolute score is stable across the three general-purpose encoders ($0.0361$, $0.0345$, $0.0344$). That stability is the result we take from this table. bge-base at $110$M parameters matches Qwen3-Embedding at $4$B on \sys's queries, placing the expensive component in the generator rather than the retriever.

\subsection{History Length}
\label{app:history-slice}

Users with short histories have fewer signals for the model to decompose. We bucket evaluation samples by the length of the visible purchase/click history and measure the decomposition margin (\sys minus the matched single-query arm) within each bucket, on Beauty, MIND, and the pooled replication datasets.

\begin{table}[h]
\caption{Decomposition margin by the length of the user's visible history, \sys against the matched single-query arm. Buckets with fewer than $100$ paired samples are omitted.}
\label{tab:history-slice}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccccc}
\toprule
Task & History & $n$ & $\Delta$ NDCG@10 & $\Delta$ NDCG@100 & $\Delta$ Recall@10 & $\Delta$ Recall@100 \\
\midrule
Beauty & 3--5 & 859 & +0.0451 & +0.0508 & +0.0751 & +0.1054 \\
 & 6--10 & 739 & +0.0255 & +0.0385 & +0.0460 & +0.1137 \\
 & 11--20 & 300 & +0.0221 & +0.0334 & +0.0367 & +0.0983 \\
 & 21+ & 141 & +0.0148 & +0.0281 & +0.0284 & +0.0993 \\
\midrule
MIND & 3--5 & 244 & +0.0790 & +0.0549 & +0.1107 & +0.0041 \\
 & 6--10 & 284 & +0.0966 & +0.0813 & +0.0810 & +0.0070 \\
 & 11--20 & 359 & +0.0492 & +0.0389 & +0.0543 & +0.0028 \\
 & 21+ & 948 & +0.0782 & +0.0584 & +0.1002 & +0.0021 \\
\midrule
Generalisation datasets & 3--5 & 3,502 & +0.0177 & +0.0220 & +0.0227 & +0.0460 \\
 & 6--10 & 2,670 & +0.0135 & +0.0185 & +0.0182 & +0.0413 \\
 & 11--20 & 1,279 & +0.0075 & +0.0147 & +0.0155 & +0.0519 \\
 & 21+ & 599 & +0.0220 & +0.0231 & +0.0342 & +0.0367 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

On Beauty the margin falls monotonically with history length (Table~\ref{tab:history-slice}), with the shortest-history bucket benefiting most at every cutoff; these users are the majority of the training set, not an edge case. The pattern is Beauty-specific: MIND peaks in the middle bucket, and the pooled replication datasets show no monotone trend.

\subsection{Joint Multi-Catalog Training}
\label{app:joint}

The main experiments train one policy per catalog. If decomposition requires catalog-specific optimization, scaling to many domains would be expensive. We train one policy on a mixture of Beauty, Video Games, and Clothing at the same total budget ($12{,}800$ rows, $400$ steps) as every single-catalog run, then evaluate on Clothing (in the mixture) and Sports (held out entirely).

\begin{table}[h]
\caption{One policy trained on Beauty, Video Games, and Clothing mixed, at the same budget as every single-dataset run. Sports is held out entirely.}
\label{tab:joint}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcc}
\toprule
& Sports (held out) & Clothing (in the mixture) \\
\midrule
Decomposition margin, joint policy & +0.0131 & +0.0167 \\
Joint against training on this category & $-$0.0008 & +0.0050 \\
Joint against Beauty-only transfer & +0.0009 & +0.0048 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

All four training regimes reach much the same place (Table~\ref{tab:joint}): cross-regime differences are ties, while the decomposition margin stays positive under every one. Whether the request is decomposed matters; where the policy was trained does not.

\section{Serving}
\label{app:serving}

\subsection{Fusion Strategies}
\label{app:a1}

The main text uses round-robin fusion because it has no hyperparameters. This experiment compares six fusion strategies to check whether the choice of combiner materially affects the result. All strategies read the same $m$ per-intent lists generated by the trained policy without an observed-intent annotation; the predefined intent descriptions remain in the query prompts.

\begin{table}[h]
\caption{NDCG@10 without observed-intent annotations, over six ways of reading the $m$ lists as one. Round-robin is Equation~\ref{eq:roundrobin}. Fixed-depth asks every lane for the item at a common depth. Budget split gives each lane a fixed share of the returned list.}
\label{tab:fusion-strategies}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{lccccccc}
\toprule
& Round-robin & RRF $k{=}10$ & RRF $k{=}60$ & Score-norm. & Fixed-depth & Budget split & Oracle-routed \\
\midrule
Beauty & 0.0361 & 0.0361 & 0.0341 & 0.0361 & 0.0349 & 0.0317 & 0.0362 \\
MIND   & 0.4596 & 0.4597 & 0.4566 & 0.4764 & 0.4628 & 0.4445 & 0.4758 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

Table~\ref{tab:fusion-strategies} compares the serving strategies. On Beauty, round-robin reaches $0.0361$, close to the oracle-routed $0.0362$. On MIND, round-robin reaches $0.4596$ against the oracle-routed $0.4758$, while score-normalized fusion reaches $0.4764$. Label-free serving can therefore approach oracle-routed performance, but the gap depends on the combiner and task. The main text reports round-robin because it introduces no constant to tune.

\subsection{Inference Latency}
\label{app:cost}

Running $m$ lanes sequentially multiplies latency by $m$. We profile whether concurrent execution brings the overhead to a practical level, timing $48$ single-request inferences on one A100 at $m{=}4$, batch size one, broken into generation, query embedding, catalog retrieval, and fusion stages.

\begin{table}[h]
\caption{Single-request latency on one A100 at $m=4$, batch size one, $48$ timed requests.}
\label{tab:latency}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccc}
\toprule
Stage (P50) & Single & \sys seq. & \sys conc. \\
\midrule
Generation        & 836 ms & 4{,}218 ms & 1{,}040 ms \\
Query embedding   & 17.7 ms & 70.8 ms & 17.7 ms \\
Catalog retrieval & 0.39 ms & 1.57 ms & 0.39 ms \\
Fusion            & n/a & 1.75 ms & 1.75 ms \\
\midrule
Total             & 854 ms & 4{,}292 ms & \textbf{1{,}060 ms} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

Generation dominates (Table~\ref{tab:latency}): retrieval and fusion together add negligible time, so issuing lanes concurrently returns total latency to $1.24\times$ single-query. This is a latency figure at batch size one, where the accelerator is underused; it is not a cost figure. Four lanes generate roughly four times the tokens of a single query, so under a production load that saturates the device the throughput cost is about $4\times$, and $1.24\times$ is what a request sees when spare capacity absorbs the extra lanes.

\section{Supplementary Tables and Details}
\label{app:supplementary}

\subsection{Greedy Decoding Reproducibility}
\label{app:a3}

Re-running the published Beauty protocol from a fresh dump left $2{,}019$ of $2{,}048$ rows bit-identical and moved $29$, with $10$ moving up and $19$ down, shifting N@10 by $-0.0008$ with a confidence interval of $[-0.0021, +0.0002]$. Greedy decoding under a batching inference server is therefore reproducible to about $\pm 0.001$, and the interval reaches $0.0021$.

We adopt one tie band from this measurement and apply it throughout the paper: on the full-catalog tasks, where NDCG@10 runs between $0.01$ and $0.05$, a difference of $|\Delta| \le 0.002$ is a tie and we do not describe it as an improvement in either direction. This is why the $-0.0008$ retraining gap on Clothing (Table~\ref{tab:transfer}), the $0.0001$ between oracle-routed and round-robin serving on Beauty (Table~\ref{tab:fusion-strategies}), the $\pm 0.001$ cross-regime differences in Table~\ref{tab:joint}, and the $0.0006$ N@5 gap against GLoSS-3B (Table~\ref{tab:gloss-ref}) are all reported as ties. The band is absolute, so it does not transfer to MIND, whose scores are an order of magnitude larger.

\subsection{Recall}
\label{app:recall}

\begin{table}[h]
\caption{Recall at both cutoffs for the diagnostic arms of Table~\ref{tab:oracle-summary}, same rows and oracle-routed protocol. With one target per row, recall and hit rate coincide.}
\label{tab:recall}
\begin{center}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{lccccc}
\toprule
& Beauty & Video Games & Clothing & Sports & Steam \\
\midrule
\multicolumn{6}{l}{\textit{Recall@10}} \\
Base 4B, per-intent (zero-shot)         & 0.0288 & 0.0122 & 0.0322 & 0.0354 & 0.2014 \\
Single query, all intents in prompt & 0.0184 & 0.0266 & 0.0565 & 0.0561 & 0.4882 \\
\sys (trained in domain, per-intent)    & \textbf{0.0658} & \textbf{0.0473} & \textbf{0.0728} & \textbf{0.0891} & \textbf{0.4965} \\
\quad $\Delta$ over single query        & +0.0474 & +0.0207 & +0.0163 & +0.0330 & +0.0083 \\
\midrule
\multicolumn{6}{l}{\textit{Recall@100}} \\
Base 4B, per-intent (zero-shot)         & 0.1017 & 0.0662 & 0.0960 & 0.1195 & 0.2931 \\
Single query, all intents in prompt & 0.0779 & 0.1304 & 0.1542 & 0.1578 & 0.5843 \\
\sys (trained in domain, per-intent)    & \textbf{0.1702} & \textbf{0.1766} & \textbf{0.2126} & \textbf{0.2208} & \textbf{0.5924} \\
\quad $\Delta$ over single query        & +0.0923 & +0.0462 & +0.0584 & +0.0630 & +0.0081 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

The trained margin grows from NDCG@10 to Recall@100 on every Amazon category by $2$--$4\times$: four independent retrievals widen the reachable catalog before training teaches ranking within it. Steam's margin is flat across cutoffs, consistent with its short, $206$-character item documents.

\subsection{Dataset Construction}
\label{app:datasets}

\begin{table}[h]
\caption{The four replication datasets, under the intent rules and thresholds of \msec{sec:beauty} with no modification. Beauty is shown for reference.}
\label{tab:newdata}
\begin{center}
\footnotesize
\begin{tabular}{lrrrrrr}
\toprule
Dataset & Interactions & Users & Personalized & Complem. & Trending & Brand \\
\midrule
Beauty (reference) & 6.6M & 677{,}572   & 20\% & 29\% & 36\% & 14\% \\
Video Games        & 0.8M & 94{,}762    & 25\% & 10\% & 53\% & 12\% \\
Clothing           & 23.1M & 2{,}524{,}981 & 15\% & 22\% & 51\% & 12\% \\
Sports             & 3.5M & 409{,}772   & 12\% & 52\% & 26\% & 10\% \\
Steam              & 4.7M & 459{,}249   & 24\% & \phantom{0}6\% & 52\% & 17\% \\
\bottomrule
\end{tabular}
\end{center}
\end{table}

\begin{table}[h]
\centering
\centering
\caption{Intent distribution. Each sample contributes one row per rule that fires.}
\label{tab:intent-dist}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lr@{\hskip 1.5em}lr}
\toprule
MIND & Share & Beauty & Share \\
\midrule
Personalized & 35.8\% & Personalized   & 18.9\% \\
Exploratory  & 20.1\% & Complementary  & 29.6\% \\
Trending     & 32.5\% & Trending       & 36.7\% \\
Zeitgeist    & 11.6\% & Brand-loyalty  & 14.8\% \\
\bottomrule
\end{tabular}
\end{table}

The Amazon categories come from the 2023 release~\citep{hou2024blair} at the \texttt{5core/timestamp} variant. Steam~\citep{kang2018sasrec} maps fine category to the first tag, giving $210$ values at $99.5\%$ coverage, and brand to publisher with developer fallback. The same four rules at the same thresholds fire in very different proportions across catalogs, making four replications informative rather than redundant.

\subsection{Protocol Index}
\label{app:protocol}

Numbers in this paper are measured under three serving protocols and, for Steam, over two evaluation sets. Table~\ref{tab:protocol} maps each headline number to the protocol it was measured under, so that numbers that differ because the protocol differs are not read as inconsistencies.

\begin{table}[h]
\caption{Every headline \sys number and the protocol behind it. Oracle-routed uses the rule-derived label of the held-out event and is a diagnostic upper bound; label-free arms use no such annotation. Round-robin is Equation~\ref{eq:roundrobin}.}
\label{tab:protocol}
\begin{center}
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\footnotesize
\begin{tabular}{llllll}
\toprule
Number & Metric & Routing & Fusion & Evaluation set & Reported in \\
\midrule
Beauty $0.0362$ & N@10 & oracle & none & $43{,}982$-item catalog, $2{,}048$ rows & Table~\ref{tab:oracle-summary} \\
Beauty $0.0361$ & N@10 & label-free & round-robin & same rows & Table~\ref{tab:labelfree} \\
Beauty $0.0200$ & N@10 & label-free & MQ-RL fused & same rows & Table~\ref{tab:labelfree} \\
Beauty $0.0679$/$0.0429$ & R@5/N@5 & label-free & round-robin & 2014 release, $12{,}094$ items & Table~\ref{tab:gloss-ref} \\
MIND $0.476$ & N@10 & oracle & none & impression pools & Table~\ref{tab:oracle-summary} \\
MIND $0.4596$ & N@10 & label-free & round-robin & same rows & Table~\ref{tab:labelfree} \\
MIND $0.4764$ & N@10 & label-free & score-norm. & same rows & Table~\ref{tab:fusion-strategies} \\
Steam $0.4574$ & N@10 & oracle & none & capped catalog, replication rows & Table~\ref{tab:oracle-summary} \\
Steam $0.2902$ & N@10 & label-free & round-robin & same rows & Table~\ref{tab:labelfree-datasets} \\
Steam $0.1835$ & N@10 & label-free & four lanes fused & all $459{,}249$ test purchases & Table~\ref{tab:steam-published} \\
\bottomrule
\end{tabular}%
}
\end{center}
\end{table}


\subsection{Reproducibility Details}
\label{app:repro}

The main text specifies the policy, retriever, intent rules, reward definitions, and evaluation protocol in summary form. A generated appendix, produced by reading the launch scripts rather than from memory, supplies the remainder: every hyper-parameter of the GRPO runs, the exact format reward, the per-task NDCG cutoffs together with the reason each was chosen, every prompt and system-prompt template, and the intent-rule code.

\end{document}
