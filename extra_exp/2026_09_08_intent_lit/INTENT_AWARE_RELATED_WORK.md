# Intent-Aware Retrieval & Recommendation — Prior Work

Systematic search prompted by the question *"is there precedent for intent-conditioned retrieval?"*
All links verified 2026-09-08.

---

## 1. Survey

| Paper | Venue | Links |
|---|---|---|
| Dietmar Jannach, Markus Zanker. **A Survey on Intent-aware Recommender Systems.** | ACM TORS 3(2), Art. 23, Dec 2024 | [DOI](https://dl.acm.org/doi/10.1145/3700890) · [arXiv:2406.16350](https://arxiv.org/abs/2406.16350) |

**Relation to us.** Establishes intent-aware recommendation as an existing research direction with its
own taxonomy, so our framing is positioned inside a recognised line rather than presented as a new
concept. Useful as the single citation that legitimises the problem setting.

---

## 2. Explicit intent modelling

| Paper | Venue | Links |
|---|---|---|
| Rishabh Mehrotra, Mounia Lalmas, Doug Kenney, Thomas Lim-Meng, Golli Hashemian. **Jointly Leveraging Intent and Interaction Signals to Predict User Satisfaction with Slate Recommendations.** | WWW 2019, pp. 1256–1267 | [DOI](https://dl.acm.org/doi/10.1145/3308558.3313613) · [Spotify Research](https://research.atspotify.com/publications/jointly-leveraging-intent-and-interaction-signals-to-predict-user-satisfaction-with-slate-recommendations) |
| Gabriel Bénédict, Daan Odijk, Maarten de Rijke. **Intent-Satisfaction Modeling: From Music to Video Streaming.** | ACM TORS 2(1), Aug 2023 | [DOI](https://dl.acm.org/doi/full/10.1145/3606375) · [PDF (UvA)](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/benedict-2023-intent-satisfaction.pdf) |
| Fanjuan Shi, Chirine Ghedira. **Improving Recommender Systems with an Intention-Based Algorithm Switching Strategy.** | ACM SAC 2017, pp. 1668–1673 | [DOI](https://dl.acm.org/doi/10.1145/3019612.3019761) |
| Komal Kapoor, Vikas Kumar, Loren Terveen, Joseph A. Konstan, Paul Schrater. **"I Like to Explore Sometimes": Adapting to Dynamic User Novelty Preferences.** | RecSys 2015, pp. 19–26 | [DOI](https://dl.acm.org/doi/10.1145/2792838.2800172) · [dblp](https://dblp.uni-trier.de/rec/conf/recsys/KapoorKTKS15.html) |
| Pablo Loyola, Chen Liu, Yu Hirate. **Modeling User Session and Intent with an Attention-Based Encoder-Decoder Architecture.** | RecSys 2017 | [DOI](https://dl.acm.org/doi/10.1145/3109859.3109917) |

**What each one does, and where it stops.**

- **Mehrotra et al. (Spotify).** Six music intents elicited from interviews and surveys, then used as a
  conditioning variable in a hierarchical model that predicts *satisfaction*. Intent is a label attached
  to a session, not something the system retrieves against, and each session carries a single intent.
- **Bénédict et al. (Videoland).** Replicates the Spotify methodology on a Dutch video platform with
  eight intents (explorative vs. decisive), adding random forests for accuracy and Bayesian models for
  interpretability. Same shape as above: intent explains behaviour, it does not drive retrieval.
- **Shi & Ghedira.** Four e-commerce intents (research shopping, comparative browsing, idea searching,
  hedonic) predicted from clickstream, then used to *switch* between predefined recommenders — a
  switching hybrid. Notable for a three-month field test showing CTR and purchase gains, i.e. evidence
  that acting on intent pays off in production. Still one intent and one algorithm per session.
- **Kapoor et al.** Models novelty/discovery appetite as a time-varying user state in music, and adapts
  to it. Closest in spirit to a "Trending vs. Personalized" split, but it is a scalar preference, not a
  set of parallel retrieval paths.
- **Loyola et al.** Encoder–decoder over e-commerce sessions with a second decoder that predicts the
  next session's intent, binarised as browse vs. purchase. Intent is a *prediction target* here, not a
  conditioning input to retrieval.

**Common gap.** In all five, intent is inferred and then used to select or explain a single downstream
action. None of them issues *multiple intent-conditioned retrievals in parallel and fuses the results*,
and none trains the intent-conditioned text against retrieval quality.

---

## 3. E-commerce ad retrieval — closest recent work

| Paper | Venue | Links |
|---|---|---|
| Shasvat Desai, Hong Yao, Utkarsh Porwal, Kuang-chih Lee (Walmart Global Tech). **INSPIRE: Intent-aware Neural Sponsored Product Retrieval for E-commerce.** | ECOM'26: SIGIR Workshop on eCommerce, Jul 2026, Melbourne | [arXiv:2606.23889](https://arxiv.org/abs/2606.23889) · [SIGIR eCom accepted papers](https://sigir-ecom.github.io/accepted-papers.html) |

**Relation to us.** The most recent and most similar work: intent signals used to align short, ambiguous
grocery queries with sponsored products, in a live retrieval system at Walmart scale. Worth reading
closely for how they define and obtain intent, and for the industrial framing. Differences to check when
we write our related work: whether intent is a latent signal or an explicit taxonomy, whether multiple
intents are retrieved in parallel, and whether the intent representation is trained against ranking.

---

## 4. Multi-intent retrieval in another setting

| Paper | Venue | Links |
|---|---|---|
| Zhiyuan Li, Haisheng Yu, Guangchuan Guo, Nan Zhou, Jiajun Zhang. **MuISQA: Multi-Intent Retrieval-Augmented Generation for Scientific Question Answering.** | arXiv, Nov 2025 | [arXiv:2511.16283](https://arxiv.org/abs/2511.16283) |

**Relation to us.** Different domain (scientific QA, not recommendation) but structurally the nearest
neighbour of our method: an LLM hypothesises an answer, decomposes it into intent-specific queries,
retrieves per intent, then **aggregates the fragments with Reciprocal Rank Fusion**. That is the same
decompose-retrieve-fuse skeleton we use, including RRF as the combiner. The distinction to draw is that
their decomposition is prompted rather than trained: no retrieval reward flows back into the query
generator.
