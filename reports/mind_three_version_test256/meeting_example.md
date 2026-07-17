# Qualitative Example: Personalized Retrieval

## Input Evidence

**Long-term history**

- Former NFL lineman Justin Bannan arrested for attempted murder
- NFL Week 8 Power Rankings: Old-school football rules the day
- Potential trade targets for all 32 NFL teams at the 2019 deadline
- G.M. workers approve contract and end U.A.W. strike

**Current session**

- NFL midseason report cards: 32 things we learned while grading the teams
- NBA suspends Karl-Anthony Towns and Joel Embiid after their fight
- Celebrity couples with large age gaps

The policy does not see the candidate list or target news.

## V2 Step 375 Output

```json
<answer>
{
  "query": "This user may be interested in news covering NFL team performance evaluations, player trades, and defensive line developments, particularly involving former or active linemen like Justin Bannan. They also show consistent interest in sports-related controversies, including on-field conflicts between players such as Karl-Anthony Towns and Joel Embiid, and broader league dynamics like power rankings and midseason assessments. Additionally, the user has shown engagement with labor-related developments in major U.S. industries, specifically involving General Motors and its union negotiations. Reporting angles focusing on real-world consequences of sports decisions, player behavior, and corporate labor outcomes are likely to resonate with their long-term preferences."
}
</answer>
```

## Frozen Retriever Output

| Rank | News | Ground truth |
|---:|---|---|
| 1 | 'Monday Night Football' commentator under fire after belittling criticism of 49ers kicker for missed field goal | Yes |
| 2 | Colorado's buffalo mascot, Ralphie V, gets the boot for being too fast | No |
| 3 | 2020 Ford Explorer launch hardly went according to plan, company admits | No |
| 4 | Bode Miller delivered his twin boys after midwife did not make it in time for the birth | No |
| 5 | Sarah Palin says she is fighting to repair her marriage | No |

| Metric | Value |
|---|---:|
| First relevant rank | 1 |
| NDCG@10 | 1.000 |
| Recall@5 | 1.000 |
| Parse success | 1.000 |
| Query length | 102 tokens |

## Slide Takeaway

Without seeing candidates or the target article, GRPO converts repeated NFL behavior into a retrieval-oriented
description. The frozen retriever then places the actual next clicked article at rank 1.

Source row: `test-0060` from the fixed causal MIND test-256 set.
