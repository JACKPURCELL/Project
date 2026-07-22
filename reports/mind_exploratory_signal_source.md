# Exploratory signal-source diagnostic (ORIGINAL definition kept)

- Scanned 1000 val-user impressions. Exploratory = category NOT in history top-5 (unchanged).
- Each cell = mean percentile of the Exploratory/Personalized target's similarity to that signal
  among all candidates. 0.5 = that signal gives no predictive edge; >0.5 = it does.

| signal | Exploratory percentile | Personalized percentile |
|---|---|---|
| history | 0.477 | 0.615 |
| session | 0.480 | 0.593 |
| trending | 0.548 | 0.495 |
| zeitgeist | 0.470 | 0.506 |
| pool | 0.490 | 0.497 |

- Exploratory rows: 436, Personalized rows: 717

## Reading

- If Exploratory's **session** or **pool** percentile is clearly > 0.5 while **history** ~ 0.5,
  then the original-definition Exploratory IS learnable — just not from long-term history.
  The fix is to lean the intent on session/context, not to redefine the label toward history.
- If every signal is ~0.5 for Exploratory, the click is genuinely near-random given available
  signals, and only a label change (or accepting a low ceiling) can help.
