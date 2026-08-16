# Yelp: how far is the target from the user's usual area

Measured on 200,000 users' held-out visits. Distance is to the **median** of that user's earlier coordinates.

| percentile | km |
|---|---|
| p10 | 0.76 |
| p25 | 2.34 |
| p50 | 6.50 |
| p75 | 16.21 |
| p90 | 375.72 |
| p95 | 1152.43 |

| radius | share of targets inside |
|---|---|
| 1 km | 12.8% |
| 2 km | 22.2% |
| 5 km | 42.7% |
| 10 km | 62.4% |
| 20 km | 79.3% |
| 50 km | 89.0% |

The radius is chosen so the lane fires on a meaningful minority rather than on almost every row (which would make it uninformative) or almost none (which would make it noise).
