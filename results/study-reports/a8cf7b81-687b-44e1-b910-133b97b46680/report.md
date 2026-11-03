# Study: pilot-azure

- Run: `a8cf7b81-687b-44e1-b910-133b97b46680`, 2026-11-03T12:45:59+00:00
- Model: `gpt-4o`; judge: `deepseek-v4-pro`
- Questions: 10

## Multi-agent vs single-agent, by dependency

Paired over the questions both arms answered. A win means one arm's answer was judged correct and the other's was not. Accuracy delta is multi minus single, with a 95% paired bootstrap interval. Ratios are multi / single means.

| slice | n | multi wins | single wins | ties | accuracy delta | relative change | token ratio | cost ratio | latency ratio |
|---|---|---|---|---|---|---|---|---|---|
| all | 10 | 1 | 2 | 7 | -10.0 pts [-40.0, +20.0] | -20.0% | 1.31x | n/a | 1.36x |
| independent | 4 | 1 | 1 | 2 | +0.0 pts [-75.0, +75.0] | 0.0% | 0.89x | n/a | 1.06x |
| partial | 3 | 0 | 0 | 3 | +0.0 pts [+0.0, +0.0] | 0.0% | 1.50x | n/a | 1.44x |
| strong | 3 | 0 | 1 | 2 | -33.3 pts [-100.0, +0.0] | -100.0% | 1.90x | n/a | 1.72x |

## Arms

Accuracy is the share judged correct, with a 95% bootstrap interval. Cost is unpriced: no model prices were configured.

| arm | slice | n | accuracy | fact recall | citation precision | citation recall | tokens (mean) | cost USD (mean) | latency s (mean) | latency s (p95) | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single | all | 10 | 50.0% [20.0, 80.0] | 67.5% | 79.2% | 86.8% | 49,148 | unpriced | 21.40 | 28.38 | 0 |
| single | independent | 4 | 75.0% [25.0, 100.0] | 93.8% | 91.7% | 100.0% | 58,700 | unpriced | 21.97 | 29.03 | 0 |
| single | partial | 3 | 33.3% [0.0, 100.0] | 48.3% | 83.3% | 83.3% | 45,734 | unpriced | 22.27 | 25.60 | 0 |
| single | strong | 3 | 33.3% [0.0, 100.0] | 51.7% | 58.3% | 72.8% | 39,826 | unpriced | 19.79 | 22.02 | 0 |
| multi | all | 10 | 40.0% [10.0, 70.0] | 55.0% | 88.1% | 61.7% | 64,179 | unpriced | 29.13 | 39.12 | 0 |
| multi | independent | 4 | 75.0% [25.0, 100.0] | 81.2% | 100.0% | 93.8% | 52,039 | unpriced | 23.36 | 32.89 | 0 |
| multi | partial | 3 | 33.3% [0.0, 100.0] | 41.7% | 77.8% | 36.1% | 68,788 | unpriced | 32.03 | 33.55 | 0 |
| multi | strong | 3 | 0.0% [0.0, 0.0] | 33.3% | 80.0% | 44.4% | 75,757 | unpriced | 33.94 | 41.85 | 0 |

## Where multi-agent wins

| id | dependency | question | single | multi | single tokens | multi tokens |
|---|---|---|---|---|---|---|
| q055 | independent | Under SEBI's Core Settlement Guarantee Fund norms for clearing corporations, what minimum shares of the Minimum Required Corpus must the clearing corporation and the stock exchange contribute, by which day of each month is the next month's MRC determined, and how much of the clearing corporation's own resources comes ahead of the Core SGF in the default waterfall? | partial | correct | 49,552 | 56,859 |

## Where multi-agent loses

| id | dependency | question | single | multi | single tokens | multi tokens |
|---|---|---|---|---|---|---|
| q001 | strong | The easing cycle the RBI's Monetary Policy Committee began in February 2025 eventually ended with a rate hike. At which MPC meeting (number and dates) did that first hike happen and to what level was the repo rate raised, what was the repo rate just before it, and at which earlier meeting had the repo rate been set to that pre-hike level? | correct | incorrect | 32,068 | 65,900 |
| q003 | independent | How did the MPC's projection of full-year CPI inflation for 2026-27 change across its April, June, August and October 2026 policy resolutions? | correct | incorrect | 106,105 | 69,900 |
