# bi-forecast-lab

Compare forecasting methods honestly before a forecast reaches a business
decision, and track subscription KPIs with numbers that add up. Every method
is backtested on the same rolling forecast origins with no look-ahead, and the
MRR waterfall reconciles exactly to the change in total MRR.

Two command-line tools and a Python API. No dependencies beyond Python.

| Tool | What it does |
|---|---|
| `forecastbench` | Rolling-origin backtest of naive, seasonal naive, moving average, exponential smoothing, Holt, Holt-Winters and linear trend; MAE, RMSE, MAPE, sMAPE and MASE; ranks the methods and forecasts the next h periods with the best one |
| `kpitrack` | Monthly MRR, ARR, MRR waterfall (new, expansion, contraction, churned), active customers, logo churn, GRR and NRR, with flags for months that move far from their own history |

## Install

```
pip install git+https://github.com/rishaalam43/bi-forecast-lab
```

## forecastbench

```
forecastbench examples/monthly_sales.csv --horizon 12 --origins 12
```

```
series: (all)  n=72  horizon=12  origins=12  season=12  ranked by MASE

rank  method                MAE      RMSE     MAPE%    sMAPE%      MASE
   1  holt_winters        8.246     9.717     2.854     2.851     0.471
   2  linear_trend       16.819    19.592     5.854     5.850     0.964
   3  seasonal_naive     18.514    20.843     6.436     6.711     1.062
   4  ses                23.936    29.052     8.265     8.451     1.367
   5  moving_average     23.908    28.872     8.263     8.483     1.369
   6  naive              24.157    29.329     8.341     8.527     1.379
   7  holt               79.087   101.112    27.368    29.001     4.503
MAPE skips zero actuals: none occurred.

best: holt_winters refit on all 72 points (parameters: alpha=0.05, beta=0.1, gamma=0.3)
date          forecast
2026-01-01        283.86
2026-02-01        292.57
2026-03-01        307.66
2026-04-01        322.83
2026-05-01        326.51
2026-06-01        339.02
2026-07-01        342.32
2026-08-01        324.52
2026-09-01        319.58
2026-10-01        311.45
2026-11-01        303.68
2026-12-01        298.39
```

How the backtest works: with 72 points, horizon 12 and 12 origins, the first
origin trains on the first 49 months and forecasts months 50 to 61; each later
origin moves one month forward (`--step`). Each method sees only the months
before its origin, and Holt, Holt-Winters and simple exponential smoothing
pick their smoothing parameters by grid search on that training part alone.
MAE, RMSE, MAPE and sMAPE are pooled over all forecasts; MASE divides each
origin's MAE by the in-sample one-step seasonal naive MAE of its training data
and averages over origins (below 1 means smaller errors than that in-sample
benchmark). MAPE leaves out zero actuals and says how many it left out.

Holt's method ranks last here: tuned on one-step-ahead error, it chooses a fast
trend that follows the seasonal swing and then extrapolates it twelve months.
That is the kind of result a backtest exists to expose.

Several series in one file, with the forecasts also written to CSV:

```
forecastbench examples/regional_sales.csv --series-col region --horizon 6 --origins 12 --out forecast.csv --fail-on-no-skill
```

```
series: north  n=72  horizon=6  origins=12  season=12  ranked by MASE

rank  method                MAE      RMSE     MAPE%    sMAPE%      MASE
   1  holt_winters        3.748     4.586     2.266     2.264     0.343
   2  seasonal_naive     10.502    11.624     6.367     6.645     0.963
   3  linear_trend       20.447    22.308    12.241    11.977     1.872
   4  naive              26.208    31.260    15.457    15.496     2.398
   5  ses                26.557    31.454    15.663    15.695     2.430
   6  moving_average     29.490    33.556    17.396    17.396     2.696
   7  holt               42.061    53.857    24.500    25.644     3.855
MAPE skips zero actuals: none occurred.

best: holt_winters refit on all 72 points (parameters: alpha=0.05, beta=0.05, gamma=0.5)
date          forecast
2026-01-01        152.11
2026-02-01        167.71
2026-03-01        188.48
2026-04-01        197.40
2026-05-01        205.51
2026-06-01        211.72

series: south  n=72  horizon=6  origins=12  season=12  ranked by MASE

rank  method                MAE      RMSE     MAPE%    sMAPE%      MASE
   1  linear_trend       13.279    14.992    14.712    14.530     0.930
   2  ses                13.749    15.673    15.040    15.051     0.963
   3  moving_average     15.054    17.455    16.739    16.509     1.055
   4  holt_winters       15.628    18.604    17.288    17.197     1.097
   5  naive              18.057    21.642    20.181    19.688     1.264
   6  seasonal_naive     20.520    23.036    22.555    22.800     1.439
   7  holt               20.855    24.969    23.594    22.144     1.461
MAPE skips zero actuals: none occurred.

best: linear_trend refit on all 72 points (parameters: slope=0.0145)
date          forecast
2026-01-01         91.11
2026-02-01         91.13
2026-03-01         91.14
2026-04-01         91.16
2026-05-01         91.17
2026-06-01         91.19
```

The south series is mostly noise around a flat level, and the winning methods
there are close to each other; treat a ranking with small gaps as a tie.
`--fail-on-no-skill` returns exit status 1 if a naive benchmark (`naive` or
`seasonal_naive`) ranks first for any series, i.e. no method earned its
complexity; here it returned 0. Other options: `--metric` (mae, rmse, mape,
smape, mase), `--season`, `--window`, `--methods`, `--json`. Bad input returns
exit status 2.

## kpitrack

```
kpitrack examples/subscriptions.csv --fail-on-flag
```

```
month           MRR           ARR         new   expansion  contraction     churned     net new   cust    churn      GRR      NRR
2024-01   14,640.00    175,680.00           -           -            -           -           -    110        -        -        -
2024-02   16,100.02    193,200.24    1,840.00       99.01       131.99      347.00    1,460.02    117     2.7%    96.7%    97.4%
2024-03   16,484.34    197,812.08      842.00      121.21       131.89      447.00      384.32    122     2.6%    96.4%    97.2%
2024-04   16,682.94    200,195.28      590.00       44.08        90.48      345.00      198.60    127     4.1%    97.4%    97.6%
2024-05   16,787.49    201,449.88      494.00       72.94       160.81      301.58      104.55    131     1.6%    97.2%    97.7%
2024-06   18,167.59    218,011.08    1,841.00      246.17       208.07      499.00    1,380.10    139     0.8%    95.8%    97.3%
2024-07   18,827.01    225,924.12    1,045.00      105.23       246.18      244.63      659.42    143     0.7%    97.3%    97.9%
2024-08   20,291.64    243,499.68    1,240.00      420.64        48.01      148.00    1,464.63    151     1.4%    99.0%   101.2%
2024-09   20,413.64    244,963.68      742.00      171.29       243.29      548.00      122.00    157     1.3%    96.1%    96.9%
2024-10   20,340.81    244,089.72      344.00      334.44       131.81      619.46      -72.83    160     1.9%    96.3%    98.0%
2024-11   21,461.80    257,541.60    1,340.00      312.90       238.32      293.59    1,120.99    165     3.1%    97.4%    98.9%
2024-12   21,264.86    255,178.32      741.00      418.17       172.63    1,183.48     -196.94    167     4.2%    93.7%    95.6%
2025-01   22,508.50    270,102.00    1,191.00      512.20        78.89      380.67    1,243.64    171     3.0%    97.8%   100.2%
2025-02   23,036.78    276,441.36    1,442.00      130.04       184.26      859.50      528.28    177     1.2%    95.4%    95.9%
2025-03   24,190.41    290,284.92    1,690.00      312.84       172.84      676.37    1,153.63    181     3.4%    96.3%    97.7%
2025-04   22,464.99    269,579.88    1,093.00      208.66       193.10    2,833.98   -1,725.42    167    11.6%    87.5%    88.3%
2025-05   22,616.91    271,402.92      644.00      607.83        37.35    1,062.56      151.92    166     4.2%    95.1%    97.8%
2025-06   24,057.93    288,695.16    1,540.00      620.67        73.65      646.00    1,441.02    172     2.4%    96.8%    99.6%
2025-07   24,555.36    294,664.32      841.00      342.45       566.01      120.01      497.43    180     0.6%    97.1%    98.6%
2025-08   24,421.61    293,059.32      993.00      465.46       544.46    1,047.75     -133.75    181     3.3%    93.5%    95.4%
2025-09   25,804.52    309,654.24      992.00      640.34       141.92      107.51    1,382.91    187     1.1%    99.0%   101.6%
2025-10   26,913.61    322,963.32      742.00      965.69       293.81      304.79    1,109.09    191     2.1%    97.7%   101.4%
2025-11   27,331.20    327,974.40      842.00      331.83       338.38      417.86      417.59    194     2.6%    97.2%    98.4%
2025-12   27,774.42    333,293.04    1,491.00      177.52       312.22      913.08      443.22    195     4.1%    95.5%    96.2%

waterfall reconciles with MRR change every month: yes

flags (k=5 MADs, min history 12):
  2025-04  churned_mrr             2,834  median 413.8  MAD 127.2  (19.0 MADs)
  2025-04  grr                    0.8749  median 0.9657  MAD 0.007552  (12.0 MADs)
  2025-04  logo_churn_rate         0.116  median 0.02237  MAD 0.009002  (10.4 MADs)
  2025-04  nrr                    0.8835  median 0.9765  MAD 0.004397  (21.1 MADs)
  2025-07  contraction_mrr           566  median 160.8  MAD 47.26  (8.6 MADs)
  2025-08  contraction_mrr         544.5  median 166.7  MAD 56.47  (6.7 MADs)
  2025-09  nrr                     1.016  median 0.9767  MAD 0.00721  (5.5 MADs)
```

The exit status was 1 because months were flagged. The example data contain
one planted event, a month of heavy churn (2025-04), and all four of its
churn-related KPIs are flagged. The 2025-07, 2025-08 and 2025-09 flags were not
planted; they come from ordinary random draws in the simulation, which shows
that with a year or two of history the median absolute deviation is small and
the rule will raise some false alarms. Raise `--k` or `--min-history` to make
it stricter, and review each flag before acting on it.

- Definitions, per month against the previous month: **new** is MRR from
  customers who had none last month (returning customers count as new),
  **expansion** and **contraction** are increases and decreases for continuing
  customers, **churned** is last month's MRR of customers who now have none.
  Logo churn rate = churned customers / customers active last month;
  GRR = (start MRR - contraction - churned) / start MRR;
  NRR = (start MRR + expansion - contraction - churned) / start MRR.
- Amounts are summed as exact decimals, so MRR(this month) - MRR(last month) =
  new + expansion - contraction - churned holds exactly, and the tool checks it.
- Monitored KPIs: net new MRR, new, expansion, contraction and churned MRR,
  logo churn rate, GRR and NRR. A month is flagged when its value is more than
  `--k` (default 5) median absolute deviations from the median of all earlier
  months, once `--min-history` (default 12) earlier months exist.
- A month with no rows at all is rejected (exit status 2) rather than read as
  every customer churning. `--json` prints the full table and the flags.

The example data are synthetic: `examples/make_examples.py` regenerates all
three CSV files from fixed random seeds.

## Python API

```python
from biforecast import compare, read_series, monthly_mrr, track

dates, values = read_series("examples/monthly_sales.csv")["(all)"]
report = compare(values, horizon=12, origins=12, season=12, metric="mase")
print(report["best"], report["forecast"][:3])

records = [("c1", "2025-01", "99.00"), ("c1", "2025-02", "149.00"), ("c2", "2025-02", "49.00")]
kpis = track(monthly_mrr(records), k=5, min_history=12)
assert kpis["reconciles"]
```

## Limits

- The methods are classical, univariate and point forecasts only: no
  prediction intervals, no external drivers (price, promotions, holidays), no
  damped trend or multiplicative seasonality. Machine learning and ensemble
  models are not included; the backtest is meant to be the yardstick they are
  measured against.
- Parameters are chosen by a coarse grid (0.05 to 0.9) on one-step-ahead error,
  which can favour settings that forecast badly over long horizons (see Holt
  above). Holt-Winters needs two full seasons plus one point at the earliest
  origin, or it is skipped and reported as skipped.
- Rolling origins overlap, so the errors from different origins are not
  independent; small differences between methods are not evidence that one
  is better. No statistical test of the difference is made.
- MASE is undefined (shown as n/a) when the training data have no variation;
  MAPE is unreliable for values near zero even when it is defined.
- Dates are extended for regular monthly or fixed-day spacing; for irregular
  dates the forecast rows are labelled t+1, t+2, ...
- kpitrack assumes one MRR figure per customer per month and contiguous months.
  It does not handle currencies, discounts, one-off revenue or mid-month
  proration, and flags are skipped while a KPI's history has zero MAD (for
  example a KPI that has always been exactly zero).
- All numbers shown above come from synthetic data and say nothing about the
  accuracy of these methods on any real business series.

## Research context

Part of the author's research on predictive business analytics. Alam (2026)
compared traditional, ensemble, and deep learning models for predictive
business analytics in digital commerce and reported that ensemble models
reduced demand-forecasting error to as low as 8.6%, compared with 18.5% for
traditional models. This repository does not reproduce those figures; it
provides the backtesting discipline needed to compare forecasting methods
fairly, on the same origins and the same metrics, before they inform business
decisions. See also Mahmood and Alam (2025). A sibling repository,
[maintain-ai](https://github.com/rishaalam43/maintain-ai), is part of the same
toolkit.

- Alam, R. (2026). A comparative study of machine learning models for predictive business analytics in digital commerce (2018–2026). American Journal of Advanced Technology and Engineering Solutions, 6(1), 545–582. https://doi.org/10.63125/2hj6p796
- Mahmood, H., & Alam, R. (2025). Strengthening United States economic competitiveness through AI-driven workforce transformation and organizational innovation systems. American Journal of Interdisciplinary Studies, 6(3), 215–253. https://doi.org/10.63125/ajcg2n60

## Development

```
pip install -e . pytest
pytest
```

MIT License.
