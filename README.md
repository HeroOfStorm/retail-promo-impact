# Can retail promotions predict sales? Did a price cut cause them?

**Second project · [Who should get a retention credit?](retention/README.md)**

An EconML and DoWhy study of discount targeting, with a separate check on a randomized email experiment.

**Forecasting.** For 20 Rossmann stores, including the promotion calendar reduced four-week forecast error from **15.9% to 10.4%**. I would use that calendar when the schedule is available in advance.

**Pricing.** For one Walmart product, the apparent sales effect was larger on a date when the price never changed. I would leave incremental revenue out of the business case until a controlled pilot confirms the effect.

![Walmart placebo gaps exceed the post-cut estimates under three methods. Rossmann forecast error is lowest with promotion dates.](results/evidence.png)

This independent study uses two historical datasets. A separate [simulation with a known treatment effect](SIMULATION.md) checks the estimators under controlled conditions. The simulation's 5% discount and margin assumptions apply only to that exercise.

## 1. Walmart M5 — testing a price change

The [screen](pricing.py) examined **535,640 daily observations** across 28 items and 10 stores in a subset of [Walmart M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). It kept complete seven-day weeks with a recorded price. After 12 consecutive weeks at a stable price, 18 store-item prices fell by 4–6%. Fourteen had at least three other stores selling the same item at the same starting price that kept it unchanged in the event week. These counts include related changes within one rollout.

For item `FOODS_1_046`, one Texas store moved from $0.98 to $0.94 in the week starting February 14, 2015. The other two followed a week later. Four California and three Wisconsin stores held at $0.98. The data show a price change, but do not identify the retailer's intent.

I omitted the transition week, fit on the previous 12 weeks, then compared the next four full weeks with the estimated full-price path. Texas stores averaged **40.75 units per store per week** after the change. To check for false signals, I also moved the change date back four weeks, fit on the first eight untreated weeks and scored the final four untreated weeks.

| Method | Estimated units at full price | Observed minus estimated | Gap on the placebo date |
|---|---:|---:|---:|
| Difference-in-differences | 36.03 | +4.72 | +16.99 |
| Synthetic control | 41.15 | −0.40 | +8.58 |
| CausalImpact | 34.44 | +6.31 | +15.43 |

All values are weekly averages per store. The placebo column covers four weeks during which **all ten stores still charged $0.98**.

- Difference-in-differences adjusts the seven-store average by its historical gap from Texas. The Texas average rose from 33.6 to 48.0 between the last two four-week periods before the cut, while comparison stores fell from 34.3 to 32.8. Parallel trends look doubtful.
- Synthetic control fits nonnegative weights summing to one on the seven stores. A short pre-period can produce a close fit that fails on new weeks.
- The Python implementation of CausalImpact uses a state-space model with the comparison-store mean as its predictor. This requires a stable relationship over time.

**Decision.** The models disagree on direction and all three fail the placebo check. Regional shocks, stock availability and a short baseline could explain the gaps. A stronger test would randomize price changes across matched stores and track availability, total contribution and substitution to related products.

**Margin sensitivity.** Under the DiD estimate, the modeled contribution change shifts from +$0.16 to −$0.78 per store-week as assumed unit cost rises from $0.60 to $0.80. The calculation is `(0.94 − cost) × observed units − (0.98 − cost) × estimated full-price units`. These costs are hypothetical and the causal effect is unresolved. [All three scenarios and placebo errors](results/pricing.csv)

## 2. Rossmann — forecasting with a promotion calendar

I used the first 20 store IDs in [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data), January through July 2015. Each store has 212 days. The [backtest](forecast.py) starts with 128 days of training, then refits at each new 28-day window. Each of the 1,680 test observations is scored once.

| Forecast window in 2015 | Repeat last week | Four-week weekday mean | Prophet | Prophet with promotion dates |
|---|---:|---:|---:|---:|
| May 9 – June 5 | 28.3% | 29.2% | 14.0% | **11.9%** |
| June 6 – July 3 | 30.3% | 21.8% | 17.9% | **10.0%** |
| July 4 – July 31 | 27.3% | 15.9% | 15.6% | **9.3%** |
| **Pooled WAPE** | **28.7%** | **22.2%** | **15.9%** | **10.4%** |

Weighted absolute percentage error (WAPE) is the sum of absolute daily errors divided by total actual sales. Closed days contribute errors even when actual sales are zero. High-volume stores have greater influence. [Full scores](results/rossmann.csv)

Both Prophet models use a flat trend, weekly seasonality and state holidays. The second adds the recorded promotion flag. Neither sees future customer counts, observed opening status or future sales. This retrospective comparison assumes the recorded promotion and holiday schedules were available at the forecast date. Schedule revisions, other stores and other seasons need separate testing. The improvement measures predictive value and cannot establish incremental promotional sales.

## Reproduce the analysis

Use a Python 3.12 virtual environment. From the repository root, install the pinned dependencies and create a local data directory.

```bash
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://raw.githubusercontent.com/cran/m5/cb7fc3c79fdfc576fc1e99523402640b87801973/data/tiny_m5.rda -o data/tiny_m5.rda
```

The [tiny_m5 documentation](https://rdrr.io/cran/m5/man/tiny_m5.html) defines the fields. The loader verifies the file's SHA-256 digest. For Rossmann, place the competition's unzipped `train.csv` in `data/`. An authenticated Kaggle CLI can download the training file with `kaggle competitions download -c rossmann-store-sales -f train.csv -p data`. Extract it if compressed. The published run used the January–July 2015 records for stores 1–20 from this [copy of the training file](https://github.com/SuyashLakhotia/RossmannStoreSales/blob/master/data/train.csv), Git blob `3c07a69870c2d50f7120df84f90378703c78e599`. Follow the respective data providers' terms.

```bash
python report.py --track
python -m unittest -v
python study.py
```

The report regenerates both CSVs and the figure. The optional `--track` flag logs parameters, metrics and aggregate outputs to a local MLflow file store under `mlruns/`. The simulation runs independently. Two integration tests skip when the data files are absent. The other tests cover future-data leakage, calendar alignment, panel gaps, zero-sales days, synthetic-control constraints, margin arithmetic and recovery of known effects. No raw retailer data or tracking logs are committed.
