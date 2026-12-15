"""Four-week rolling-origin evaluation on the first 20 Rossmann stores."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 28
FOLDS = 3
DATES = pd.date_range("2015-01-01", "2015-07-31")
STORES = range(1, 21)
MODELS = ["Last week", "Four-week mean", "Prophet", "Prophet + promo"]


def load_sales(path):
    frame = pd.read_csv(path, usecols=["Store", "Date", "Sales", "Promo", "StateHoliday"],
                        parse_dates=["Date"], dtype={"StateHoliday": str})
    frame = frame[frame.Store.isin(STORES) & frame.Date.isin(DATES)].copy()
    if (len(frame) != len(STORES) * len(DATES) or frame.duplicated(["Store", "Date"]).any()
            or frame.isna().any().any() or not frame.Promo.isin([0, 1]).all()):
        raise ValueError("Expected complete, unique sales and calendar records for stores 1–20.")
    frame["holiday"] = (frame.StateHoliday != "0").astype(int)
    return (frame.rename(columns={"Date": "ds", "Sales": "y"})
            .sort_values(["Store", "ds"]).reset_index(drop=True))


def seasonal(history):
    """Repeat the last week and the mean of the last four matching weekdays."""
    weeks = np.asarray(history[-28:]).reshape(4, 7)
    return np.tile(weeks[-1], 4), np.tile(weeks.mean(axis=0), 4)


def fit_prophet(train, calendar, promo):
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    model = Prophet(weekly_seasonality=True, daily_seasonality=False,
                    yearly_seasonality=False, growth="flat", uncertainty_samples=0)
    model.add_regressor("holiday", standardize=False)
    if promo:
        model.add_regressor("Promo", standardize=False)
    model.fit(train, seed=42)
    return model.predict(calendar)["yhat"].clip(lower=0).to_numpy()


def evaluate(frame):
    records = []
    for store, data in frame.groupby("Store"):
        for fold in range(FOLDS):
            cut = len(data) - HORIZON * (FOLDS - fold)
            train, test = data.iloc[:cut], data.iloc[cut:cut + HORIZON]
            calendar = test[["ds", "holiday", "Promo"]]
            estimates = [*seasonal(train.y.to_numpy()),
                         fit_prophet(train, calendar, False),
                         fit_prophet(train, calendar, True)]
            scored = test[["Store", "ds", "y"]].copy()
            scored["fold"] = fold + 1
            for name, estimate in zip(MODELS, estimates, strict=True):
                scored[name] = estimate
            records.append(scored)
    return pd.concat(records, ignore_index=True)


def score(rows, name):
    """Pool absolute errors across store-days, including zero-sales days."""
    if rows[name].isna().any() or rows.y.sum() <= 0:
        raise ValueError("Predictions and positive total sales required.")
    return float(100 * (rows.y - rows[name]).abs().sum() / rows.y.sum())


def summarize(pred):
    rows = []
    for fold, data in [*pred.groupby("fold"), ("Pooled", pred)]:
        rows.append(dict(fold=str(fold), start=str(data.ds.min().date()),
                         end=str(data.ds.max().date()), store_days=len(data),
                         **{name: score(data, name) for name in MODELS}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    results = summarize(evaluate(load_sales(Path(sys.argv[1]))))
    print(results.to_string(index=False))
    results.to_csv("results/rossmann.csv", index=False, float_format="%.5f")
