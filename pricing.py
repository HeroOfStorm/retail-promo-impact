"""Screen store-level price changes and audit one Texas event in tiny_m5."""
from hashlib import sha256
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pyreadr
from causalimpact import CausalImpact

from study import predict, rms

M5_DIGEST = "3a15a73058f975b02c9c36d0c0cdb7bd322367bf253cc5492dff7fe5db1a464d"
ITEM = "FOODS_1_046"
TRANSITION = pd.Timestamp("2015-02-14")
PRE = 12
POST = 4


def weekly(path):
    if sha256(Path(path).read_bytes()).hexdigest() != M5_DIGEST:
        raise ValueError("Unexpected data version. Use the tiny_m5 file in the README.")
    data = pyreadr.read_r(str(path))["tiny_m5"]
    data["date"] = pd.to_datetime(data.date)
    keys = ["store_id", "item_id"]
    if len(data) != 535640 or data.duplicated(keys + ["date"]).any():
        raise ValueError("Incomplete panel or duplicate product-store dates.")
    panel = data.groupby(keys + ["wm_yr_wk"], as_index=False).agg(
        start=("date", "min"), units=("value", "sum"), price=("sell_price", "first"),
        levels=("sell_price", "nunique"), days=("sell_price", "count"))
    if panel.levels.max() > 1:
        raise ValueError("Expected one weekly price.")
    return panel.loc[panel.days == 7].sort_values(keys + ["start"]).copy()


def screen(panel):
    """Match only on product, week and prior price. Never select on sales."""
    g = panel.groupby(["store_id", "item_id"])
    prior = g.price.shift()
    eligible = g.start.diff(PRE).eq(pd.Timedelta(weeks=PRE))
    for lag in range(2, PRE + 1):
        eligible &= g.price.shift(lag).eq(prior)
    events = panel.loc[eligible, ["item_id", "start", "store_id", "price"]].copy()
    events["prior"] = prior
    events["flat"] = events.price.eq(events.prior)
    events["cut"] = (100 * (1 - events.price / events.prior)).between(4, 6)
    grouped = events.groupby(["item_id", "start", "prior"])[["cut", "flat"]].sum()
    return grouped[grouped.cut > 0].reset_index()


def case(panel):
    """Omit the staggered transition and retain four full weeks after repricing."""
    rows = panel.loc[panel.item_id == ITEM]
    dates = pd.date_range(TRANSITION - pd.Timedelta(weeks=PRE), periods=PRE + 1 + POST, freq="7D")
    sales, price = [rows.pivot(index="start", columns="store_id", values=v).loc[dates]
                    for v in ("units", "price")]
    tx = sales.columns.str.startswith("TX_")
    if not (tx.sum() == 3 and (~tx).sum() == 7 and not sales.isna().any().any()
            and price.iloc[:PRE].eq(.98).all().all()
            and price.loc[:, ~tx].eq(.98).all().all()
            and price.iloc[PRE + 1:, tx].eq(.94).all().all()):
        raise ValueError("Store eligibility or pricing changed.")
    kept = sales.drop(TRANSITION)
    return kept.loc[:, tx].mean(axis=1).to_numpy(), kept.loc[:, ~tx].to_numpy().T


def paths(target, controls, cut):
    estimates, _ = predict(target, controls, cut)
    # Use one predictor, the seven-store mean, for this short series.
    data = np.column_stack([target, controls.mean(axis=0)])
    np.random.seed(42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = CausalImpact(data, [0, cut - 1], [cut, len(target) - 1])
    estimates["CausalImpact"] = model.inferences["preds"].to_numpy()
    return estimates


def audit(target, controls):
    actual = target[PRE:]
    models = paths(target, controls, PRE)
    placebo = paths(target[:PRE], controls[:, :PRE], PRE - POST)
    rows = []
    for name, fit in models.items():
        base = fit[PRE:]
        simulated_gap = target[PRE-POST:PRE] - placebo[name][-POST:]
        # Changes in revenue and contribution per store-week, conditional on the model.
        delta = .94 * actual.mean() - .98 * base.mean()
        gap = (actual - base).mean()
        rows.append(dict(method=name, baseline=base.mean(), gap=gap,
                         placebo_gap=simulated_gap.mean(), placebo_rmse=rms(simulated_gap),
                         revenue_change=delta, contribution_cost_060=delta - .60 * gap,
                         contribution_cost_080=delta - .80 * gap))
    report = pd.DataFrame(rows)
    if not np.isfinite(report.iloc[:, 1:].to_numpy()).all():
        raise ValueError("Model produced a non-finite result.")
    return report


def run(path):
    panel = weekly(path)
    events = screen(panel)
    target, controls = case(panel)
    report = audit(target, controls)
    return events, report


if __name__ == "__main__":
    import sys

    events, report = run(sys.argv[1])
    print(events.to_string(index=False))
    print(report.to_string(index=False))
    report.to_csv("results/pricing.csv", index=False, float_format="%.5f")
