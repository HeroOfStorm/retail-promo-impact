"""A regional pricing pilot with known ground truth. All data are synthetic."""
from pathlib import Path
import csv
import json

import numpy as np
from scipy.optimize import minimize

OUTPUT = Path(__file__).resolve().parent / "results"
PILOT, MARKETS, START, WEEKS = 0, 25, 104, 12
HOLDOUT = 12
PRICE, DISCOUNT, UNIT_COST = 20.0, 0.05, 12.0  # PLN
SEED = 20261215


def simulate(effect=0.09, seed=SEED):
    """Fixed pilot region, common demand shocks and heterogeneous seasonal exposure."""
    rng = np.random.default_rng(seed)
    t = np.arange(START + WEEKS)
    level = rng.uniform(830, 1170, (MARKETS, 1))
    seasonal_loading = rng.uniform(0.5, 1.5, (MARKETS, 1))
    level[0], seasonal_loading[0] = 1000, 1.20
    seasonal = 85 * np.sin(2 * np.pi * t / 52)
    shared = 0.8 * t + rng.normal(0, 15, t.size)
    noise = rng.normal(0, 19, (MARKETS, t.size))
    for j in range(1, t.size):
        noise[:, j] += 0.4 * noise[:, j - 1]
    units = np.rint(level + shared + seasonal_loading * seasonal + noise)
    # The hidden outcome is used only after estimation, as a simulation check.
    truth = units[PILOT, START:].copy()
    units[PILOT, START:] = np.rint(truth * (1 + effect))
    return units, truth


def weights(target, donors):
    """Convex combination minimizing pre-period squared errors in scaled units."""
    scale = np.std(target)
    if scale < 1e-8:
        raise ValueError("Constant target. Check the pre-period data.")
    x = (donors.T - target.mean()) / scale
    y = (target - target.mean()) / scale
    n = len(donors)
    fit = minimize(lambda w: np.mean((x @ w - y)**2), np.full(n, 1 / n),
                   jac=lambda w: 2 * x.T @ (x @ w - y) / len(y),
                   method="SLSQP", bounds=[(0, 1)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-10, "maxiter": 500})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def predict(target, donors, cut):
    """Fit on weeks strictly before cut. Return both untreated trajectories."""
    w = weights(target[:cut], donors[:, :cut])
    average = donors.mean(axis=0)
    offset = (target[:cut] - average[:cut]).mean()
    return {"DiD": average + offset, "Synthetic control": w @ donors}, w


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def economics(actual, baseline, discount=DISCOUNT):
    """Charge the discount on every unit sold, even those sold without the offer."""
    old_margin = PRICE - UNIT_COST
    new_margin = PRICE * (1 - discount) - UNIT_COST
    if min(old_margin, new_margin) <= 0 or baseline.sum() <= 0:
        raise ValueError("Positive unit margins and baseline demand required.")
    return dict(units_without_offer=float(baseline.sum()),
                incremental_units=float(actual.sum() - baseline.sum()),
                lift_pct=float(100 * (actual.sum() / baseline.sum() - 1)),
                delta_pln=float(actual.sum() * new_margin - baseline.sum() * old_margin),
                break_even_pct=100 * (old_margin / new_margin - 1))


def diagnostics(target, donors):
    """Placebo launch before treatment, then a fresh fit using all pre-period data."""
    fake = START - HOLDOUT
    trial, _ = predict(target, donors, fake)
    forecasts, w = predict(target, donors, START)
    report = {}
    for name, baseline in forecasts.items():
        gap = target - baseline
        hold = slice(fake, START)
        item = economics(target[START:], baseline[START:])
        item.update(holdout_rmse=rms(target[hold] - trial[name][hold]),
                    fake_lift_pct=float(100 * (target[hold].sum() / trial[name][hold].sum() - 1)),
                    pretrend_per_week=float(np.polyfit(np.arange(START), gap[:START], 1)[0]),
                    pre_rmse=rms(gap[:START]),
                    post_pre_rmse_ratio=rms(gap[START:]) / rms(gap[:START]))
        report[name] = item
    return forecasts, w, report


def analyze(units):
    """All estimators and sensitivity checks have access only to observed units."""
    target, donors = units[PILOT], units[1:]
    forecasts, w, report = diagnostics(target, donors)
    ratios, omit = [], []
    for i, control in enumerate(donors):
        others = np.delete(donors, i, axis=0)
        # Exclude the treated market from every placebo donor pool.
        _, _, placebo = diagnostics(control, others)
        ratios.append(placebo["Synthetic control"]["post_pre_rmse_ratio"])
        alt, _ = predict(target, others, START)
        omit.append(economics(target[START:], alt["Synthetic control"][START:]))
    ratio = report["Synthetic control"]["post_pre_rmse_ratio"]
    return forecasts, w, dict(estimates=report, placebo_ratios=ratios,
                              pilot_rank=1 + sum(r >= ratio for r in ratios),
                              leave_one_out=omit)


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    units, truth = simulate()
    forecasts, w, summary = analyze(units)
    summary["simulation_truth"] = economics(units[0, START:], truth)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(OUTPUT / "weekly_units.csv", ["week", "pilot"] + [
        f"control_{i:02}" for i in range(1, MARKETS)],
        ([i + 1, *row] for i, row in enumerate(units.T.astype(int))))
    write_csv(OUTPUT / "counterfactuals.csv", ["week", "pilot", *forecasts],
              ([t + 1, y, *(round(f[t], 3) for f in forecasts.values())]
               for t, y in enumerate(units[0])))
    write_csv(OUTPUT / "donors.csv", ["control", "weight", "placebo_ratio",
              "lift_if_excluded_pct", "margin_if_excluded_pln"],
              ([i + 1, weight, summary["placebo_ratios"][i], s["lift_pct"], s["delta_pln"]]
               for i, (weight, s) in enumerate(zip(w, summary["leave_one_out"]))))
    print(json.dumps(summary["estimates"], indent=2))
    print("Simulation truth", summary["simulation_truth"])
    print("Pilot rank", summary["pilot_rank"])
    for k in ("lift_pct", "delta_pln"):
        vals = [x[k] for x in summary["leave_one_out"]]
        print(k, min(vals), max(vals))
    from figure import draw
    draw(units, forecasts, summary)


if __name__ == "__main__":
    main()
