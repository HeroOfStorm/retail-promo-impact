"""Generate the public aggregates and optionally log a local MLflow run."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forecast import evaluate, load_sales, summarize, MODELS
from pricing import run, ITEM, PRE, POST

OUT = Path(__file__).resolve().parent / "results"


def chart(price, sales):
    navy, gray, teal, amber = "#152D43", "#526779", "#00746C", "#BC4D22"
    plt.rcParams.update({"text.color": navy, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": gray, "ytick.color": navy})
    fig = plt.figure(figsize=(11, 7.4))
    fig.text(.055, .936, "Walmart  /  The placebo gap was larger in every model",
             size=17, weight="bold")
    fig.text(.055, .885, "Actual minus estimated sales, in units per store per week", color=gray)
    a = fig.add_axes([.22, .61, .71, .194])
    a.set_xlim(-2.2, 20)
    a.set_ylim(-.45, 2.45)
    a.axvline(0, color=gray, lw=.9)
    for i, row in price.iterrows():
        a.plot([row.gap, row.placebo_gap], [2-i, 2-i], lw=2, color="#D9E1E9")
    for field, color, label in [("gap", navy, "After price cut"), ("placebo_gap", amber, "Before cut, fake date")]:
        a.scatter(price[field], [2, 1, 0], label=label, s=68, color=color, zorder=5)
        for i, x in enumerate(price[field]):
            a.text(x + .42, 2-i, f"{x:+.1f}", va="center", color=color, weight="bold",
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
    a.set_yticks([2, 1, 0], price.method)
    a.set_xticks([])
    a.tick_params(length=0)
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.04, .98), ncol=2)
    fig.add_artist(plt.Line2D([.055, .947], [.556, .556], lw=1, color="#D9E1E9"))
    fig.text(.055, .482, "Rossmann  /  Promotion dates improved the forecast", size=17, weight="bold")
    fig.text(.055, .432, "Weighted absolute percentage error across 1,680 held-out store-days. Lower is better.", color=gray)
    b = fig.add_axes([.235, .09, .69, .295])
    vals = sales.iloc[-1][MODELS].to_numpy(dtype=float)
    b.barh([3, 2, 1, 0], vals, height=.54, color=["#AABCC9", "#AABCC9", navy, teal])
    b.set_yticks([3, 2, 1, 0], MODELS)
    b.set_xlim(0, 33)
    b.set_xticks([])
    b.tick_params(length=0, pad=12)
    for i, v in enumerate(vals):
        b.text(v+.45, 3-i, f"{v:.1f}%", va="center", weight="bold")
    fig.savefig(OUT / "evidence.png", dpi=150)
    plt.close(fig)


def log_local(events, price, sales):
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    mlflow.set_tracking_uri((OUT.parent / "mlruns").as_uri())
    mlflow.set_experiment("retail-evidence")
    with mlflow.start_run(run_name="pricing-and-forecast-backtest"):
        mlflow.log_params(dict(product=ITEM, pre_weeks=PRE, post_weeks=POST,
                               rossmann_stores=20, horizon_days=28, test_windows=3))
        mlflow.log_metric("matched_store_cuts", int(events.loc[events.flat >= 3, "cut"].sum()))
        for _, row in price.iterrows():
            for field in ("gap", "placebo_gap", "placebo_rmse"):
                mlflow.log_metric(row.method.replace(" ", "_") + "_" + field, row[field])
        for _, row in sales.iterrows():
            for name in MODELS:
                key = name.replace(" + ", "_with_").replace(" ", "_")
                mlflow.log_metric(f"wape_{key}_{row.fold}", row[name])
        for name in ("pricing.csv", "rossmann.csv", "evidence.png"):
            mlflow.log_artifact(str(OUT / name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m5", type=Path, default=Path("data/tiny_m5.rda"))
    parser.add_argument("--rossmann", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--track", action="store_true", help="Write local MLflow metrics and artifacts")
    args = parser.parse_args()
    events, price = run(args.m5)
    sales = summarize(evaluate(load_sales(args.rossmann)))
    OUT.mkdir(exist_ok=True)
    for name, result in [("pricing", price), ("rossmann", sales)]:
        result.to_csv(OUT / f"{name}.csv", index=False, float_format="%.5f")
        print(result.to_string(index=False))
    print("Price cuts:", events.cut.sum(), "With 3+ controls:", events.loc[events.flat >= 3, "cut"].sum())
    chart(price, sales)
    if args.track:
        log_local(events, price, sales)


if __name__ == "__main__":
    main()
