"""Render aggregate policy results without customer data."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent / "results"


def render():
    runs = pd.read_csv(OUT / "seeds.csv")
    slate, blue, teal, amber = "#52677D", "#142F48", "#007570", "#B74425"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "text.color": blue, "xtick.color": slate, "ytick.color": slate})
    fig = plt.figure(figsize=(11, 6.35))
    fig.text(.075, .924, "Who gets the retention credit?", fontsize=21, weight="bold")
    fig.text(.075, .862, "Simulated $5 offers   /   2,113 held-out profiles   /   10 runs against a credit for everyone",
             color=slate, fontsize=11)
    a = fig.add_axes([.09, .215, .545, .535])
    a.set_title("Expected retention loss  ·  percentage points", loc="left", fontsize=11, pad=13)
    a.set_axisbelow(True)
    a.set_xlim(35, 90)
    a.set_ylim(0, 2.75)
    a.grid(axis="y", color="#E0E7EB")
    a.xaxis.set_major_formatter(PercentFormatter(100))
    a.set_xlabel("Reduction in discount spend", labelpad=12, color=blue)
    a.scatter(runs.saving_pct, runs.lost_retention_pp, c=teal, s=78, edgecolor="white", linewidth=1)
    a.scatter(runs.saving_pct.mean(), runs.lost_retention_pp.mean(), marker="D", s=88, color=amber)
    a.annotate("Mean", (runs.saving_pct.mean(), runs.lost_retention_pp.mean()), xytext=(-55, 6),
               textcoords="offset points", color=amber, weight="bold")
    fig.text(.695, .715, "MEAN ACROSS RUNS", fontsize=10, color=slate, weight="bold")
    fig.text(.69, .59, f"{runs.saving_pct.mean():.1f}%", fontsize=31, color=teal, weight="bold")
    fig.text(.695, .537, "less spent on credits", fontsize=12)
    fig.text(.69, .39, f"{runs.lost_retention_pp.mean():.2f} pp", fontsize=29, color=amber, weight="bold")
    fig.text(.695, .337, "lower expected retention", fontsize=12)
    fig.text(.075, .052, "Each circle represents a new offer assignment, churn draw and model fit on the same customer split.",
             color=slate, fontsize=10)
    fig.savefig(OUT / "tradeoff.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render()
