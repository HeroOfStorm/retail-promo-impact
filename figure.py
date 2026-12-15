"""Generate the figure shown in the project README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(units, forecasts, summary):
    from study import START, WEEKS, OUTPUT, DISCOUNT
    ink, gray, teal, amber = "#142F48", "#506778", "#007975", "#B4452B"
    plt.rcParams.update({"text.color": ink, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": gray, "ytick.color": gray})
    fig = plt.figure(figsize=(12, 7.7))
    title = f"Did a {DISCOUNT:.0%} discount pay for itself?"
    fig.text(.073, .93, title, size=23, weight="bold")
    fig.text(.075, .883, "Simulated retail pilot   /   1 pilot region   /   24 comparison regions   /   12 weeks on offer", color=gray)
    a = fig.add_axes([.08, .535, .875, .236])
    a.set_title("Weekly units sold", weight="bold", loc="left", pad=15)
    t = np.arange(1, units.shape[1] + 1)
    a.axvspan(START + .5, t[-1], color="#FBECE3")
    a.plot(t, units[0], color=ink, lw=2, label="Pilot")
    a.plot(t, forecasts["Synthetic control"], lw=2, color=teal, ls="--", label="Synthetic control")
    a.set_xlim(53, t[-1])
    a.set_xticks([53, 65, 78, 91, 104, 116])
    a.text(START + 1.5, a.get_ylim()[0] + 22, "Discount", color=amber, weight="bold")
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.015), ncol=2)
    a.grid(axis="y", alpha=.2)
    a.set_xlabel("Week of study", color=gray)
    b = fig.add_axes([.26, .136, .69, .245])
    fig.text(.078, .404, "Change in unit sales", weight="bold", size=13)
    est = summary["estimates"]
    naive = 100 * (units[0, START:].sum() / units[0, START-WEEKS:START].sum() - 1)
    values = [naive, est["DiD"]["lift_pct"], est["Synthetic control"]["lift_pct"]]
    b.barh([2, 1, 0], values, height=.45, color=["#AABCC9", teal, teal])
    b.set_yticks([2, 1, 0], ["Before vs. after", "Difference-in-differences", "Synthetic control"])
    b.set_xlim(0, max(24, max(values) + 2.5))
    b.set_ylim(-.45, 2.95)
    b.set_xticks([])
    b.tick_params(length=0, pad=10)
    for i, v in enumerate(values):
        b.text(v + .25, 2-i, f"{v:.1f}%", va="center", weight="bold")
    threshold = est["DiD"]["break_even_pct"]
    b.axvline(threshold, color=amber, ls="--", ymax=.85)
    b.text(threshold, 2.57, f"Break-even  {threshold:.1f}%", ha="center", color=amber, weight="bold")
    fig.text(.077, .063, "The first bar includes seasonal demand. The other two compare sales with estimated sales at full price.", color=gray)
    fig.savefig(OUTPUT / "pilot.png", dpi=150)
    plt.close(fig)
