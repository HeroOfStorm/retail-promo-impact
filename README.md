# Did a 5% retail discount pay for itself?

**Decision — keep the regular price.** In this simulated regional pilot, unit sales rose 21.7% from the previous 12 weeks. That comparison would justify expanding the offer. After accounting for changes in demand elsewhere, the estimated lift falls to **8.6%–9.6%**. The promotion needed **14.3%** more units to preserve total contribution margin.

![Weekly sales and estimated unit lift compared with the break-even point](results/pilot.png)

This is an independent Python portfolio study. All 25 regions are simulated. The example uses no customer, employer or client data. The range above spans two estimates and has no confidence level attached.

## What would the pilot region have sold at full price?

One region discounted a product from PLN 20 to PLN 19 for weeks 105–116. The other 24 kept their prices unchanged. The pilot sold 14,889 units during the offer. Each method estimates the same missing outcome over those 12 weeks.

| Method | Estimated units at full price | Extra units | Volume lift | Change in contribution |
| --- | ---: | ---: | ---: | ---: |
| Difference-in-differences | 13,581 | 1,308 | 9.6% | −PLN 4,426 |
| Synthetic control | 13,707 | 1,182 | 8.6% | −PLN 5,432 |
| Hidden simulation outcome, for validation only | 13,658 | 1,231 | 9.0% | −PLN 5,041 |

With a variable cost of PLN 12, unit contribution falls from PLN 8 to PLN 7. The offer sacrifices PLN 1 on every unit that would have sold at full price. Break-even lift is `8 / 7 − 1`. The contribution change is `7 × observed units − 8 × estimated full-price units`. These figures exclude campaign costs, repeat purchases and substitution across products.

**Next test.** Try a shallower discount in a randomized set of matched regions. At 3% off, break-even lift falls to 8.1%. Re-estimate demand at that price before committing to a rollout.

## Design and checks

The [simulation](study.py) generates weekly sales with region-specific demand levels, different seasonal responses, a shared trend, common shocks and persistent local noise. The pilot region is fixed in advance. A 9% treatment effect is injected before rounding. Only the simulator and the final recovery check see the true untreated pilot sales. The estimators use the [observed panel](results/weekly_units.csv).

- **Difference-in-differences** adds the pilot’s average pre-launch gap to the weekly control mean. This assumes parallel untreated trends. The pre-launch gap drifts by −0.11 units per week. Different seasonal responses make this assumption imperfect.
- **Synthetic control** fits nonnegative weights summing to one by minimizing squared error before launch. The weighted comparison should track the pilot through the promotion if the relationship stays stable and the other regions remain unaffected.
- **Fake launch** fits both models on weeks 1–92 and withholds weeks 93–104. Estimated lift during those untreated weeks is −0.62% for DiD and +1.07% for synthetic control. Weekly root mean squared errors are 19.7 and 20.4 units. Both models then refit on all 104 untreated weeks.
- **Placebo regions** repeat the synthetic-control analysis for each untreated region, always excluding the pilot from the donor pool. The pilot has the largest post/pre error ratio, 4.62. The ranking is descriptive because treatment assignment was fixed and fit quality varies across regions.
- **Sensitivity to donors** removes one control at a time and refits the synthetic control. The 24 estimates range from 8.47% to 8.76%. Every run implies a loss. See the [weights and checks by region](results/donors.csv).

One pilot and a short post-period limit inference. A local competitor closing at launch, spillovers into control regions or different stock availability could change the conclusion. The checks cannot rule out those events. Recovery on simulated data demonstrates the implementation under known conditions.

## Reproduce

Use Python 3.12. Run these commands from the repository root in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
```

The fixed seed is 20261215. The script regenerates the chart, [weekly counterfactuals](results/counterfactuals.csv), observed panel, donor diagnostics and [full-precision estimates](results/summary.json). The six tests cover post-launch leakage, weight constraints, margin arithmetic, exact parallel trends, effect recovery and a zero-effect simulation.

To test a different demand response without changing the saved results, run the following in Python.

```python
from study import simulate, analyze

panel, _ = simulate(effect=0.16)
_, _, report = analyze(panel)
for method, row in report["estimates"].items():
    print(method, round(row["lift_pct"], 2), round(row["delta_pln"]))
```
