# Who should get a retention credit?

**Recommendation.** Test a simple churn-risk ranking alongside the causal forest before deploying a targeting policy. Both use the same budget. The simpler rule retained **0.24 percentage points more** on average in this simulation. The forest won five of ten runs, but its losses were larger.

Against a credit for everyone, the forest spent **61.8% less** while expected retention fell **0.84 percentage points**. A retention loss of more than one point occurred in four runs. A team unwilling to accept that risk would need stronger evidence before reducing coverage.

![Each point represents one simulation. Savings range from 43 to 84 percent and retention loss from 0.25 to 2.45 percentage points.](results/tradeoff.png)

These are modeled trade-offs on IBM sample profiles. The discount, its cost, churn outcomes and response patterns are simulated. The [randomized email analysis](#a-separate-test-on-randomized-email-data) below examines an observed campaign with different outcomes.

## How selection bias changes the answer

Imagine an account team more likely to offer credits to customers likely to cancel. A direct comparison then mixes the effect of the credit with the pre-existing churn risk. I used tenure, monthly charges and month-to-month contract status from 7,043 [IBM Telco sample profiles](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). The original churn label and customer identifiers never enter the models.

```mermaid
flowchart LR
    A[Tenure] --> D[Credit offered]
    B[Monthly charges] --> D
    C[Contract type] --> D
    A --> E[Churn]
    B --> E
    C --> E
    D --> E
```

**Estimand.** For profiles with characteristics x, how much would a credit reduce the probability of churn? Reported benefit equals P(churn without credit | x) minus P(churn with credit | x). A positive number favors offering a credit. Individual counterfactual behavior remains unobserved, so these estimates describe groups.

**Identification.** DoWhy identifies the three profile variables as the backdoor adjustment set under the graph above. The simulator makes assignment conditionally random given those fields, with probabilities from 0.14 to 0.78. Consistency, overlap and no interference are assumptions. In a live campaign, unmeasured cancellation intent could violate this design.

**Average effect check.** The first run uses 4,930 training profiles. Negative values mean greater churn among recipients.

| Training comparison | Estimated reduction in churn |
|---|---:|
| Unadjusted | −8.18 pp |
| True average set by the simulator | +3.92 pp |
| DoWhy adjusted linear regression | +4.45 pp |
| Add a random common cause, mean of 100 refits | +4.45 pp |
| Permute assignment, mean of 100 refits | +0.20 pp |

The placebo result moves toward zero. The random common cause barely changes the estimate. These diagnostics apply to the **average-effect regression**. They cannot establish that the graph is correct or validate every forest prediction. The known truth reveals residual error even when the checks look favorable. [Diagnostics](results/checks.json)

## Does targeting beat a risk score?

[EconML CausalForestDML](targeting.py) cross-fits the outcome and treatment models in three folds and fits 300 honest trees. A fixed split reserves 2,113 profiles for policy evaluation. The first run's mean predicted reduction is 4.16 pp against 3.92 pp in the simulator for these profiles.

The simulator assigns a 15 pp reduction to customers with at most 12 months of tenure and monthly charges above $50. The remaining customers with at most 36 months of tenure and charges over $80 get 9 pp, and the rest get 0.5 pp, subject to a churn probability floor. These are deliberately planted patterns. [Nine segment estimates](results/segments.csv) show where the forest recovers them and where it misses. For example, the forest estimated 5.78 pp for months 13–36 with bills above $50 through $80, even though the simulator assigned only 0.50 pp.

**Budget rule.** A $5 credit is charged for every targeted account. One incremental retention is worth an assumed $100 in contribution before credit costs. Offer a credit when predicted churn reduction exceeds 5 percentage points. Compare with the same number of offers ranked by predicted churn risk from a logistic model fit to untreated training profiles. Only after selecting recipients does the evaluator use the hidden churn probabilities to compute expected retention and net contribution.

| Policy in the first run | Offers | Spend | Expected retention | Net gain per eligible customer vs. no offer |
|---|---:|---:|---:|---:|
| No offers | 0 | $0 | 74.46% | $0.00 |
| Everyone | 2,113 | $10,565 | 78.38% | −$1.08 |
| Highest churn risk | 821 | $4,105 | 77.90% | +$1.49 |
| Causal forest | 821 | $4,105 | 77.93% | +$1.53 |
| Perfect knowledge of the simulated effects | 579 | $2,895 | 78.02% | +$2.18 |

[First run](results/policies.csv) · [Ten-run comparison](results/seeds.csv)

Seeds 42–51 vary treatment assignment, outcomes and model randomness while holding the customer split and effect assumptions fixed. The headline reports arithmetic means across those runs. The range describes simulation variability only. A deployment decision would require a randomized comparison of both policies, a no-offer control and a pre-agreed acceptable retention loss.

## A separate test on randomized email data

[Kevin Hillstrom's MineThatData experiment](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) randomized 64,000 prior customers to one of two merchandise emails or no email. The outcomes are site visits and purchases over two weeks. The study has no retention-credit outcome.

I pooled both email arms to evaluate the campaign mix. A new forest learned visit uplift on 32,000 customers using prior purchase patterns and pre-campaign attributes. On the other 32,000, I ranked customers by predicted visit uplift and split the ranking in half. Within each group, the estimate is the difference in observed rates between randomized arms. Approximate 95% intervals use independent binomial sample variances, conditional on the fitted ranking.

| Holdout group | Visit lift in pp (95% interval) | Purchase lift in pp (95% interval) |
|---|---:|---:|
| All | +6.31 (+5.55 to +7.08) | +0.44 (+0.23 to +0.65) |
| Top half | +6.84 (+5.77 to +7.91) | +0.64 (+0.36 to +0.92) |
| Bottom half | +5.78 (+4.69 to +6.88) | +0.24 (-0.07 to +0.54) |
| Top minus bottom | +1.05 (-0.48 to +2.59) | +0.40 (-0.01 to +0.81) |

**Decision.** The campaign increased visits on average, but the interval for the difference between ranked halves includes zero. This test gives insufficient evidence to limit outreach to the top half. Purchases were a secondary outcome. [All estimates](results/email.csv)

## Reproduce

Use Python 3.12 and a dedicated environment for this project. The parent retail study uses different NumPy and SciPy versions. Start in the `retention` folder. Input mirrors are pinned to specific commits and the loader checks normalized SHA-256 digests. Only aggregate outputs are tracked.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p ../data
curl -fL https://raw.githubusercontent.com/cc-jones001/customer-churn-prediction/4709a22c76b0de54d7423ceab4aaf501602fb050/data/Telco-Customer-Churn.csv -o ../data/telco.csv
curl -fL https://raw.githubusercontent.com/W-Tran/uplift-modelling/0b9b1787a33a0f67bd66dda6910b08fa67c1564d/data/hillstrom/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv -o ../data/hillstrom.csv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python targeting.py
python chart.py
python -m unittest -v
```

The two tests requiring downloaded data skip if their inputs are missing. The remaining tests check offer costs, overlap, separation of training and evaluation, and exclusion of the original churn label.
