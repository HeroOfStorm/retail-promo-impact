"""Estimate retention effects in a known simulation and visit lift in a randomized test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from dowhy import CausalModel
from econml.dml import CausalForestDML
from scipy.special import expit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42
CREDIT, VALUE = 5, 100
FEATURES = ["tenure", "monthly", "flexible"]
DIGESTS = {"telco": "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91",
           "hillstrom": "27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2"}


def read_data(folder, name):
    path = folder / f"{name}.csv"
    raw = path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n") + b"\n"
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"{name} data changed. See the pinned input versions in README.")
    return pd.read_csv(path)


def simulate(profiles, seed):
    """Use only the original profile fields. Assignment and both risks are constructed."""
    frame = pd.DataFrame(dict(tenure=profiles.tenure, monthly=profiles.MonthlyCharges,
                              flexible=profiles.Contract.eq("Month-to-month").astype(int)))
    m, t, f = frame.monthly, frame.tenure, frame.flexible
    p0 = expit(-2.2 - .022*t + .012*m + 1.35*f)
    propensity = .1 + .8 * expit(-1.3 - .027*t + .015*m + 1.45*f)
    # A deliberately heterogeneous absolute response in percentage-point units / 100.
    benefit = np.select([(t <= 12) & (m > 50), (t <= 36) & (m > 80)],
                        [.15, .09], default=.005)
    p1 = np.maximum(.001, p0 - benefit)
    rng = np.random.default_rng(seed)
    frame["offer"] = rng.binomial(1, propensity)
    frame["churn"] = rng.binomial(1, np.where(frame.offer == 1, p1, p0))
    truth = pd.DataFrame(dict(p0=p0, p1=p1, benefit=p0-p1, propensity=propensity))
    return frame, truth


def forest(x, treatment, outcome, test_x, seed):
    """Cross-fit nuisance functions on training rows only. Return treated minus untreated."""
    outcome_model = RandomForestRegressor(n_estimators=100, min_samples_leaf=40,
                                          n_jobs=1, random_state=seed)
    propensity = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model = CausalForestDML(model_y=outcome_model, model_t=propensity,
                            discrete_treatment=True, cv=3, honest=True, inference=False,
                            n_estimators=300, min_samples_leaf=40, n_jobs=1,
                            random_state=seed)
    model.fit(outcome.to_numpy(), treatment.to_numpy(), X=x.to_numpy())
    return model.effect(test_x.to_numpy()).ravel()


def refute(frame):
    """Stress-test a separate adjusted average effect. Do not refit the forest here."""
    graph = "digraph { offer -> churn; " + " ".join(
        f"{v} -> churn; {v} -> offer;" for v in FEATURES) + " }"
    model = CausalModel(data=frame, treatment="offer", outcome="churn", graph=graph)
    estimand = model.identify_effect()
    adjustment = sorted(estimand.get_adjustment_set())
    if adjustment != sorted(FEATURES):
        raise ValueError(f"Unexpected adjustment set {adjustment}")
    ate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
    checks = {}
    for name, options in [("random_common_cause", {}),
                          ("placebo_treatment_refuter", {"placebo_type": "permute"})]:
        # A single advancing RNG avoids repeating one permutation.
        np.random.seed(SEED)
        result = model.refute_estimate(estimand, ate, method_name=name, num_simulations=100,
                                       n_jobs=1, **options)
        checks[name] = -100 * float(result.new_effect)
    return dict(adjustment=adjustment, adjusted_pp=-100*float(ate.value), **checks)


def policy(truth, take, label):
    """Per-customer expected outcomes on test profiles under the known simulator."""
    if len(take) != len(truth):
        raise ValueError("Mask length must equal number of profiles")
    gain = (truth.benefit.to_numpy() * take).mean()
    return dict(policy=label, offers=int(take.sum()), spend=int(take.sum()*CREDIT),
                retention_pct=100*(1-truth.p0.mean()+gain),
                retained_pct_of_full_gain=100*gain/truth.benefit.mean(),
                net_per_customer=VALUE*gain-CREDIT*take.mean())


def telecom(profiles, seed=SEED, diagnostics=True):
    frame, truth = simulate(profiles, seed)
    train, test = train_test_split(frame, test_size=.30, random_state=SEED)
    uplift = -forest(train[FEATURES], train.offer, train.churn, test[FEATURES], seed)
    take = uplift > CREDIT / VALUE
    # Compare with estimated untreated churn risk at the same offer count.
    untreated = train[train.offer == 0]
    risk_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    risk_model.fit(untreated[FEATURES], untreated.churn)
    risk = risk_model.predict_proba(test[FEATURES])[:, 1]
    risky = np.zeros(len(test), dtype=bool)
    risky[np.argsort(-risk, kind="stable")[:take.sum()]] = True
    hidden = truth.loc[test.index]
    masks = {"No offer": np.zeros_like(take), "All": np.ones_like(take),
             "Highest risk": risky, "Causal forest": take,
             "Oracle": hidden.benefit.to_numpy() > CREDIT/VALUE}
    policies = pd.DataFrame([policy(hidden, mask, key) for key, mask in masks.items()])
    policies["saving_pct"] = 100*(1-policies.spend/(CREDIT*len(test)))
    policies["lost_retention_pp"] = policies.loc[1, "retention_pct"] - policies.retention_pct
    cuts = test.assign(predicted_pp=100*uplift, truth_pp=100*hidden.benefit,
                       offered_pct=100*take)
    table = cuts.groupby([
        pd.cut(cuts.tenure, [-1,12,36,np.inf], labels=["0–12","13–36","37+"]),
        pd.cut(cuts.monthly, [-1,50,80,np.inf], labels=["≤50","(50,80]",">80"])],
        observed=True).agg(n=("offer","size"), predicted_pp=("predicted_pp","mean"),
                           truth_pp=("truth_pp","mean"), offered_pct=("offered_pct","mean"))
    estimates = dict(test_n=len(test), train_n=len(train), forest_pp=100*uplift.mean(),
                     truth_pp=100*hidden.benefit.mean(),
                     naive_train_pp=-100*train.groupby("offer").churn.mean().diff().iloc[1],
                     train_truth_pp=100*truth.loc[train.index].benefit.mean(),
                     min_propensity=truth.propensity.min(), max_propensity=truth.propensity.max())
    if diagnostics:
        estimates.update(refute(train.reset_index(drop=True)))
    return policies, table.reset_index(), estimates


def difference(data, outcome):
    t = data.loc[data.email == 1, outcome]
    c = data.loc[data.email == 0, outcome]
    return t.mean()-c.mean(), t.var()/len(t)+c.var()/len(c)


def hillstrom(raw):
    """Rank by visit uplift only, then evaluate fixed halves using randomized assignment."""
    arms = {"Mens E-Mail", "Womens E-Mail", "No E-Mail"}
    if set(raw.segment) != arms or len(raw) != 64000:
        raise ValueError("Unexpected email trial.")
    data = raw.assign(email=raw.segment.ne("No E-Mail").astype(int))
    train, test = train_test_split(data, test_size=.50, random_state=SEED, stratify=data.segment)
    columns = ["recency","history","mens","womens","zip_code","newbie","channel"]
    x = pd.get_dummies(train[columns], dtype=float)
    test_x = pd.get_dummies(test[columns], dtype=float).reindex(columns=x.columns, fill_value=0)
    scores = forest(x, train.email, train.visit, test_x, SEED)
    ranked = test.iloc[np.argsort(-scores.round(10), kind="stable")]
    top, bottom = ranked.iloc[:len(test)//2], ranked.iloc[len(test)//2:]
    rows = []
    for metric in ("visit", "conversion"):
        up, vu = difference(top, metric)
        down, vd = difference(bottom, metric)
        for group, est, var in [("Top half", up, vu), ("Bottom half", down, vd),
                                ("Top minus bottom", up-down, vu+vd),
                                ("All", *difference(test, metric))]:
            halfwidth = 1.96*np.sqrt(var)
            rows.append(dict(outcome=metric, group=group, lift_pp=100*est,
                             lower_pp=100*(est-halfwidth), upper_pp=100*(est+halfwidth)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    profiles = read_data(args.data, "telco")
    trial = read_data(args.data, "hillstrom")
    policies, segments, checks = telecom(profiles)
    stability = []
    for seed in range(SEED, SEED + 10):
        run = policies if seed == SEED else telecom(profiles, seed, diagnostics=False)[0]
        chosen = run.set_index("policy")
        advantage = chosen.loc["Causal forest", "retention_pct"] - chosen.loc["Highest risk", "retention_pct"]
        stability.append(dict(seed=seed, vs_risk_pp=advantage,
                              **run.loc[run.policy == "Causal forest"].iloc[0].to_dict()))
    for name, result in [("policies", policies), ("segments", segments),
                         ("seeds", pd.DataFrame(stability)), ("email", hillstrom(trial))]:
        print(result.round(3).to_string(index=False))
        result.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2, default=float)+"\n")
    print(checks)


if __name__ == "__main__":
    main()
