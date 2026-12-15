import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from targeting import (CREDIT, FEATURES, ROOT, SEED, VALUE, hillstrom, policy,
                       read_data, simulate, telecom)

DATA = ROOT.parent / "data"


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame(dict(tenure=[3, 10, 26, 54]*80,
                                   MonthlyCharges=[20, 70, 90, 100]*80,
                                   Contract=["Month-to-month", "One year"]*160))

    def test_overlap_and_original_churn_excluded(self):
        frame, hidden = simulate(self.x.assign(Churn="Yes"), SEED)
        copy, _ = simulate(self.x.assign(Churn="No"), SEED)
        pd.testing.assert_frame_equal(frame, copy)
        self.assertTrue(hidden.propensity.between(.1, .9).all())
        self.assertTrue((hidden.p0 >= hidden.p1).all())

    def test_cost_charged_per_offer(self):
        _, hidden = simulate(self.x, SEED)
        all_offers = policy(hidden, np.ones(len(hidden), bool), "all")
        no_offers = policy(hidden, np.zeros(len(hidden), bool), "none")
        self.assertEqual(all_offers["spend"], CREDIT*len(hidden))
        self.assertAlmostEqual(all_offers["net_per_customer"], VALUE*hidden.benefit.mean()-CREDIT)
        self.assertEqual(no_offers["net_per_customer"], 0)

    def test_policy_sees_only_pre_offer_features(self):
        def fake(x, treatment, y, test_x, seed):
            self.assertEqual(list(x), FEATURES)
            self.assertEqual(list(test_x), FEATURES)
            self.assertFalse(set(x.index) & set(test_x.index))
            return np.where(test_x.tenure <= 12, -.10, 0)
        with patch("targeting.forest", side_effect=fake):
            table, _, _ = telecom(self.x, diagnostics=False)
        self.assertEqual(table.iloc[2].offers, table.iloc[3].offers)
        self.assertGreaterEqual(table.iloc[4].net_per_customer, table.iloc[3].net_per_customer)

    @unittest.skipUnless((DATA / "telco.csv").exists(), "Download telco.csv for integration test")
    def test_graph_and_placebo(self):
        policies, segments, checks = telecom(read_data(DATA, "telco"))
        self.assertEqual(checks["adjustment"], sorted(FEATURES))
        self.assertLess(abs(checks["placebo_treatment_refuter"]), .5)
        self.assertEqual(segments.n.sum(), 2113)
        self.assertEqual(policies.iloc[2].spend, policies.iloc[3].spend)

    @unittest.skipUnless((DATA / "hillstrom.csv").exists(), "Download hillstrom.csv for integration test")
    def test_email_ranking_has_no_outcome_leakage(self):
        def fake(x, treatment, y, test_x, seed):
            self.assertFalse({"visit","conversion","spend","segment","email"} & set(x.columns))
            self.assertFalse(set(x.index) & set(test_x.index))
            self.assertEqual(len(test_x), 32000)
            return np.arange(len(test_x))
        with patch("targeting.forest", side_effect=fake):
            table = hillstrom(read_data(DATA, "hillstrom"))
        self.assertTrue((table.upper_pp > table.lower_pp).all())


if __name__ == "__main__":
    unittest.main()
