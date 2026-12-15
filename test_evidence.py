"""Integrity checks that run without private data. Enable data tests with local inputs."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from forecast import evaluate, score, seasonal, summarize, MODELS
from pricing import paths, screen, run


class EvidenceTests(unittest.TestCase):
    def test_calendar_alignment(self):
        previous, average = seasonal(np.arange(28))
        np.testing.assert_array_equal(previous, np.tile(np.arange(21, 28), 4))
        np.testing.assert_array_equal(average, np.tile(np.arange(7) + 10.5, 4))

    def test_wape_includes_closed_days(self):
        self.assertAlmostEqual(score(pd.DataFrame({"y": [0, 100], "x": [5, 95]}), "x"), 10)

    def test_score_uses_only_future_dates_and_calendar(self):
        def fake(train, future, promo):
            self.assertLess(train.ds.max(), future.ds.min())
            self.assertEqual(list(future.columns), ["ds", "holiday", "Promo"])
            return np.zeros(len(future))

        f = pd.DataFrame(dict(ds=pd.date_range("2015-01-01", periods=212), Store=1,
                              y=10, holiday=0, Promo=0))
        with patch("forecast.fit_prophet", side_effect=fake):
            scored = evaluate(f)
        self.assertEqual(scored.ds.nunique(), 84)
        self.assertEqual(len(scored), 84)
        self.assertEqual(summarize(scored).iloc[-1][MODELS[0]], 0)

    def test_screen_requires_contiguous_weeks_and_same_prior_price(self):
        def sample(s, before, after):
            return pd.DataFrame(dict(store_id=s, item_id="A", price=[before]*12 + [after],
                                     start=pd.date_range("2020-01-01", periods=13, freq="7D")))

        panel = pd.concat([sample(1, 1, .95), sample(2, 1, 1), sample(3, 2, 2),
                           sample(4, 1, 1).drop(index=3)], ignore_index=True)
        result = screen(panel)
        self.assertEqual(result.cut.sum(), 1)
        self.assertEqual(result.flat.sum(), 1)

    def test_counterfactuals_ignore_post_period_target(self):
        rng = np.random.default_rng(42)
        controls = rng.normal(100, 8, size=(7, 16))
        y = rng.normal(105, 5, size=16)
        estimates = paths(y, controls, 12)
        y[12:] *= 5
        changed = paths(y, controls, 12)
        for key in estimates:
            np.testing.assert_allclose(estimates[key][12:], changed[key][12:])

    @unittest.skipUnless(Path("data/tiny_m5.rda").exists(), "M5 download required")
    def test_m5_case(self):
        events, report = run("data/tiny_m5.rda")
        self.assertEqual(events.cut.sum(), 18)
        self.assertEqual(events.loc[events.flat >= 3, "cut"].sum(), 14)
        self.assertTrue((report.placebo_gap.abs() > report.gap.abs()).all())

    @unittest.skipUnless(Path("data/train.csv").exists(), "Rossmann download required")
    def test_rossmann_backtest(self):
        from forecast import load_sales
        summary = summarize(evaluate(load_sales("data/train.csv")))
        self.assertEqual(summary.iloc[-1].store_days, 1680)
        self.assertTrue((summary["Prophet + promo"] < summary.Prophet).all())
        self.assertAlmostEqual(summary.iloc[-1]["Prophet + promo"], 10.35, delta=.05)


if __name__ == "__main__":
    unittest.main()
