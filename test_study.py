import unittest
import numpy as np
from study import START, MARKETS, simulate, analyze, predict, economics


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.panel, self.truth = simulate()

    def test_weights_form_a_convex_combination(self):
        _, w = predict(self.panel[0], self.panel[1:], START)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertTrue((w >= -1e-10).all())

    def test_no_post_treatment_leakage(self):
        x = self.panel
        original, w = predict(x[0], x[1:], START)
        altered = x.copy()
        altered[0, START:] += 10000
        other, v = predict(altered[0], altered[1:], START)
        np.testing.assert_allclose(w, v)
        for key in original:
            np.testing.assert_allclose(original[key], other[key])
        altered[1:, START:] *= 2
        _, updated = predict(altered[0], altered[1:], START)
        np.testing.assert_allclose(updated, w)

    def test_margin_accounts_for_entire_discount(self):
        base = np.array([700])
        self.assertAlmostEqual(economics(np.array([800]), base)["delta_pln"], 0)
        self.assertEqual(economics(base, base)["delta_pln"], -700)

    def test_exact_common_trend_and_zero_treatment(self):
        control = np.arange(100, 216, dtype=float)
        donor = np.array([control - 5, control + 5])
        pred, _ = predict(control, donor, START)
        for path in pred.values():
            np.testing.assert_allclose(path, control, atol=1e-6)

    def test_simulation_recovers_known_lift_and_decision(self):
        _, _, result = analyze(self.panel)
        truth = economics(self.panel[0, START:], self.truth)
        for item in result["estimates"].values():
            self.assertLess(abs(item["lift_pct"] - truth["lift_pct"]), 1.5)
            self.assertLess(item["delta_pln"], 0)
        self.assertEqual(len(result["leave_one_out"]), MARKETS - 1)
        self.assertTrue(all(i["delta_pln"] < 0 for i in result["leave_one_out"]))

    def test_remove_promotion(self):
        panel, truth = simulate(effect=0)
        np.testing.assert_array_equal(panel[0, START:], truth)
        paths, _ = predict(panel[0], panel[1:], START)
        for path in paths.values():
            self.assertLess(abs(economics(truth, path[START:])["lift_pct"]), 1.5)


if __name__ == "__main__":
    unittest.main()
