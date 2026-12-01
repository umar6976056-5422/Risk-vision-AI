import unittest
import numpy as np
import pandas as pd
from src import portfolio as pf, risk, data


class TestPortfolio(unittest.TestCase):
    def test_weights(self):
        np.testing.assert_allclose(pf.equal_weights(4), .25)
        with self.assertRaises(ValueError): pf.validate_weights([.5, .4])
        np.testing.assert_allclose(pf.validate_weights([1, 1], normalize=True), [.5, .5])
        with self.assertRaises(ValueError): pf.validate_weights([1.5, -.5])

    def test_cap(self):
        self.assertFalse(pf.cap_check(4, 0.2)[0]); self.assertIn("Raise the cap", pf.cap_check(4, 0.2)[1])
        self.assertTrue(pf.cap_check(5, 0.2)[0]); self.assertTrue(pf.cap_check(3, None)[0])

    def test_stats_and_contributions(self):
        w = np.array([.6, .4]); mu = np.array([.1, .2]); cov = np.array([[.04, .012], [.012, .09]])
        s = pf.stats(w, mu, cov)
        self.assertAlmostEqual(s["return"], .14)
        self.assertAlmostEqual(s["variance"], .36 * .04 + .16 * .09 + 2 * .24 * .012)
        self.assertAlmostEqual(pf.risk_contributions(w, cov).sum(), s["volatility"])

    def test_constant_weight_returns(self):
        sr = pd.DataFrame({"A": [.1, -.1], "B": [0., 0.]})
        np.testing.assert_allclose(pf.daily_portfolio_returns(sr, [.5, .5]), [.05, -.05])


class TestRisk(unittest.TestCase):
    def test_z_values(self):
        for a, z in ((.90, 1.2816), (.95, 1.6449), (.99, 2.3263)):
            self.assertAlmostEqual(risk.z_value(a), z, places=3)

    def test_var_es_hand(self):
        v, e = risk.var_es(np.arange(1, 101), .95)
        self.assertAlmostEqual(v, 95.05); self.assertAlmostEqual(e, 98.0)
        self.assertGreater(risk.var_es([-5, -4, -3, 10], .8)[0], 0)             # positive = loss
        self.assertLess(risk.var_es([-10, -9, -8, -7], .8)[0], 0)
        self.assertEqual(risk.var_es([1, 1, 1], .95), (1.0, 1.0))

    def test_horizon_returns_hand(self):
        r = pd.Series([.1, -.1, .1])
        np.testing.assert_allclose(risk.horizon_returns(r, 2), [1.1 * .9 - 1, .9 * 1.1 - 1])
        np.testing.assert_allclose(risk.horizon_returns(r, 1), r)

    def test_historical_hand(self):
        r = pd.Series(np.r_[np.full(49, 0.0), [-.10], np.full(50, 0.0)])
        v, e = risk.historical_var_es(r, 1000, .99, 1)                            # one -10% day among 100
        self.assertGreater(v, 0); self.assertAlmostEqual(e, 100.0)

    def test_parametric_formula(self):
        v, e = risk.parametric_var_es(0.001, 0.01, 1000, .95, 10)
        z = risk.z_value(.95)
        self.assertAlmostEqual(v, 1000 * (z * .01 * np.sqrt(10) - .001 * 10))
        self.assertGreater(e, v)
        v1, _ = risk.parametric_var_es(0, .01, 1000, .95, 1)
        v10, _ = risk.parametric_var_es(0, .01, 1000, .95, 10)
        self.assertAlmostEqual(v10 / v1, np.sqrt(10))

    def test_sharpe_and_drawdown(self):
        r = pd.Series([.01, .02, .0, .01] * 10)
        self.assertAlmostEqual(risk.sharpe_ratio(r, 0.0), r.mean() * 252 / (r.std() * np.sqrt(252)))
        self.assertAlmostEqual(risk.max_drawdown(pd.Series([100, 120, 90, 110])), 0.25)

    def test_mc_vs_parametric_consistency(self):
        from src import stochastic as st
        w = np.array([.5, .5]); mu = np.array([.1, .1]); sig = np.array([.25, .30]); C = np.array([[1, .4], [.4, 1]])
        r, _, _ = st.simulate_portfolio(w, mu, sig, C, 1, 200_000, seed=9)
        mc, _ = risk.monte_carlo_var_es(r, 1000, .95)
        cov = np.outer(sig, sig) * C
        sd_d = np.sqrt(w @ cov @ w / 252)
        par, _ = risk.parametric_var_es(float(w @ mu) / 252, sd_d, 1000, .95, 1)
        self.assertAlmostEqual(mc / par, 1.0, delta=0.04)


if __name__ == "__main__":
    unittest.main()
