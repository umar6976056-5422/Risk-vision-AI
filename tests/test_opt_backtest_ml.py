import unittest
import numpy as np
import pandas as pd
from src import data, optimization as opt, backtesting as bt, ml_models as ml, stochastic as st, portfolio as pf


class TestOptimization(unittest.TestCase):
    def test_two_asset_closed_form(self):
        s1, s2, rho = .2, .4, 0.0
        cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
        r = opt.min_variance(cov, None)
        self.assertTrue(r["success"])
        w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
        np.testing.assert_allclose(r["weights"], [w1, 1 - w1], atol=1e-5)

    def test_cap_and_constraints_on_real_data(self):
        h = st.estimate_hist(data.load_builtin("wide"))
        cov = h["cov_annual"].to_numpy()
        r = opt.min_variance(cov, 0.20)
        self.assertTrue(r["success"])
        self.assertAlmostEqual(r["weights"].sum(), 1, places=6)
        self.assertTrue((r["weights"] >= -1e-9).all() and (r["weights"] <= 0.2 + 1e-6).all())
        eq = np.full(10, .1)
        self.assertLessEqual(r["weights"] @ cov @ r["weights"], eq @ cov @ eq + 1e-12)
        nocap = opt.min_variance(cov, None)
        self.assertLessEqual(nocap["weights"] @ cov @ nocap["weights"], r["weights"] @ cov @ r["weights"] + 1e-10)

    def test_infeasible_cap(self):
        r = opt.min_variance(np.eye(4) * .04, 0.20)
        self.assertFalse(r["success"]); self.assertIn("Infeasible", r["message"])

    def test_frontier(self):
        h = st.estimate_hist(data.load_builtin("wide"))
        ef = opt.efficient_frontier(h["mu"].to_numpy(), h["cov_annual"].to_numpy(), 0.2, 15)
        self.assertGreater(len(ef), 5)
        self.assertTrue((np.diff(ef["return"]) >= -1e-9).all())
        self.assertTrue((np.diff(ef["volatility"]) >= -1e-6).all())          # risk rises along the efficient frontier
        mv = opt.min_variance(h["cov_annual"].to_numpy(), .2)["weights"]
        self.assertAlmostEqual(ef["volatility"].iloc[0], np.sqrt(mv @ h["cov_annual"].to_numpy() @ mv), places=4)


class TestBacktest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.r = pd.Series(rng.normal(0.0005, 0.01, 800), index=pd.bdate_range("2021-01-01", periods=800))

    def test_no_lookahead(self):
        a = bt.rolling_var_backtest(self.r, .95, 250)
        r2 = self.r.copy(); r2.iloc[500] = -0.5                                   # change ONE day
        b = bt.rolling_var_backtest(r2, .95, 250)
        d = self.r.index[500]
        self.assertEqual(a.loc[:d, "VaR"].iloc[:-1].tolist(), b.loc[:d, "VaR"].iloc[:-1].tolist())   # earlier VaRs unchanged
        self.assertEqual(a.loc[d, "VaR"], b.loc[d, "VaR"])                         # VaR on day t ignores r_t
        self.assertTrue(b.loc[d, "Exception"])

    def test_exception_rate_sane_and_errors(self):
        out = bt.rolling_var_backtest(self.r, .95, 250)
        self.assertEqual(len(out), 550)
        self.assertLess(abs(out["Exception"].mean() - .05), .04)
        with self.assertRaises(ValueError): bt.rolling_var_backtest(self.r.iloc[:100], .95, 250)

    def test_kupiec(self):
        z = bt.kupiec_test(5, 100, .95)
        self.assertAlmostEqual(z["LR"], 0.0, places=9); self.assertAlmostEqual(z["p_value"], 1.0)
        n, x, p = 250, 12, .05
        lr = -2 * (np.log((1 - p)**(n - x) * p**x) - np.log((1 - x / n)**(n - x) * (x / n)**x))
        self.assertAlmostEqual(bt.kupiec_test(x, n, .95)["LR"], lr, places=8)
        self.assertTrue(bt.kupiec_test(0, 100, .99)["warnings"])                   # low-power warning
        self.assertGreaterEqual(bt.kupiec_test(0, 100, .99)["LR"], 0)


class TestML(unittest.TestCase):
    def test_target_alignment_hand(self):
        r = pd.Series([0., 1., 3., 6., 10.])
        t = ml.future_realized_vol(r, 2, 1)
        np.testing.assert_allclose(t.iloc[:3], [np.std([1, 3], ddof=1), np.std([3, 6], ddof=1), np.std([6, 10], ddof=1)])
        self.assertTrue(t.iloc[3:].isna().all())

    def test_features_use_only_past(self):
        rng = np.random.default_rng(0)
        r = pd.Series(rng.normal(0, .01, 200)); r2 = r.copy(); r2.iloc[150:] = 0.9   # change the future
        f1, f2 = ml.build_features(r), ml.build_features(r2)
        pd.testing.assert_frame_equal(f1.iloc[:150], f2.iloc[:150])

    def test_split_is_chronological_and_purged(self):
        rng = np.random.default_rng(0)
        r = pd.Series(rng.normal(0, .01, 600), index=pd.bdate_range("2022-01-01", periods=600))
        tr, te, _ = ml.prepare(r, 10)
        self.assertLess(tr.index.max(), te.index.min())
        gap = r.index.get_loc(te.index.min()) - r.index.get_loc(tr.index.max())
        self.assertGreater(gap, 10)

    def test_training_on_builtin_data(self):
        px = data.load_builtin("wide")
        r = pf.daily_portfolio_returns(data.simple_returns(px), pf.equal_weights(10))
        a = ml.train_models(r); b = ml.train_models(r)
        self.assertEqual(a["classifier"]["accuracy"], b["classifier"]["accuracy"])      # fixed seed
        self.assertEqual(a["classifier"]["confusion"].sum(), a["n_test"])
        self.assertIn(a["latest_class"], ml.CLASSES)
        q1, q2 = a["thresholds"]; self.assertLess(q1, q2)
        tr, _, _ = ml.prepare(r, 10)
        self.assertAlmostEqual(q1, np.quantile(tr["target"], 1 / 3))                    # thresholds from TRAIN only
        self.assertGreater(a["regressor"]["mae"], 0)

    def test_insufficient_data(self):
        with self.assertRaises(ValueError): ml.train_models(pd.Series(np.random.default_rng(0).normal(0, .01, 100)))


if __name__ == "__main__":
    unittest.main()
