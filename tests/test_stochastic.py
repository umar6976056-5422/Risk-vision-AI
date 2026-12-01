import unittest
import numpy as np
import pandas as pd
from src import data, stochastic as st
from src.stochastic import _log_steps


class TestStochastic(unittest.TestCase):
    def setUp(self):
        self.prices = data.load_builtin("wide")
        self.hist = st.estimate_hist(self.prices)

    def test_estimation_formulas(self):
        lr = data.log_returns(self.prices)
        c = "PSX_SIM_01"
        self.assertAlmostEqual(self.hist["sigma"][c], lr[c].std(ddof=1) * np.sqrt(252))
        self.assertAlmostEqual(self.hist["mu"][c], 252 * (lr[c].mean() + 0.5 * lr[c].var(ddof=1)))
        np.testing.assert_allclose(np.diag(self.hist["corr"]), 1)
        lw = st.estimate_hist(self.prices, shrinkage=True)
        self.assertEqual(lw["method"], "Ledoit-Wolf shrinkage")
        self.assertTrue(st.check_corr(lw["corr"].to_numpy())["positive_definite"])

    def test_scenario_modes(self):
        n = len(self.hist["mu"])
        man = pd.DataFrame({"mu": [0.05] * n, "sigma": [0.2] * n}, index=self.hist["mu"].index)
        s = st.build_scenario(self.hist, "Manual", "Historical", man)
        self.assertTrue((s["mu"] == 0.05).all()); self.assertTrue(np.allclose(s["sigma"], self.hist["sigma"]))
        s = st.build_scenario(self.hist, "Historical", "Manual", man)
        np.testing.assert_allclose(np.diag(s["cov"]), 0.04)
        man.iloc[0, 1] = -1
        with self.assertRaises(ValueError): st.build_scenario(self.hist, "Historical", "Manual", man)

    def test_cholesky_and_repair(self):
        C = self.hist["corr"].to_numpy()
        L, info = st.safe_cholesky(C)
        np.testing.assert_allclose(L @ L.T, C, atol=1e-10); self.assertFalse(info["adjusted"])
        bad = np.array([[1, .9, -.9], [.9, 1, .9], [-.9, .9, 1.0]])               # not positive definite
        self.assertFalse(st.check_corr(bad)["positive_definite"])
        L, info = st.safe_cholesky(bad)
        self.assertTrue(info["adjusted"]); self.assertGreater(info["max_change"], 0)
        F, _ = st.repair_corr(bad)
        np.testing.assert_allclose(np.diag(F), 1); self.assertTrue(st.check_corr(F)["positive_definite"])

    def test_symmetrize(self):
        M = st.symmetrize_corr([[5, .3, .1], [.9, 5, .2], [.9, .9, 5]])
        np.testing.assert_allclose(M, [[1, .3, .1], [.3, 1, .2], [.1, .2, 1]])

    def test_shock_covariance(self):
        sig = np.array([.2, .3, .25]); C = np.array([[1, .5, .2], [.5, 1, .4], [.2, .4, 1]])
        mu = 0.5 * sig**2                                                        # cancels Ito term
        term, _, _ = st.simulate_gbm(np.ones(3), mu, sig, C, 1, 200_000, seed=3)
        emp = np.cov(np.log(term).T) * 252
        np.testing.assert_allclose(emp, np.outer(sig, sig) * C, atol=0.004)

    def test_positive_reproducible_chunk_invariant(self):
        args = ([100, 50], [.1, .1], [.2, .3], np.array([[1, .5], [.5, 1]]), 10, 2500)
        a, pa, _ = st.simulate_gbm(*args, seed=5); b, _, _ = st.simulate_gbm(*args, seed=5)
        c, _, _ = st.simulate_gbm(*args, seed=6)
        np.testing.assert_array_equal(a, b); self.assertFalse(np.array_equal(a, c))
        self.assertTrue((a > 0).all() and (pa > 0).all()); self.assertEqual(pa.shape, (1000, 11, 2))
        big = np.vstack([s for _, s, _ in _log_steps(args[1], args[2], args[3], 10, 2500, 5, 252, chunk=2500)])
        small = np.vstack([s for _, s, _ in _log_steps(args[1], args[2], args[3], 10, 2500, 5, 252, chunk=500)])
        np.testing.assert_allclose(big, small)

    def test_gbm_mean(self):
        term, _, _ = st.simulate_gbm([100], [.10], [.2], np.eye(1), 10, 200_000, seed=2)
        self.assertAlmostEqual(term.mean() / 100, np.exp(.10 * 10 / 252), delta=0.002)

    def test_portfolio_simulation(self):
        w = np.array([.5, .5]); mu = np.array([.1, .2]); sig = np.array([.2, .3]); C = np.array([[1, .3], [.3, 1]])
        r, paths, _ = st.simulate_portfolio(w, mu, sig, C, 1, 200_000, seed=1)
        self.assertAlmostEqual(r.mean(), float(w @ np.exp(mu / 252)) - 1, delta=2e-4)
        self.assertEqual(paths.shape[1], 2); np.testing.assert_allclose(paths[:, 0], 1)
        r10, p10, _ = st.simulate_portfolio(w, mu, sig, C, 10, 3000, seed=1)
        np.testing.assert_allclose(p10[:, -1] - 1, r10[:1000])

    def test_brownian(self):
        t, W = st.brownian_motion(252, 1.0, 20000, seed=1)
        np.testing.assert_allclose(W[:, 0], 0)
        self.assertAlmostEqual(W[:, -1].var(), 1.0, delta=0.05)                  # Var(W_T) = T
        t, W2 = st.correlated_brownian(0.8, 20000, 1.0, seed=2)
        self.assertAlmostEqual(np.corrcoef(np.diff(W2[:, 0]), np.diff(W2[:, 1]))[0, 1], 0.8, delta=0.02)


if __name__ == "__main__":
    unittest.main()
