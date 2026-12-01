import unittest
import numpy as np
import pandas as pd
from src import data


def small_wide(n=100, assets=("A", "B")):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=n)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, len(assets))), axis=0))
    df = pd.DataFrame(px, columns=list(assets)); df.insert(0, "Date", idx.strftime("%Y-%m-%d"))
    return df


class TestData(unittest.TestCase):
    def test_builtin_both_formats_agree(self):
        w, l = data.load_builtin("wide"), data.load_builtin("long")
        self.assertEqual(w.shape, (785, 10)); self.assertEqual(l.shape, (785, 10))
        np.testing.assert_allclose(w.to_numpy(), l.to_numpy(), atol=1e-4)
        clean, rep = data.clean_panel(w)
        self.assertEqual(rep["n_assets"], 10); self.assertEqual(rep["missing_counts"].sum(), 0)

    def test_format_detection_and_case(self):
        long = pd.DataFrame({"date": ["2024-01-01"] * 2, "ticker": ["X", "Y"], "close": [1.0, 2.0]})
        raw = long.to_csv(index=False).encode()
        df = data.read_csv_bytes(raw)
        self.assertEqual(data.detect_format(df), "long")
        self.assertEqual(data.detect_format(small_wide()), "wide")
        with self.assertRaises(ValueError): data.detect_format(pd.DataFrame({"x": [1]}))

    def test_duplicates_and_bad_values(self):
        w = small_wide(); d = w.copy(); d.loc[3, "Date"] = d.loc[2, "Date"]
        with self.assertRaises(ValueError): data.to_panel(d)
        long = pd.DataFrame({"Date": ["2024-01-01"] * 2, "Ticker": ["X", "X"], "Close": [1.0, 2.0]})
        with self.assertRaises(ValueError): data.to_panel(long)
        t = w.copy(); t["A"] = t["A"].astype(object); t.loc[1, "A"] = "oops"
        with self.assertRaises(ValueError): data.to_panel(t)
        neg = data.to_panel(w); neg.iloc[4, 0] = -5
        with self.assertRaises(ValueError): data.clean_panel(neg)
        with self.assertRaises(ValueError): data.clean_panel(data.to_panel(small_wide(30)))  # too short

    def test_missing_policies(self):
        p = data.to_panel(small_wide()); p.iloc[10:12, 0] = np.nan          # gap of 2 days
        with self.assertRaises(ValueError): data.clean_panel(p, "error")
        out, rep = data.clean_panel(p, "complete_case"); self.assertEqual(len(out), 98); self.assertTrue(rep["notes"])
        out, rep = data.clean_panel(p, "ffill", 3); self.assertEqual(len(out), 100)
        p.iloc[20:26, 1] = np.nan                                              # gap of 6 days
        with self.assertRaises(ValueError): data.clean_panel(p, "ffill", 3)    # never silently fills long gaps

    def test_returns(self):
        p = pd.DataFrame({"A": [100.0, 110.0, 99.0]})
        np.testing.assert_allclose(data.simple_returns(p)["A"], [0.1, -0.1])
        np.testing.assert_allclose(data.log_returns(p)["A"], np.log([1.1, 0.9]))


if __name__ == "__main__":
    unittest.main()
