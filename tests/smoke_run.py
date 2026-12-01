"""Developer smoke test: runs app.py page by page against a STUB of Streamlit and Plotly.
It catches Python errors in app logic only. It does NOT prove the real UI renders; use `streamlit run app.py` for that.
Usage:  python tests/smoke_run.py"""
import runpy, sys, types, os
from unittest.mock import MagicMock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


class Ctx:
    def __init__(self, st): self._st = st
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, n): return getattr(self._st, n)


class FakeSt(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state, self.overrides, self.errors, self.calls = {}, {}, [], 0
        self.sidebar = Ctx(self)

    def reset(self, **ov):
        self.session_state, self.overrides, self.errors, self.calls = {}, ov, [], 0

    def _ov(self, label, default):
        return self.overrides.get(label, default)

    def radio(self, label, options, index=0, **k): return self._ov(label, list(options)[index])
    def selectbox(self, label, options, index=0, **k): return self._ov(label, list(options)[index])
    def multiselect(self, label, options, default=None, **k): return self._ov(label, default or [])
    def number_input(self, label, min_value=None, max_value=None, value=None, step=None, **k):
        return self._ov(label, value if value is not None else min_value)
    def slider(self, label, min_value=None, max_value=None, value=None, step=None, **k):
        return self._ov(label, value if value is not None else min_value)
    def checkbox(self, label, value=False, **k): return self._ov(label, value)
    def button(self, label, **k): return self._ov(label, False)
    def file_uploader(self, *a, **k): return self._ov("upload", None)
    def data_editor(self, df, **k): return df
    def columns(self, n, **k): return [Ctx(self) for _ in range(n if isinstance(n, int) else len(n))]
    def tabs(self, labels): return [Ctx(self) for _ in labels]
    def expander(self, *a, **k): return Ctx(self)
    def spinner(self, *a, **k): return Ctx(self)
    def cache_data(self, func=None, **k): return func if callable(func) else (lambda f: f)
    def error(self, *a, **k): self.errors.append(str(a)); self.calls += 1
    def stop(self): raise SystemExit("st.stop()")
    def rerun(self): raise RuntimeError("st.rerun() called")
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        def noop(*a, **k): self.calls += 1
        return noop


fake = FakeSt()
sys.modules["streamlit"] = fake
sys.modules["plotly"] = MagicMock()
sys.modules["plotly.graph_objects"] = MagicMock()
PAGES = ["Dashboard Overview", "Market Data", "Stochastic Calculus Simulator", "Multi-Asset Portfolio",
         "Portfolio Optimization", "Risk Analytics", "Monte Carlo Engine", "Risk Backtesting",
         "AI Risk Intelligence", "Mathematical Framework"]


class Up:
    def __init__(self, b): self.b = b
    def getvalue(self): return self.b


def run(label, expect_error=False, expect_stop=False, **ov):
    fake.reset(**ov)
    try:
        runpy.run_path("app.py", run_name="__main__")
        status = "ok"
    except SystemExit:
        status = "stopped"
    ok = (status == "stopped" and bool(fake.errors) == expect_error) if expect_stop else (status == "ok" and bool(fake.errors) == expect_error)
    print(("PASS" if ok else "FAIL"), "-", label, f"[{status}, st.error calls: {len(fake.errors)}, ui calls: {fake.calls}]")
    return ok


results = [run(f"page: {p}", **{"Navigation": p, "Train models": True}) for p in PAGES]
results.append(run("long-format built-in data, dashboard", **{"Navigation": PAGES[0], "Data source": "Synthetic - OHLCV long (built-in)"}))
results.append(run("single asset (all pages that handle it)", **{"Navigation": PAGES[4], "Assets (1-10)": ["PSX_SIM_01"]}))
results.append(run("single asset dashboard", **{"Navigation": PAGES[0], "Assets (1-10)": ["PSX_SIM_01"]}))
results.append(run("4 assets + 20% cap -> infeasible message", expect_error=True,
                   **{"Navigation": PAGES[4], "Assets (1-10)": ["PSX_SIM_01", "PSX_SIM_02", "PSX_SIM_03", "PSX_SIM_04"]}))
results.append(run("4 assets, no cap optimization", **{"Navigation": PAGES[4], "No weight cap (optimizer)": True,
                   "Assets (1-10)": ["PSX_SIM_01", "PSX_SIM_02", "PSX_SIM_03", "PSX_SIM_04"]}))
results.append(run("bad custom weights are rejected", expect_stop=True, expect_error=True,
                   **{"Navigation": PAGES[0], "Weights": "Custom", "PSX_SIM_01": 50.0}))
results.append(run("Ledoit-Wolf + manual drift/vol, simulator", **{"Navigation": PAGES[2], "Covariance estimate": "Ledoit-Wolf shrinkage",
                   "Drift mu": "Manual", "Volatility sigma": "Manual", "Scenario": "Compare Historical vs Manual"}))
results.append(run("custom correlation, MC engine", **{"Navigation": PAGES[6], "Correlation": "Custom matrix", "Horizon": 10}))
results.append(run("1-day MC horizon", **{"Navigation": PAGES[6], "Horizon": 1}))
results.append(run("parametric backtest 99%", **{"Navigation": PAGES[7], "VaR method": "Parametric", "Confidence": 0.99}))
wide = open("data/RiskVisionAI_Synthetic_Historical_Prices.csv", "rb").read()
results.append(run("uploaded wide CSV", **{"Navigation": PAGES[1], "Data source": "Upload CSV", "upload": Up(wide)}))
results.append(run("upload with bad data is rejected cleanly", expect_error=True, expect_stop=True,
                   **{"Navigation": PAGES[1], "Data source": "Upload CSV", "upload": Up(b"Date,A\n2024-01-01,-5\n")}))
results.append(run("upload CSV not yet chosen", expect_stop=True, **{"Data source": "Upload CSV"}))
print(f"\n{sum(results)}/{len(results)} smoke scenarios passed (stubbed Streamlit/Plotly).")
sys.exit(0 if all(results) else 1)
