"""RiskVision AI - Intelligent Stochastic Portfolio Risk Analysis and Decision Support System.
Run:  streamlit run app.py        (educational tool - not investment advice)"""
import numpy as np
import pandas as pd
import streamlit as st

from src import (backtesting, charts, data, framework, ml_models, optimization,
                 portfolio as pf, risk, stochastic, ui)

st.set_page_config(page_title="RiskVision AI", page_icon="📊", layout="wide")
ui.inject_css()

PAGES = ["Dashboard Overview", "Market Data", "Stochastic Calculus Simulator", "Multi-Asset Portfolio",
         "Portfolio Optimization", "Risk Analytics", "Monte Carlo Engine", "Risk Backtesting",
         "AI Risk Intelligence", "Mathematical Framework"]
SOURCES = ["Synthetic - wide prices (built-in)", "Synthetic - OHLCV long (built-in)", "Upload CSV"]
WIDE_TEMPLATE = "Date,ASSET_A,ASSET_B\n2024-01-02,100.00,50.00\n2024-01-03,101.20,49.80\n2024-01-04,100.70,50.40\n"
LONG_TEMPLATE = ("Date,Ticker,Close\n2024-01-02,ASSET_A,100.00\n2024-01-02,ASSET_B,50.00\n"
                 "2024-01-03,ASSET_A,101.20\n2024-01-03,ASSET_B,49.80\n")
CUR = "Rs."
money = lambda x: ui.money(x, CUR)

# ============================================================== SIDEBAR
st.sidebar.markdown("### 📊 RiskVision AI")
st.sidebar.caption("Stochastic portfolio risk analysis")
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
st.sidebar.divider()

source = st.sidebar.selectbox("Data source", SOURCES)
with st.sidebar.expander("Data options"):
    fmt_label = st.selectbox("Upload format", ["Auto-detect", "Wide", "Long"])
    policy_label = st.radio("Missing prices", ["Reject file", "Complete-case (drop dates)", "Limited forward fill (I consent)"])
    ffill_limit = int(st.number_input("Max forward-fill days", 1, 10, 3))
    ann = int(st.number_input("Trading days per year", 1, 366, 252, help="252 for daily trading data."))
policy = {"Reject file": "error", "Complete-case (drop dates)": "complete_case"}.get(policy_label, "ffill")
fmt = {"Auto-detect": "auto", "Wide": "wide", "Long": "long"}[fmt_label]

synthetic = source != "Upload CSV"
raw, kind = None, ("wide" if source == SOURCES[0] else "long")
if not synthetic:
    up = st.sidebar.file_uploader("Upload CSV (wide or long)", type="csv")
    if up is None:
        st.title("RiskVision AI")
        st.info("Upload a price CSV in the sidebar.\n\n**Wide:** `Date` + one numeric price column per asset.  "
                "**Long:** `Date, Ticker, Close` (extra columns allowed).  Templates are on the Market Data page "
                "once a file is loaded, or use the built-in synthetic data from the *Data source* menu.")
        st.download_button("Download wide template", WIDE_TEMPLATE, "template_wide.csv", "text/csv")
        st.download_button("Download long template", LONG_TEMPLATE, "template_long.csv", "text/csv")
        st.stop()
    raw = up.getvalue()


@st.cache_data(show_spinner=False)
def load_data(kind, raw, fmt, policy, limit):
    panel = data.load_builtin(kind) if raw is None else data.to_panel(data.read_csv_bytes(raw), fmt)
    return data.clean_panel(panel, policy, limit)


try:
    panel, rep = load_data(kind, raw, fmt, policy, ffill_limit)
except ValueError as e:
    st.error(f"Data problem: {e}")
    st.stop()

cols = list(panel.columns)
assets = st.sidebar.multiselect("Assets (1-10)", cols, default=cols[:data.MAX_ASSETS], max_selections=data.MAX_ASSETS)
if not assets:
    st.error("Select at least one asset in the sidebar.")
    st.stop()
prices, n = panel[assets], len(assets)

v0 = float(st.sidebar.number_input(f"Portfolio value ({CUR})", 1000.0, value=1_000_000.0, step=100_000.0))
wmode = st.sidebar.radio("Weights", ["Equal", "Custom"], horizontal=True)
w, weights_err = None, None
if wmode == "Equal":
    w = pf.equal_weights(n)
else:
    with st.sidebar.expander("Custom weights (%)", expanded=True):
        raw_w = [st.number_input(a, 0.0, 100.0, value=100.0 / n, step=1.0, key=f"w_{a}") for a in assets]
        normalize = st.checkbox("Normalize to 100%")
    try:
        w = pf.validate_weights(np.array(raw_w) / 100, normalize)
    except ValueError as e:
        weights_err = str(e)
        st.sidebar.error(weights_err)
nocap = st.sidebar.checkbox("No weight cap (optimizer)")
cap_pct = st.sidebar.number_input("Max weight per asset (%)", 1.0, 100.0, 20.0, 1.0, disabled=nocap)
cap = None if nocap else cap_pct / 100
shrink = st.sidebar.radio("Covariance estimate", ["Sample", "Ledoit-Wolf shrinkage"]) != "Sample"
with st.sidebar.expander("Scenario (drift / volatility / correlation)"):
    drift_mode = st.selectbox("Drift mu", ["Historical", "Manual"])
    vol_mode = st.selectbox("Volatility sigma", ["Historical", "Manual"])
    corr_src = st.radio("Correlation", ["Estimated from data", "Custom matrix"])
    st.caption("Edit manual values and the custom matrix on the Stochastic Calculus Simulator page.")
n_sims = int(st.sidebar.slider("Monte Carlo paths", 1000, 20000, 5000, step=1000))
seed = int(st.sidebar.number_input("Random seed", 0, 2**31 - 1, 42))
rf = float(st.sidebar.number_input("Risk-free rate (annual, your assumption)", 0.0, 1.0, 0.0, 0.005, format="%.3f"))

# ============================================================== SHARED CALCULATIONS
hist = stochastic.estimate_hist(prices, ann, shrink)
man = st.session_state.get("manual_df")
if man is None or list(man.index) != assets:
    man = pd.DataFrame({"mu": hist["mu"].round(4), "sigma": hist["sigma"].round(4)})
    st.session_state["manual_df"] = man
cc = st.session_state.get("corr_df")
if cc is None or list(cc.index) != assets:
    cc = hist["corr"].round(3)
    st.session_state["corr_df"] = cc
corr_override = stochastic.symmetrize_corr(cc.to_numpy()) if corr_src == "Custom matrix" else None
scn_note = None
try:
    scn = stochastic.build_scenario(hist, drift_mode, vol_mode, man, corr_override)
except ValueError as e:
    scn_note = f"Manual scenario is invalid ({e}). Historical values are used until it is fixed."
    scn = stochastic.build_scenario(hist, "Historical", "Historical", None, corr_override)
MU, SIG, COV, CORR = scn["mu"].to_numpy(), scn["sigma"].to_numpy(), scn["cov"], scn["corr"]
simple = data.simple_returns(prices)
if w is not None:
    port_ret = pf.daily_portfolio_returns(simple, w)
    mu_d = float(w @ MU) / ann
    sig_d = float(np.sqrt(w @ COV @ w)) / np.sqrt(ann)
_mc = {}


def mc_run(weights, h):
    key = (tuple(np.round(weights, 8)), h)
    if key not in _mc:
        _mc[key] = stochastic.simulate_portfolio(weights, MU, SIG, CORR, h, n_sims, seed, ann)
    return _mc[key]


def needs_weights():
    if w is None:
        st.error(f"Fix the portfolio weights in the sidebar first. {weights_err}")
        st.stop()


def header(title):
    st.title(title)
    ui.badge(synthetic)
    if scn_note:
        st.warning(scn_note)


def get_table():
    return risk.risk_table(port_ret, v0, mu_d, sig_d, {h: mc_run(w, h)[0] for h in risk.HORIZONS})


def chol_notice(info):
    if info["adjusted"]:
        st.warning(f"The correlation matrix was not positive definite (smallest eigenvalue {info['min_eigenvalue']:.2e}). "
                   f"It was repaired by eigenvalue clipping (largest change {info['max_change']:.3f}) before Cholesky.")


# ============================================================== PAGES
def page_dashboard():
    needs_weights()
    header("Dashboard Overview")
    vals = pf.value_series(port_ret, v0)
    rt = get_table()
    pick = lambda m, c, h: rt[(rt.Method == m) & (rt.Confidence == c) & (rt.Horizon == h)].iloc[0]
    ui.kpis([("Portfolio value", money(v0), None),
             ("Return (annualized, historical)", f"{port_ret.mean() * ann:.1%}", "Mean daily return x trading days."),
             ("Volatility (annualized)", f"{port_ret.std(ddof=1) * np.sqrt(ann):.1%}", None),
             ("Sharpe ratio", f"{risk.sharpe_ratio(port_ret, rf, ann):.2f}", f"Risk-free rate used: {rf:.1%}"),
             ("Max drawdown", f"{risk.max_drawdown(vals):.1%}", None)])
    a, b, c, d = pick("Monte Carlo", "95%", "1-day"), pick("Historical", "95%", "1-day"), None, pick("Monte Carlo", "95%", "10-day")
    ui.kpis([("1-day VaR 95% (Monte Carlo)", money(a.VaR), "Loss exceeded on about 5% of days under the model."),
             ("1-day ES 95% (Monte Carlo)", money(a.ES), "Average loss on those worst days."),
             ("1-day VaR 95% (Historical)", money(b.VaR), None),
             ("10-day VaR 95% (Monte Carlo)", money(d.VaR), None)])
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(charts.lines(vals.to_frame("Portfolio"), "Portfolio value, constant weights", CUR))
    with c2:
        terminal = mc_run(w, 10)[0]
        v, e = risk.monte_carlo_var_es(terminal, v0, 0.95)
        st.plotly_chart(charts.hist_var(-v0 * terminal, v, e, "10-day loss distribution (Monte Carlo)", f"Loss ({CUR})", 0.95))
    st.info(f"Under the model, there is about a 5% chance that the portfolio loses more than **{money(d.VaR)}** "
            f"over 10 trading days. When that happens, the average loss is about **{money(d.ES)}**. VaR is a threshold, not the worst case.")


def page_data():
    header("Market Data")
    ui.kpis([("Observations", f"{rep['n_obs']:,}", None), ("Assets in file", str(rep["n_assets"]), None),
             ("From", str(rep["start"].date()), None), ("To", str(rep["end"].date()), None)])
    for msg in rep["notes"]:
        st.info(msg)
    for msg in rep["warnings"]:
        st.warning(msg)
    if not rep["notes"] and not rep["warnings"] and rep["missing_counts"].sum() == 0:
        st.success("Data checks passed: dates sorted, no duplicates, no missing values, all prices positive.")
    if synthetic:
        st.info("The built-in data is computer-generated for demonstration. Tickers starting with PSX_SIM_ are fictional. "
                "It is **not** actual PSX data.")
    norm = st.checkbox("Rebase prices to 100", value=True)
    show = prices / prices.iloc[0] * 100 if norm else prices
    st.plotly_chart(charts.lines(show, "Price history (selected assets)", "Index (start = 100)" if norm else "Price"))
    stats = pd.DataFrame({"GBM drift mu": hist["mu"], "Volatility sigma": hist["sigma"],
                          "Avg simple return (annual)": hist["avg_simple_return_annual"]}).map(lambda x: f"{x:.2%}")
    st.markdown(f"**Historical estimates** ({hist['method']}, {ann} trading days/year, from daily log returns)")
    st.dataframe(stats)
    with st.expander("Missing values per asset"):
        st.dataframe(rep["missing_counts"].rename("Missing").to_frame())
    with st.expander("Price preview (last 15 rows)"):
        st.dataframe(prices.tail(15).round(2))
    with st.expander("CSV formats and templates"):
        st.markdown("**Wide:** `Date` + one price column per asset.  **Long:** `Date, Ticker, Close` (Sector, Open, High, Low, Volume optional; "
                    "Close is pivoted to a Date x Ticker table). Duplicate dates/pairs, text values and non-positive prices are rejected. "
                    "Missing prices are rejected unless you choose complete-case or limited forward fill in *Data options*.")
        st.download_button("Wide template", WIDE_TEMPLATE, "template_wide.csv", "text/csv")
        st.download_button("Long template", LONG_TEMPLATE, "template_long.csv", "text/csv")


def edit_df(df, key, state_key):
    edited = st.data_editor(df, key=key)
    if not edited.equals(df):
        st.session_state[state_key] = edited
        st.rerun()


def page_stochastic():
    header("Stochastic Calculus Simulator")
    st.caption("dS = mu S dt + sigma S dW.  Exact step: S(t+dt) = S(t) exp[(mu - 0.5 sigma^2) dt + sigma sqrt(dt) eps].  "
               "Full derivation: Mathematical Framework page.")
    t1, t2, t3 = st.tabs(["GBM simulation", "Parameters and correlation", "Brownian motion demo"])
    with t2:
        side = pd.DataFrame({"Historical mu": hist["mu"], "Manual mu": man["mu"], "Historical sigma": hist["sigma"],
                             "Manual sigma": man["sigma"]})
        st.markdown(f"**Active scenario:** drift = {drift_mode}, volatility = {vol_mode}, correlation = {corr_src}. "
                    "Manual values are scenario assumptions, not forecasts.")
        st.dataframe(side.map(lambda x: f"{x:.2%}"))
        st.markdown("**Edit manual assumptions** (annual, as decimals, e.g. 0.12 = 12%)")
        edit_df(man, "man_editor", "manual_df")
        if corr_src == "Custom matrix":
            st.markdown("**Edit custom correlation matrix** (upper triangle is used; diagonal fixed at 1)")
            edit_df(cc, "corr_editor", "corr_df")
        chk = stochastic.check_corr(CORR)
        st.write(f"Matrix check: symmetric = {chk['symmetric']}, unit diagonal = {chk['unit_diagonal']}, "
                 f"smallest eigenvalue = {chk['min_eigenvalue']:.4f}, positive definite = {chk['positive_definite']}")
        _, info = stochastic.safe_cholesky(CORR)
        chol_notice(info)
        st.plotly_chart(charts.heatmap(pd.DataFrame(CORR, index=assets, columns=assets), "Correlation used in the simulation"))
    with t1:
        c1, c2, c3 = st.columns(3)
        asset = c1.selectbox("Asset", assets)
        horizon = int(c2.slider("Horizon (trading days)", 5, 252, 63))
        both = c3.radio("Scenario", ["Active scenario", "Compare Historical vs Manual"])
        i = assets.index(asset)
        s0 = prices.iloc[-1].to_numpy()
        runs = {"Active scenario": scn}
        if both != "Active scenario":
            runs = {"Historical": stochastic.build_scenario(hist, "Historical", "Historical", None, corr_override)}
            try:
                runs["Manual"] = stochastic.build_scenario(hist, "Manual", "Manual", man, corr_override)
            except ValueError as e:
                st.warning(f"Manual scenario invalid: {e}")
        rows = []
        for name, sc in runs.items():
            term, paths, info = stochastic.simulate_gbm(s0, sc["mu"].to_numpy(), sc["sigma"].to_numpy(), sc["corr"], horizon,
                                                         n_sims, seed, ann)
            chol_notice(info)
            st.plotly_chart(charts.fan_chart(np.arange(horizon + 1), paths[:, :, i],
                                             f"{asset}: simulated price paths ({name})", "Price"))
            t = term[:, i]
            rows.append({"Scenario": name, "mu": f"{sc['mu'].iloc[i]:.2%}", "sigma": f"{sc['sigma'].iloc[i]:.2%}",
                         "Last price": f"{s0[i]:.2f}", "5th pct": f"{np.percentile(t, 5):.2f}",
                         "Median": f"{np.median(t):.2f}", "95th pct": f"{np.percentile(t, 95):.2f}"})
        st.dataframe(pd.DataFrame(rows).set_index("Scenario"))
        st.plotly_chart(charts.histogram(term[:, i], f"{asset}: terminal price distribution (last scenario shown)", "Price"))
        st.caption(f"{n_sims:,} paths, seed {seed}. Charts show the first 1,000 paths for speed. Start price = last observed price.")
    with t3:
        k = int(st.slider("Brownian paths", 1, 10, 5))
        t, W = stochastic.brownian_motion(252, 1.0, k, seed)
        st.plotly_chart(charts.brownian(t, W, [f"Path {j + 1}" for j in range(k)], "Standard Brownian motion W(t): W(0)=0, increments ~ N(0, dt)"))
        rho = st.slider("Correlation between two Brownian motions", -0.99, 0.99, 0.7, 0.01)
        t, W2 = stochastic.correlated_brownian(rho, 252, 1.0, seed)
        st.plotly_chart(charts.brownian(t, W2.T, ["W1", "W2"], "Correlated Brownian motions: dW = L dZ"))
        st.caption(f"Sample correlation of the increments: {np.corrcoef(np.diff(W2[:, 0]), np.diff(W2[:, 1]))[0, 1]:.2f} (target {rho:.2f}).")
        with st.expander("Why does the -0.5 sigma^2 term appear? (Ito correction)"):
            st.latex(r"d\ln S=\left(\mu-\tfrac12\sigma^2\right)dt+\sigma\,dW")
            st.write("Ito's Lemma adds a second-order term because (dW)^2 = dt. Log-prices therefore drift at mu - 0.5 sigma^2.")


def page_portfolio():
    needs_weights()
    header("Multi-Asset Portfolio")
    s = pf.stats(w, MU, COV)
    rc = pf.risk_contributions(w, COV)
    ui.kpis([("Assets", str(n), None), ("Expected return mu_p = w'mu", f"{s['return']:.2%}", "Uses the active scenario drift."),
             ("Volatility sqrt(w'Sigma w)", f"{s['volatility']:.2%}", "Annual."), ("Covariance", hist["method"], None)])
    tbl = pd.DataFrame({"Weight": w, f"Amount ({CUR})": w * v0, "Drift mu": MU, "Volatility": SIG,
                        "Risk contribution %": rc / rc.sum() * 100}, index=assets)
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(tbl.round(4))
        st.caption(f"Risk contributions add up to the portfolio volatility: sum = {rc.sum():.4f} vs sigma_p = {s['volatility']:.4f}.")
    with c2:
        st.plotly_chart(charts.bar(assets, rc / rc.sum() * 100, "Share of portfolio risk (%)", "%"))
    st.plotly_chart(charts.heatmap(pd.DataFrame(CORR, index=assets, columns=assets), "Correlation matrix"))
    with st.expander("Annual covariance matrix"):
        st.dataframe(pd.DataFrame(COV, index=assets, columns=assets).round(5))
    _, info = stochastic.safe_cholesky(CORR)
    chol_notice(info)


def portfolio_summary(wv):
    pr = pf.daily_portfolio_returns(simple, wv)
    ps = pf.stats(wv, MU, COV)
    hv = risk.historical_var_es(pr, v0, 0.95, 1)[0]
    pv = risk.parametric_var_es(float(wv @ MU) / ann, float(np.sqrt(wv @ COV @ wv)) / np.sqrt(ann), v0, 0.95, 1)[0]
    return {"Expected return": f"{ps['return']:.2%}", "Volatility": f"{ps['volatility']:.2%}",
            f"1-day VaR 95% Historical ({CUR})": f"{hv:,.0f}", f"1-day VaR 95% Parametric ({CUR})": f"{pv:,.0f}"}


def page_optimization():
    needs_weights()
    header("Portfolio Optimization")
    if n < 2:
        st.info("Select at least 2 assets to optimize.")
        return
    ok, msg = pf.cap_check(n, cap)
    if not ok:
        st.error(msg)
        return
    res = optimization.min_variance(COV, cap)
    if not res["success"]:
        st.error(res["message"])
        return
    wo = res["weights"]
    st.success(res["message"])
    st.caption(f"Objective: minimum variance, long-only, fully invested, max weight = {'none' if cap is None else f'{cap:.0%}'}. "
               "This is not a maximum-Sharpe portfolio.")
    cmp = pd.DataFrame({"Current": portfolio_summary(w), "Optimized": portfolio_summary(wo)})
    st.dataframe(cmp)
    wdf = pd.DataFrame({"Current": w, "Optimized": wo}, index=assets)
    st.plotly_chart(charts.weights_bar(wdf))
    with st.expander("Weights table"):
        st.dataframe((wdf * 100).round(2))
    st.markdown("#### Efficient frontier")
    try:
        ef = optimization.efficient_frontier(MU, COV, cap, 30)
        sc, so = pf.stats(w, MU, COV), pf.stats(wo, MU, COV)
        st.plotly_chart(charts.frontier(ef, SIG, MU, assets, (sc["volatility"], sc["return"]), (so["volatility"], so["return"])))
        st.caption("Built from the active scenario's drift and covariance. Estimated inputs, so the frontier is not a forecast or guarantee.")
    except ValueError as e:
        st.warning(f"Efficient frontier unavailable: {e}")


def page_risk():
    needs_weights()
    header("Risk Analytics")
    rt = get_table()
    vals = pf.value_series(port_ret, v0)
    ui.kpis([("Sharpe ratio", f"{risk.sharpe_ratio(port_ret, rf, ann):.2f}", f"Risk-free rate {rf:.1%}"),
             ("Max drawdown", f"{risk.max_drawdown(vals):.1%}", None),
             ("Daily volatility", f"{port_ret.std(ddof=1):.2%}", None),
             ("Annual volatility", f"{port_ret.std(ddof=1) * np.sqrt(ann):.1%}", None)])
    tabs = st.tabs(["1-day", "10-day"])
    for tab, h in zip(tabs, risk.HORIZONS):
        with tab:
            sub = rt[rt.Horizon == f"{h}-day"]
            wide = pd.DataFrame(index=["Historical", "Parametric", "Monte Carlo"])
            for c in ("90%", "95%", "99%"):
                s2 = sub[sub.Confidence == c].set_index("Method")
                wide[f"VaR {c}"], wide[f"ES {c}"] = s2["VaR"], s2["ES"]
            st.dataframe(wide.map(lambda x: f"{x:,.0f}"))
            conf = st.selectbox("Confidence for chart", ["90%", "95%", "99%"], index=1, key=f"conf{h}")
            s3 = sub[sub.Confidence == conf]
            st.plotly_chart(charts.grouped_bar(s3, "Method", ["VaR", "ES"], f"{h}-day VaR and ES at {conf} ({CUR})", CUR))
            method = st.radio("Loss distribution", ["Monte Carlo", "Historical"], horizontal=True, key=f"m{h}")
            a = float(conf.strip("%")) / 100
            if method == "Monte Carlo":
                lv = -v0 * mc_run(w, h)[0]
            else:
                lv = -v0 * risk.horizon_returns(port_ret, h).to_numpy()
            v, e = risk.var_es(lv, a)
            st.plotly_chart(charts.hist_var(lv, v, e, f"{h}-day loss distribution ({method})", f"Loss ({CUR})", a))
    st.caption(f"Loss = V0 - V_T (positive = loss). Constant-weight portfolio of {money(v0)}. Historical 10-day uses overlapping rolling "
               "compounded returns; Monte Carlo simulates all 10 days; Parametric is normal with square-root-of-time scaling. "
               "VaR is a quantile threshold, not the maximum loss.")


def page_mc():
    needs_weights()
    header("Monte Carlo Engine")
    c1, c2 = st.columns(2)
    h = int(c1.radio("Horizon", [1, 10], format_func=lambda x: f"{x}-day", horizontal=True))
    conf = float(c2.selectbox("Confidence", [0.90, 0.95, 0.99], index=1, format_func=lambda a: f"{a:.0%}"))
    term, stored, info = mc_run(w, h)
    chol_notice(info)
    losses = -v0 * term
    v, e = risk.monte_carlo_var_es(term, v0, conf)
    ui.kpis([(f"VaR {conf:.0%}", money(v), None), ("Expected shortfall", money(e), None),
             ("Expected value", money(v0 * (1 + term.mean())), None), ("Median value", money(v0 * (1 + np.median(term))), None),
             ("Worst simulated loss", money(losses.max()), None)])
    if h > 1:
        st.plotly_chart(charts.fan_chart(np.arange(h + 1), v0 * stored, f"Simulated portfolio value paths ({h} days)", CUR))
    else:
        st.info("A 1-day horizon has a single step, so there are no paths to draw. See the distributions below.")
    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(charts.histogram(v0 * (1 + term), "Terminal portfolio value", CUR, charts.CYAN))
    with d2:
        st.plotly_chart(charts.hist_var(losses, v, e, "Loss distribution", f"Loss ({CUR})", conf))
    st.caption(f"{n_sims:,} correlated GBM paths, seed {seed}, {ann} trading days/year, drift = {drift_mode}, volatility = {vol_mode}. "
               "The full horizon is simulated day by day, not scaled from 1 day. Same seed gives the same results.")


def page_backtest():
    needs_weights()
    header("Risk Backtesting")
    c1, c2, c3 = st.columns(3)
    method = c1.radio("VaR method", ["Historical", "Parametric"], horizontal=True)
    conf = float(c2.selectbox("Confidence", [0.90, 0.95, 0.99], index=1, format_func=lambda a: f"{a:.0%}"))
    window = int(c3.slider("Estimation window (days)", 60, 500, 250))
    try:
        bt = backtesting.rolling_var_backtest(port_ret, conf, window, method)
    except ValueError as e:
        st.warning(str(e))
        return
    x, nobs = int(bt["Exception"].sum()), len(bt)
    kz = backtesting.kupiec_test(x, nobs, conf)
    ui.kpis([("Days tested", f"{nobs:,}", None), ("Exceptions", str(x), "Days when realized loss exceeded VaR."),
             ("Observed rate", f"{kz['rate']:.2%}", None), ("Expected rate", f"{kz['expected_rate']:.2%}", None),
             ("Kupiec p-value", f"{kz['p_value']:.3f}", "Unconditional coverage test.")])
    st.plotly_chart(charts.backtest(bt, conf))
    for msg in kz["warnings"]:
        st.warning(msg)
    verdict = ("The exception rate is statistically different from the expected rate at the 5% level."
               if kz["p_value"] < 0.05 else "The test finds no significant difference from the expected rate.")
    st.info(f"{verdict} This does not prove the model is valid: the test only checks how often VaR is exceeded, "
            "not whether exceptions cluster or how large they are.")
    st.caption(f"Each day's VaR uses only the previous {window} returns (no look-ahead). 1-day horizon, current constant weights applied to past returns.")


@st.cache_data(show_spinner=False)
def train_cached(r, horizon, ann_):
    return ml_models.train_models(r, horizon, ann_)


def page_ai():
    needs_weights()
    header("AI Risk Intelligence")
    st.caption("Two Random Forest models on the portfolio's daily returns. Features use only past data; the test set is the most "
               "recent 30% of days; risk classes use thresholds fitted on training data only. Estimates, not predictions or advice.")
    horizon = int(st.selectbox("Forward horizon for volatility target (days)", [5, 10, 20], index=1))
    if len(port_ret) < ml_models.MIN_ROWS:
        st.info(f"At least {ml_models.MIN_ROWS} observations are needed to train and test honestly (you have {len(port_ret)}). "
                "No metrics are shown.")
        return
    sig_ = (tuple(assets), tuple(np.round(w, 6)), horizon, ann, len(port_ret), source)
    if st.button("Train models", type="primary"):
        st.session_state["ml_sig"] = sig_
    if st.session_state.get("ml_sig") != sig_:
        st.info("Click **Train models** (takes a few seconds). Results are cached for the same portfolio and horizon.")
        return
    try:
        with st.spinner("Training Random Forests..."):
            res = train_cached(port_ret, horizon, ann)
    except ValueError as e:
        st.warning(str(e))
        return
    q1, q2 = res["thresholds"]
    st.info(f"Train: {res['n_train']} days (to {res['train_end'].date()}).  Test: {res['n_test']} days "
            f"({res['test_start'].date()} to {res['test_end'].date()}).  A {horizon}-day gap is removed between them to avoid overlap.  "
            f"Risk classes (annualized future volatility): Low < {q1:.1%} <= Medium < {q2:.1%} <= High.")
    ui.kpis([("Latest risk class (estimate)", res["latest_class"], f"Model estimate for the next {horizon} days."),
             (f"Latest {horizon}-day volatility (estimate)", f"{res['latest_vol']:.1%}", "Annualized.")])
    t1, t2, t3 = st.tabs(["Classifier", "Regressor", "Feature importance"])
    with t1:
        cm_, cl = res["classifier"], ml_models.CLASSES
        ui.kpis([("Accuracy", f"{cm_['accuracy']:.2%}", None), ("Precision (macro)", f"{cm_['precision']:.2%}", None),
                 ("Recall (macro)", f"{cm_['recall']:.2%}", None), ("F1 (macro)", f"{cm_['f1']:.2%}", None),
                 ("Baseline accuracy", f"{cm_['baseline_accuracy']:.2%}", "Always predicting the most common training class.")])
        st.plotly_chart(charts.heatmap(pd.DataFrame(cm_["confusion"], index=[f"Actual {c}" for c in cl],
                                                    columns=[f"Pred {c}" for c in cl]), "Confusion matrix (test set)",
                                       zmin=0, zmax=max(1, int(cm_["confusion"].max())), fmt="d"))
    with t2:
        rg = res["regressor"]
        ui.kpis([("MAE", f"{rg['mae']:.4f}", None), ("RMSE", f"{rg['rmse']:.4f}", None),
                 ("Baseline MAE (last 10-day vol)", f"{rg['persistence_mae']:.4f}", None),
                 ("Baseline MAE (training mean)", f"{rg['mean_mae']:.4f}", None)])
        better = rg["mae"] < min(rg["persistence_mae"], rg["mean_mae"])
        st.write("The model has a lower MAE than both simple baselines on the test set." if better else
                 "The model does **not** beat both simple baselines on MAE. Treat its output with caution.")
        st.plotly_chart(charts.scatter_lines({"Actual": res["test_actual"], "Predicted": res["test_pred"]},
                                             "Future realized volatility: actual vs predicted (test set)", "Annualized volatility"))
    with t3:
        a, b = st.columns(2)
        with a:
            st.plotly_chart(charts.bar(res["importance_clf"].index, res["importance_clf"].values, "Classifier", "Importance"))
        with b:
            st.plotly_chart(charts.bar(res["importance_reg"].index, res["importance_reg"].values, "Regressor", "Importance", charts.CYAN))
        st.caption("Importance shows which inputs the trees used most. It does not show cause and effect.")


def page_math():
    st.title("Mathematical Framework")
    ui.badge(synthetic)
    st.caption("Each card: formula, symbols, and a one-line meaning.")
    for title, latex, symbols, meaning in framework.CARDS:
        with st.expander(title):
            st.latex(latex)
            st.markdown(f"**Symbols:** {symbols}")
            st.markdown(f"**Meaning:** {meaning}")
    with st.expander("Conventions used in this app"):
        st.markdown("- Loss = V0 - V_T, positive when the portfolio loses value.\n"
                    "- Portfolio = constant weights (rebalanced daily); same convention for Historical, Parametric, Monte Carlo, backtest and AI.\n"
                    f"- Annualization: {ann} trading days per year (sidebar). Monte Carlo step dt = 1/{ann}.\n"
                    "- VaR = alpha-quantile of losses (linear interpolation). ES = mean of losses at or above VaR.\n"
                    "- Synthetic data is fictional and is not actual PSX data.")
    with st.expander("Model limitations"):
        st.markdown("GBM assumes constant drift and volatility, normal shocks and no jumps. Real markets show fat tails, volatility clustering, "
                    "illiquidity and trading halts. Estimates from history do not guarantee future results. "
                    "Educational tool, not investment advice.")


{"Dashboard Overview": page_dashboard, "Market Data": page_data, "Stochastic Calculus Simulator": page_stochastic,
 "Multi-Asset Portfolio": page_portfolio, "Portfolio Optimization": page_optimization, "Risk Analytics": page_risk,
 "Monte Carlo Engine": page_mc, "Risk Backtesting": page_backtest, "AI Risk Intelligence": page_ai,
 "Mathematical Framework": page_math}[page]()
st.sidebar.divider()
st.sidebar.caption("Educational tool. Not investment advice.")
