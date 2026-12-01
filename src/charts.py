"""Plotly charts in a dark navy / blue theme."""
import numpy as np
import plotly.graph_objects as go

BG, PANEL, GRID = "#0b1220", "#111c33", "#1e2d4d"
BLUE, CYAN, RED, AMBER, GREY = "#3b82f6", "#22d3ee", "#ef4444", "#f59e0b", "#94a3b8"
SEQ = [BLUE, CYAN, "#a78bfa", "#34d399", AMBER, "#f472b6", "#60a5fa", "#fb923c", "#2dd4bf", "#c084fc"]


def _base(fig, title, xt="", yt="", h=380):
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, height=h, template="plotly_dark",
                      paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color="#e6edf7", size=12),
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def lines(df, title, yt="", h=380):
    fig = go.Figure()
    for i, c in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[c], mode="lines", name=str(c), line=dict(width=1.6, color=SEQ[i % 10])))
    return _base(fig, title, "", yt, h)


def fan_chart(x, paths, title, yt="", n_lines=25):
    """paths: (n_paths, len(x)). Shows 5-95 and 25-75 percentile bands, median and a few sample paths."""
    p = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    fig = go.Figure()
    for lo, hi, col, name in ((p[0], p[4], "rgba(59,130,246,0.18)", "5-95%"), (p[1], p[3], "rgba(34,211,238,0.28)", "25-75%")):
        fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=col, name=name, hoverinfo="skip"))
    for row in paths[:n_lines]:
        fig.add_trace(go.Scatter(x=x, y=row, mode="lines", line=dict(width=0.6, color="rgba(148,163,184,0.35)"),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=p[2], mode="lines", name="Median", line=dict(width=3, color=AMBER)))
    return _base(fig, title, "Trading days ahead", yt)


def hist_var(values, var, es, title, xt, conf):
    fig = go.Figure(go.Histogram(x=values, nbinsx=70, marker_color=BLUE, opacity=0.9, name="Scenarios"))
    fig.add_vline(x=var, line=dict(color=AMBER, width=3), annotation_text=f"VaR {conf:.0%}")
    fig.add_vline(x=es, line=dict(color=RED, width=3, dash="dash"), annotation_text="ES", annotation_position="top left")
    return _base(fig, title, xt, "Scenarios")


def heatmap(df, title, zmin=-1, zmax=1, fmt=".2f"):
    fig = go.Figure(go.Heatmap(z=df.to_numpy(), x=list(df.columns), y=list(df.index), zmin=zmin, zmax=zmax,
                               colorscale="RdBu_r" if zmin < 0 else "Blues", texttemplate="%{z:" + fmt + "}"))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, title, h=420)


def weights_bar(df, title="Current vs optimized weights"):
    fig = go.Figure()
    for i, c in enumerate(df.columns):
        fig.add_trace(go.Bar(x=list(df.index), y=df[c] * 100, name=c, marker_color=[BLUE, CYAN][i % 2]))
    fig.update_layout(barmode="group")
    return _base(fig, title, "", "Weight (%)")


def bar(x, y, title, yt="", color=BLUE):
    return _base(go.Figure(go.Bar(x=list(x), y=list(y), marker_color=color)), title, "", yt, 320)


def grouped_bar(df, x, ycols, title, yt=""):
    fig = go.Figure()
    for i, c in enumerate(ycols):
        fig.add_trace(go.Bar(x=list(df[x]), y=list(df[c]), name=c, marker_color=SEQ[i]))
    fig.update_layout(barmode="group")
    return _base(fig, title, "", yt, 340)


def frontier(ef, assets_vol, assets_ret, names, cur, mv):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ef["volatility"] * 100, y=ef["return"] * 100, mode="lines", name="Efficient frontier",
                             line=dict(color=CYAN, width=3)))
    fig.add_trace(go.Scatter(x=assets_vol * 100, y=assets_ret * 100, mode="markers+text", text=names, textposition="top center",
                             name="Assets", marker=dict(color=GREY, size=8)))
    fig.add_trace(go.Scatter(x=[cur[0] * 100], y=[cur[1] * 100], mode="markers", name="Current portfolio",
                             marker=dict(color=AMBER, size=13, symbol="diamond")))
    fig.add_trace(go.Scatter(x=[mv[0] * 100], y=[mv[1] * 100], mode="markers", name="Minimum variance",
                             marker=dict(color=RED, size=14, symbol="star")))
    return _base(fig, "Efficient frontier (annual, model inputs)", "Volatility (%)", "Expected return (%)", 440)


def backtest(bt, conf):
    exc = bt[bt["Exception"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt.index, y=bt["Loss"] * 100, mode="lines", name="Realized loss", line=dict(color=GREY, width=1)))
    fig.add_trace(go.Scatter(x=bt.index, y=bt["VaR"] * 100, mode="lines", name=f"VaR {conf:.0%}", line=dict(color=CYAN, width=2)))
    fig.add_trace(go.Scatter(x=exc.index, y=exc["Loss"] * 100, mode="markers", name="Exceptions", marker=dict(color=RED, size=8)))
    return _base(fig, "Rolling 1-day VaR vs realized loss", "", "Loss (% of portfolio)", 400)


def scatter_lines(series_dict, title, yt):
    fig = go.Figure()
    for i, (name, s) in enumerate(series_dict.items()):
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=name, line=dict(color=SEQ[i], width=1.6)))
    return _base(fig, title, "", yt)


def brownian(t, W, names, title):
    fig = go.Figure()
    for i, w in enumerate(W):
        fig.add_trace(go.Scatter(x=t, y=w, mode="lines", name=names[i], line=dict(width=1.5, color=SEQ[i % 10])))
    return _base(fig, title, "Time (years)", "W(t)")


def histogram(values, title, xt, color=BLUE, nbins=70):
    return _base(go.Figure(go.Histogram(x=values, nbinsx=nbins, marker_color=color, opacity=0.9)), title, xt, "Paths", 340)
