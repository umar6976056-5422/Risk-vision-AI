"""Small Streamlit UI helpers: CSS theme, badges, KPI row."""
import streamlit as st

CSS = """<style>
.block-container{padding-top:1.4rem;max-width:1250px}
[data-testid="stSidebar"]{background:#0a1020;border-right:1px solid #1e2d4d}
[data-testid="stMetric"]{background:#111c33;border:1px solid #1e2d4d;border-left:4px solid #3b82f6;
  padding:10px 14px;border-radius:8px}
[data-testid="stMetricLabel"] p{color:#94a3b8;font-size:0.8rem}
h1,h2,h3{color:#e6edf7;letter-spacing:.2px}
.badge{display:inline-block;padding:3px 12px;border-radius:14px;font-size:.78rem;font-weight:600;margin-right:8px}
.badge-syn{background:#1d3a6e;color:#93c5fd;border:1px solid #3b82f6}
.badge-up{background:#0e3b43;color:#67e8f9;border:1px solid #22d3ee}
.note{color:#94a3b8;font-size:.85rem}
</style>"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def badge(synthetic: bool):
    if synthetic:
        st.markdown('<span class="badge badge-syn">Synthetic Demonstration Data</span>'
                    '<span class="note">Fictional PSX_SIM_ assets. Not actual PSX market data.</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-up">Uploaded Historical CSV</span>'
                    '<span class="note">Source and accuracy are the responsibility of the uploader.</span>', unsafe_allow_html=True)


def kpis(items):
    """items: list of (label, value, help text or None)."""
    cols = st.columns(len(items))
    for c, (label, value, hlp) in zip(cols, items):
        c.metric(label, value, help=hlp)


def money(x: float, cur: str = "Rs.") -> str:
    return f"{cur} {x:,.0f}"
