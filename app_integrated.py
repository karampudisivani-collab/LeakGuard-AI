import streamlit as st
import pandas as pd
import numpy as np
import re
import plotly.express as px
from pathlib import Path
from random_forest_engine import add_random_forest_results
from vendor_engine import render_vendor_intelligence

from file_processor import extract_uploaded_file, SUPPORTED_TYPES
from analysis_engine import analyze_dataframe
from detection_engine_v2 import detect_leakage, detection_summary
from inventory_engine import reconcile_inventory, add_transaction_context


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="LeakGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* =========================================================
   LEAKGUARD AI — NEON NOIR
   Deep navy-black glass panels, ember-orange signal colour,
   violet / cyan secondary data accents.
   ========================================================= */
:root {
  --lg-bg:#06080E;
  --lg-panel:rgba(16,20,32,.74);
  --lg-panel-solid:#0E1320;
  --lg-raised:#151B2B;
  --lg-border:rgba(255,255,255,.075);
  --lg-border-strong:rgba(255,138,31,.40);
  --lg-orange:#FF8A1F;
  --lg-orange-soft:#FFB454;
  --lg-orange-deep:#C2570A;
  --lg-violet:#8B7BFF;
  --lg-cyan:#5CC8FF;
  --lg-green:#2DD4A7;
  --lg-red:#FF4D6D;
  --lg-amber:#FFC857;
  --lg-text:#E8ECF4;
  --lg-muted:#8E98AE;
  --lg-dim:#5E687E;
}

html, body, [class*="css"] {
  font-family:'Inter',sans-serif;
  color:var(--lg-text);
  color-scheme:dark;
  background:var(--lg-bg);
}

/* ---------- Canvas: ambient glow + faint tech grid ---------- */
.stApp {
  background:
    radial-gradient(ellipse 60% 40% at 92% -4%, rgba(255,138,31,.15), transparent 62%),
    radial-gradient(ellipse 50% 40% at 4% 4%, rgba(139,123,255,.10), transparent 60%),
    linear-gradient(rgba(255,255,255,.022) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.022) 1px, transparent 1px),
    linear-gradient(180deg,#070A12 0%,#06080E 100%);
  background-size:auto, auto, 46px 46px, 46px 46px, auto;
  background-attachment:fixed;
  color:var(--lg-text);
}
[data-testid="stHeader"] {background:rgba(6,8,14,.55)!important;backdrop-filter:blur(12px);}
[data-testid="stToolbar"] * {color:var(--lg-muted)!important;}
.block-container {padding-top:1.4rem;padding-bottom:3rem;max-width:1600px;}
footer {visibility:hidden;}

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar {width:9px;height:9px;}
::-webkit-scrollbar-track {background:#0A0E17;}
::-webkit-scrollbar-thumb {background:#2A3350;border-radius:8px;}
::-webkit-scrollbar-thumb:hover {background:var(--lg-orange-deep);}

/* ---------- Typography ---------- */
h1,h2,h3,h4,h5 {
  font-family:'Space Grotesk',sans-serif!important;
  color:#FFFFFF!important;
  letter-spacing:-.3px;
}
.stApp h3 {
  font-size:1.05rem!important;font-weight:700!important;
  letter-spacing:2px!important;text-transform:uppercase;
  color:var(--lg-orange-soft)!important;
}
.stApp h2 {font-size:1.5rem!important;font-weight:700!important;}
.stApp h4 {
  font-size:1.02rem!important;font-weight:600!important;
  padding-left:12px;border-left:3px solid var(--lg-orange);
  margin-top:.4rem;
}
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {color:#C3CBDB;line-height:1.65;}
.stApp [data-testid="stMarkdownContainer"] strong {color:#FFFFFF;font-weight:600;}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p {color:var(--lg-muted)!important;font-size:.82rem;}
.stApp label, .stApp [data-testid="stWidgetLabel"] p {
  color:#AEB8CC!important;font-size:.82rem;font-weight:500;letter-spacing:.2px;
}
.stApp a {color:var(--lg-orange-soft)!important;text-decoration:none;}
.stApp a:hover {color:#FFFFFF!important;text-shadow:0 0 12px rgba(255,138,31,.55);}
hr {border-color:rgba(255,255,255,.07)!important;margin:1.6rem 0!important;}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#0B1019 0%,#070A12 100%)!important;
  border-right:1px solid var(--lg-border);
}

/* ---------- Hero ---------- */
.hero {
  position:relative;overflow:hidden;
  background:
    radial-gradient(ellipse at 100% 0%, rgba(255,138,31,.20), transparent 52%),
    linear-gradient(125deg, rgba(20,26,42,.92), rgba(10,13,22,.96));
  border:1px solid rgba(255,138,31,.28);
  border-radius:22px;
  padding:30px 34px 28px;
  margin-bottom:26px;
  box-shadow:0 0 0 1px rgba(255,255,255,.03) inset,
             0 24px 60px rgba(0,0,0,.45),
             0 0 46px rgba(255,138,31,.07);
}
.hero:before {
  content:"";position:absolute;left:0;top:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,rgba(255,180,84,.85),transparent);
}
.hero:after {
  content:"";position:absolute;width:300px;height:300px;right:-90px;top:-150px;
  border:1px solid rgba(255,138,31,.22);border-radius:50%;
  box-shadow:0 0 0 26px rgba(255,138,31,.04),0 0 0 54px rgba(139,123,255,.03);
  pointer-events:none;
}
.hero-top {display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;margin-bottom:10px;}
.hero .section-label, .section-label {
  display:flex;align-items:center;gap:10px;
  color:var(--lg-orange-soft);font-size:.72rem;font-weight:700;
  letter-spacing:2.4px;text-transform:uppercase;
  font-family:'JetBrains Mono',monospace;
}
.pulse {
  width:9px;height:9px;border-radius:50%;background:var(--lg-orange);
  box-shadow:0 0 0 0 rgba(255,138,31,.7);animation:lgpulse 2s infinite;
}
@keyframes lgpulse {
  0%{box-shadow:0 0 0 0 rgba(255,138,31,.65);}
  70%{box-shadow:0 0 0 12px rgba(255,138,31,0);}
  100%{box-shadow:0 0 0 0 rgba(255,138,31,0);}
}
.chip-row {display:flex;gap:8px;flex-wrap:wrap;}
.chip {
  font-family:'JetBrains Mono',monospace;font-size:.66rem;letter-spacing:1.3px;
  padding:5px 11px;border-radius:999px;color:#AEB8CC;
  background:rgba(255,255,255,.045);border:1px solid var(--lg-border);
}
.chip-orange {color:var(--lg-orange-soft);background:rgba(255,138,31,.10);border-color:rgba(255,138,31,.35);}
.chip-green {color:var(--lg-green);background:rgba(45,212,167,.09);border-color:rgba(45,212,167,.30);}
.hero h1 {
  font-family:'Space Grotesk',sans-serif!important;
  font-size:2.3rem;font-weight:700;letter-spacing:-1.2px;margin:4px 0 8px;
  color:#FFFFFF!important;
}
.hero h1 .accent {
  color:var(--lg-orange);text-shadow:0 0 18px rgba(255,138,31,.6);
}
.hero p {color:#9EA9BF!important;margin:0;font-size:.96rem;max-width:760px;line-height:1.65;}

/* ---------- KPI / metric cards ---------- */
div[data-testid="stMetric"] {
  position:relative;overflow:hidden;
  background:var(--lg-panel);
  backdrop-filter:blur(10px);
  border:1px solid var(--lg-border);
  border-radius:16px;
  padding:16px 18px 14px;
  box-shadow:0 10px 30px rgba(0,0,0,.30);
  transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease;
}
div[data-testid="stMetric"]:before {
  content:"";position:absolute;left:0;top:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,rgba(255,138,31,.7),transparent);
  opacity:.55;
}
div[data-testid="stMetric"]:hover {
  transform:translateY(-2px);
  border-color:var(--lg-border-strong);
  box-shadow:0 14px 36px rgba(0,0,0,.4),0 0 26px rgba(255,138,31,.10);
}
div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] * {
  color:var(--lg-muted)!important;font-size:.72rem!important;font-weight:600!important;
  letter-spacing:1.1px;text-transform:uppercase;
}
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * {
  font-family:'Space Grotesk',sans-serif!important;
  color:#FFFFFF!important;font-weight:700!important;font-size:1.7rem!important;
}
div[data-testid="stMetricDelta"] * {color:var(--lg-green)!important;}

/* ---------- AI Insight panel ---------- */
.ai-panel {
  display:grid;grid-template-columns:1.15fr 1fr;gap:28px;
  background:
    radial-gradient(ellipse at 0% 0%, rgba(255,138,31,.10), transparent 50%),
    var(--lg-panel);
  backdrop-filter:blur(10px);
  border:1px solid rgba(255,138,31,.30);
  border-radius:18px;padding:24px 26px;margin:18px 0 8px;
  box-shadow:0 18px 44px rgba(0,0,0,.38),0 0 34px rgba(255,138,31,.06);
}
@media (max-width:900px){.ai-panel{grid-template-columns:1fr;}}
.ai-head {display:flex;align-items:center;gap:10px;margin-bottom:14px;}
.ai-head .spark {font-size:1.15rem;color:var(--lg-orange);text-shadow:0 0 14px rgba(255,138,31,.8);}
.ai-head .ttl {font-family:'Space Grotesk',sans-serif;font-weight:600;color:#FFFFFF;font-size:.98rem;}
.ai-badge {
  margin-left:auto;font-size:.68rem;font-weight:600;letter-spacing:.6px;
  color:var(--lg-orange-soft);background:rgba(255,138,31,.12);
  border:1px solid rgba(255,138,31,.35);padding:4px 10px;border-radius:7px;
}
.ai-badge.ok {color:var(--lg-green);background:rgba(45,212,167,.10);border-color:rgba(45,212,167,.32);}
.ai-title {
  font-family:'Space Grotesk',sans-serif;font-size:1.4rem;font-weight:600;
  color:#FFFFFF;line-height:1.3;margin-bottom:10px;letter-spacing:-.4px;
}
.ai-body {color:#A9B3C7;font-size:.9rem;line-height:1.7;}
.ai-body b {color:var(--lg-orange-soft);font-weight:600;}
.ai-sub {
  font-size:.72rem;font-weight:600;color:#C3CBDB;letter-spacing:1.4px;
  text-transform:uppercase;margin-bottom:12px;
}
.factor {
  display:flex;flex-direction:column;gap:7px;
  background:rgba(255,255,255,.03);border:1px solid var(--lg-border);
  border-radius:11px;padding:11px 14px;margin-bottom:9px;
}
.factor-row {display:flex;justify-content:space-between;align-items:center;font-size:.84rem;color:#DDE3EF;}
.factor-row .val {font-family:'JetBrains Mono',monospace;color:var(--lg-orange-soft);font-size:.8rem;}
.bar {height:4px;background:rgba(255,255,255,.07);border-radius:4px;overflow:hidden;}
.bar > i {
  display:block;height:100%;border-radius:4px;
  background:linear-gradient(90deg,var(--lg-orange-deep),var(--lg-orange-soft));
  box-shadow:0 0 10px rgba(255,138,31,.55);
}

/* ---------- Upload ---------- */
div[data-testid="stFileUploader"] {background:transparent;}
[data-testid="stFileUploaderDropzone"] {
  background:var(--lg-panel)!important;
  border:1.5px dashed rgba(255,138,31,.45)!important;
  border-radius:16px!important;padding:22px!important;
  box-shadow:inset 0 0 40px rgba(255,138,31,.04);
  transition:all .2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color:var(--lg-orange)!important;
  box-shadow:inset 0 0 40px rgba(255,138,31,.08),0 0 26px rgba(255,138,31,.12);
}
[data-testid="stFileUploaderDropzone"] * {color:#B9C2D6!important;}
[data-testid="stFileUploaderDropzone"] svg {fill:var(--lg-orange)!important;}

/* ---------- Buttons ---------- */
.stButton>button, .stDownloadButton>button,
[data-testid="stFileUploaderDropzone"] button {
  background:rgba(255,138,31,.10)!important;
  color:var(--lg-orange-soft)!important;
  border:1px solid rgba(255,138,31,.50)!important;
  border-radius:10px!important;font-weight:600!important;letter-spacing:.3px;
  transition:all .18s ease!important;
}
.stButton>button *, .stDownloadButton>button *,
[data-testid="stFileUploaderDropzone"] button * {color:inherit!important;}
.stButton>button:hover, .stDownloadButton>button:hover,
[data-testid="stFileUploaderDropzone"] button:hover {
  background:linear-gradient(135deg,var(--lg-orange-deep),var(--lg-orange))!important;
  color:#0A0D14!important;border-color:var(--lg-orange-soft)!important;
  box-shadow:0 0 22px rgba(255,138,31,.45)!important;
  transform:translateY(-1px);
}
.stButton>button:disabled {opacity:.4;}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
  gap:6px;background:var(--lg-panel);border:1px solid var(--lg-border);
  border-radius:12px;padding:5px;
}
.stTabs [data-baseweb="tab"] {color:var(--lg-muted)!important;font-weight:600;border-radius:8px;}
.stTabs [aria-selected="true"] {
  color:var(--lg-orange-soft)!important;background:rgba(255,138,31,.12)!important;
  box-shadow:inset 0 0 0 1px rgba(255,138,31,.35);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}

/* ---------- Inputs / selects ---------- */
div[data-baseweb="select"]>div,
div[data-baseweb="input"]>div,
div[data-baseweb="textarea"]>div {
  background:var(--lg-panel-solid)!important;
  border:1px solid rgba(255,255,255,.10)!important;
  border-radius:10px!important;
  transition:border-color .15s ease,box-shadow .15s ease;
}
div[data-baseweb="select"]>div:hover,
div[data-baseweb="input"]>div:focus-within {
  border-color:rgba(255,138,31,.55)!important;
  box-shadow:0 0 0 3px rgba(255,138,31,.10);
}
div[data-baseweb="select"] *, div[data-baseweb="input"] *, div[data-baseweb="textarea"] *,
.stApp input, .stApp textarea {
  color:var(--lg-text)!important;-webkit-text-fill-color:var(--lg-text)!important;
}
div[data-baseweb="select"] svg {fill:var(--lg-orange)!important;}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
  background:#101626!important;border:1px solid rgba(255,138,31,.25)!important;
  border-radius:12px!important;box-shadow:0 18px 40px rgba(0,0,0,.6)!important;
}
[data-baseweb="popover"] *, [role="option"] {
  color:var(--lg-text)!important;-webkit-text-fill-color:var(--lg-text)!important;
  background-color:transparent;
}
[role="option"]:hover, [aria-selected="true"][role="option"] {
  background:rgba(255,138,31,.14)!important;
}

/* Radio / checkbox / slider */
[data-testid="stRadio"] label p {color:#C3CBDB!important;}
[data-testid="stRadio"] [role="radiogroup"] {gap:.4rem;}
div[data-baseweb="slider"] [role="slider"] {
  background:var(--lg-orange)!important;box-shadow:0 0 14px rgba(255,138,31,.7);
}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"],
[data-testid="stThumbValue"] {color:var(--lg-orange-soft)!important;}

/* ---------- Alerts ---------- */
[data-testid="stAlert"] {
  background:rgba(255,138,31,.06)!important;
  border:1px solid rgba(255,138,31,.22)!important;
  border-left:3px solid var(--lg-orange)!important;
  border-radius:12px!important;
}
[data-testid="stAlert"] > div {background:transparent!important;}
[data-testid="stAlert"] *, [data-testid="stAlert"] p {color:#E3E8F3!important;}
[data-testid="stAlert"] svg {fill:var(--lg-orange)!important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
  background:rgba(45,212,167,.06)!important;border-color:rgba(45,212,167,.25)!important;border-left-color:var(--lg-green)!important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) svg {fill:var(--lg-green)!important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
  background:rgba(255,77,109,.07)!important;border-color:rgba(255,77,109,.28)!important;border-left-color:var(--lg-red)!important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) svg {fill:var(--lg-red)!important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
  background:rgba(92,200,255,.05)!important;border-color:rgba(92,200,255,.22)!important;border-left-color:var(--lg-cyan)!important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) svg {fill:var(--lg-cyan)!important;}

/* ---------- Expanders ---------- */
[data-testid="stExpander"] {
  background:var(--lg-panel)!important;border:1px solid var(--lg-border)!important;
  border-radius:14px!important;overflow:hidden;backdrop-filter:blur(8px);
}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary {background:transparent!important;}
[data-testid="stExpander"] summary * {color:#E3E8F3!important;font-weight:600;}
[data-testid="stExpander"] summary:hover * {color:var(--lg-orange-soft)!important;}
[data-testid="stExpander"] svg {fill:var(--lg-orange)!important;}

/* ---------- Tables / dataframes ---------- */
[data-testid="stDataFrame"], [data-testid="stTable"] {
  background:var(--lg-panel)!important;
  border:1px solid var(--lg-border);border-radius:14px;overflow:hidden;
  color-scheme:dark!important;
  --gdg-bg-cell:#0D121E;
  --gdg-bg-cell-medium:#111827;
  --gdg-bg-header:#151C2E;
  --gdg-bg-header-hover:#1B2438;
  --gdg-bg-header-has-focus:#1B2438;
  --gdg-text-dark:#E8ECF4;
  --gdg-text-medium:#B3BDD0;
  --gdg-text-light:#8E98AE;
  --gdg-text-header:#FFB454;
  --gdg-border-color:rgba(255,255,255,.07);
  --gdg-accent-color:#FF8A1F;
  --gdg-accent-light:rgba(255,138,31,.16);
  --gdg-link-color:#FFB454;
  --gdg-bg-bubble:#1B2438;
}
.stApp table, .stApp thead, .stApp tbody, .stApp tr, .stApp td {
  background-color:#0D121E;color:#D5DBE8!important;border-color:rgba(255,255,255,.07)!important;
}
.stApp th {background:#151C2E!important;color:var(--lg-orange-soft)!important;font-weight:600!important;}

/* ---------- Charts as glass cards ---------- */
[data-testid="stPlotlyChart"] {
  background:var(--lg-panel);
  backdrop-filter:blur(8px);
  border:1px solid var(--lg-border);
  border-radius:16px;padding:8px 6px 2px;
  box-shadow:0 10px 30px rgba(0,0,0,.28);
}
.stApp .modebar {background:transparent!important;}
.stApp .modebar-btn path {fill:#7C879E!important;}
.stApp .modebar-btn:hover path {fill:var(--lg-orange)!important;}

/* ---------- Misc ---------- */
.stSpinner > div {border-top-color:var(--lg-orange)!important;}
.stApp :focus-visible {outline:2px solid var(--lg-orange)!important;outline-offset:2px!important;}
code {color:var(--lg-orange-soft)!important;background:rgba(255,138,31,.08)!important;border-radius:5px;}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PLOTLY THEME (applied automatically to every chart)
# --------------------------------------------------

LG_COLORWAY = ["#FF8A1F", "#8B7BFF", "#5CC8FF", "#2DD4A7", "#FFC857", "#FF4D6D"]

# Old light-theme colours (and plotly defaults) -> new neon palette
LG_COLOR_MAP = {
    "#C75C72": "#FF4D6D",  # critical
    "#3D52A0": "#FF8A1F",  # primary / high
    "#7091E6": "#FFB454",
    "#8697C4": "#8B7BFF",
    "#ADBBDA": "#5CC8FF",
    "#C58B3B": "#FFC857",  # moderate / warning
    "#4F927B": "#2DD4A7",  # low / safe
    "#F7F8FC": "#E8ECF4",
    "#636EFA": "#FF8A1F",
    "#EF553B": "#FF4D6D",
    "#00CC96": "#2DD4A7",
    "#AB63FA": "#8B7BFF",
    "#FFA15A": "#FFC857",
    "#19D3F3": "#5CC8FF",
    "#FF6692": "#FF7AA8",
    "#B6E880": "#9BE564",
    "#FF97FF": "#C79BFF",
    "#FECB52": "#FFE08A",
}


def _lg_remap(value):
    if isinstance(value, str):
        return LG_COLOR_MAP.get(value.upper(), value)
    if isinstance(value, (list, tuple)):
        return [_lg_remap(v) for v in value]
    return value


def apply_lg_theme(fig):
    """Restyle any Plotly figure to the LeakGuard neon-noir look."""
    for trace in fig.data:
        try:
            marker = getattr(trace, "marker", None)
            if marker is not None:
                if hasattr(marker, "color") and isinstance(marker.color, (str, list, tuple)):
                    marker.color = _lg_remap(marker.color)
                if hasattr(marker, "colors") and marker.colors is not None:
                    marker.colors = _lg_remap(list(marker.colors))
                line = getattr(marker, "line", None)
                if line is not None and isinstance(getattr(line, "color", None), str):
                    line.color = _lg_remap(line.color)
            tline = getattr(trace, "line", None)
            if tline is not None and isinstance(getattr(tline, "color", None), str):
                tline.color = _lg_remap(tline.color)
        except Exception:
            pass

    if any(getattr(t, "type", "") == "heatmap" for t in fig.data):
        fig.update_coloraxes(
            colorscale=[[0, "#0B1020"], [0.5, "#6B3A12"], [1, "#FF8A1F"]],
            colorbar=dict(outlinewidth=0, tickfont=dict(color="#9AA4B8")),
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=LG_COLORWAY,
        font=dict(family="Inter, sans-serif", color="#B3BDD0"),
        title_font=dict(family="Space Grotesk, sans-serif", color="#FFFFFF", size=16),
        legend=dict(font=dict(color="#B3BDD0"), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(
            bgcolor="#141A2A", bordercolor="#FF8A1F",
            font=dict(family="Inter, sans-serif", color="#FFFFFF"),
        ),
    )
    axis_style = dict(
        gridcolor="rgba(255,255,255,.06)",
        zerolinecolor="rgba(255,255,255,.12)",
        linecolor="rgba(255,255,255,.10)",
        tickfont=dict(color="#8E98AE"),
        title_font=dict(color="#9AA4B8"),
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


_original_plotly_chart = st.plotly_chart


def _themed_plotly_chart(fig, *args, **kwargs):
    try:
        apply_lg_theme(fig)
    except Exception:
        pass
    kwargs.setdefault("theme", None)  # use our theme, not Streamlit's
    return _original_plotly_chart(fig, *args, **kwargs)


st.plotly_chart = _themed_plotly_chart



# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def normalise_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def prepare_dataframe(df):
    df = df.copy()
    df.columns = [normalise_name(c) for c in df.columns]

    for col in df.columns:
        if df[col].dtype == "object":
            cleaned = (
                df[col].astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("₹", "", regex=False)
                .str.strip()
            )

            converted = pd.to_numeric(cleaned, errors="coerce")

            if converted.notna().mean() >= 0.85:
                df[col] = converted

    aliases = {
        "transaction_id": ["txn_id", "transaction_no", "transaction_number", "invoice_id", "invoice_no", "invoice_number", "bill_no", "voucher_no", "reference_no", "payment_id"],
        "date": ["transaction_date", "invoice_date", "bill_date", "payment_date", "posting_date", "document_date"],
        "vendor_name": ["supplier", "supplier_name", "vendor", "merchant", "party_name", "payee", "customer_name"],
        "vendor_id": ["supplier_id", "vendor_code", "supplier_code", "party_code"],
        "product_name": ["item", "item_name", "product", "description", "material_name"],
        "product_id": ["item_id", "sku", "item_code", "product_code", "material_code"],
        "quantity": ["qty", "units", "item_quantity", "billed_qty", "ordered_quantity"],
        "unit_price": ["rate", "price", "price_per_unit", "unit_rate", "item_rate", "cost_per_unit"],
        "total_amount": ["amount", "invoice_amount", "invoice_value", "transaction_amount", "payment_amount", "net_amount", "grand_total", "line_total", "total_value", "value"],
    }
    for canonical, alternatives in aliases.items():
        if canonical not in df.columns:
            source = next((name for name in alternatives if name in df.columns), None)
            if source:
                df[canonical] = df[source]
    return df


def detect_dataset_type(df):
    columns = {str(c).strip().lower() for c in df.columns}
    transaction_signals = {"transaction_id", "vendor_id", "vendor_name", "date", "supplier_id", "supplier_name", "invoice_id", "invoice_number", "unit_price", "total_amount", "quantity", "product_id", "product_name"}
    inventory_signals = {"opening_stock", "purchased_quantity", "received_quantity", "sold_quantity", "closing_stock"}
    inventory_score = len(columns & inventory_signals)
    year_columns = [c for c in columns if re.fullmatch(r"(?:19|20)\d{2}(?:\.0)?", str(c))]
    has_country = bool({"country_name", "country", "country_code"} & columns)
    has_indicator = "indicator_name" in columns or "indicator_code" in columns
    indicator_text = " ".join(df["indicator_name"].dropna().astype(str).head(5).tolist()).lower() if "indicator_name" in df.columns else ""
    if has_country and has_indicator and len(year_columns) >= 3 and ("foreign direct investment" in indicator_text or "fdi" in indicator_text):
        return "FDI Dataset"
    if inventory_score >= 3:
        return "Inventory Data"
    has_amount = "total_amount" in columns
    has_context = bool(columns & {"transaction_id", "vendor_id", "vendor_name", "date", "product_id", "product_name", "invoice_id", "invoice_number"})
    if {"quantity", "unit_price", "total_amount"}.issubset(columns) or (has_amount and has_context):
        return "Financial Transactions"
    return "General Dataset"

def money(value):
    return f"₹{value:,.2f}"



def render_ai_insight(summary, signal_counts):
    """AI Insight panel — every figure is computed from the real detection results."""
    total = max(int(summary.get("transactions", 0) or 0), 1)
    flagged = int(summary.get("flagged", 0) or 0)
    critical = int(summary.get("critical", 0) or 0)
    exposure = float(summary.get("potential_exposure", 0) or 0)
    share = flagged / total * 100

    if critical > 0:
        badge, badge_cls = "High Impact", ""
        title = f"{critical:,} critical finding{'s' if critical != 1 else ''} need review first"
    elif flagged > 0:
        badge, badge_cls = "Moderate Impact", ""
        title = f"{flagged:,} records are worth a closer look"
    else:
        badge, badge_cls = "Nominal", "ok"
        title = "No records reached the review threshold"

    body = (
        f"<b>{flagged:,}</b> of <b>{total:,}</b> transactions (<b>{share:.1f}%</b>) entered the "
        f"review queue, with an estimated potential exposure of <b>{money(exposure)}</b>. "
        "These are prioritisation signals, not proof of fraud or confirmed loss."
    )

    labels = [
        ("rule_based", "Business rules"),
        ("iqr", "IQR statistics"),
        ("isolation_forest", "Isolation Forest"),
        ("random_forest", "Random Forest"),
    ]
    rows = []
    for key, label in sorted(labels, key=lambda kv: -int(signal_counts.get(kv[0], 0) or 0)):
        count = int(signal_counts.get(key, 0) or 0)
        pct = min(100.0, count / total * 100)
        rows.append(
            f'<div class="factor"><div class="factor-row"><span>{label}</span>'
            f'<span class="val">{count:,} flagged · {pct:.1f}%</span></div>'
            f'<div class="bar"><i style="width:{max(pct, 2 if count else 0):.1f}%"></i></div></div>'
        )

    st.markdown(
        f"""
<div class="ai-panel">
  <div>
    <div class="ai-head"><span class="spark">✦</span><span class="ttl">AI Insight</span>
      <span class="ai-badge {badge_cls}">{badge}</span></div>
    <div class="ai-title">{title}</div>
    <div class="ai-body">{body}</div>
  </div>
  <div>
    <div class="ai-sub">Top contributing signals</div>
    {''.join(rows)}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )



def render_transaction_detection(df, labelled_df=None):
    """Run the hybrid engine and render an explainable transaction review dashboard."""
    st.subheader("Hybrid financial leakage detection")
    st.caption(
        "Combines deterministic business rules, IQR outlier checks, Isolation Forest and "
        "Random Forest pattern learning from the same uploaded dataset. "
        "Flags are review signals, not proof of fraud or confirmed loss."
    )

    try:
        # ------------------------------------------
        # EXISTING DETECTION ENGINE
        # ------------------------------------------
        results, metadata = detect_leakage(df)

        # ------------------------------------------
        # RANDOM FOREST INTEGRATION
        # ------------------------------------------
        results, rf_status = add_random_forest_results(
            results,
            labelled_df
        )

        metadata = dict(metadata or {})
        metadata["random_forest"] = rf_status

        signal_counts = dict(metadata.get("signal_counts", {}))
        signal_counts["random_forest"] = int(results["rf_flag"].fillna(False).astype(bool).sum())
        metadata["signal_counts"] = signal_counts

        # ------------------------------------------
        # EXISTING SUMMARY
        # ------------------------------------------
        summary = detection_summary(results)

    except Exception as error:
        st.error(f"Transaction detection could not run: {error}")
        st.info(
            "Check that the uploaded table contains transaction fields "
            "such as quantity, unit_price and total_amount."
        )
        return

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Transactions analysed", f"{summary['transactions']:,}")
    k2.metric("Records for review", f"{summary['flagged']:,}")
    k3.metric("Critical findings", f"{summary.get('critical', 0):,}")
    k4.metric("Estimated potential exposure", money(summary.get('potential_exposure', 0)))

    render_ai_insight(summary, metadata.get("signal_counts", {}))

    # --------------------------------------------------
    # RANDOM FOREST STATUS
    # --------------------------------------------------
    st.divider()
    st.markdown("#### Random Forest — automatic pattern learning")

    if rf_status.get("status") in {"trained", "weakly_supervised"}:
        rf_col1, rf_col2, rf_col3 = st.columns(3)
        rf_col1.metric("Training records", f"{rf_status.get('training_rows', 0):,}")
        rf_col2.metric("Provisional anomaly examples", f"{rf_status.get('leakage_rows', 0):,}")
        rf_col3.metric("Baseline examples", f"{rf_status.get('legitimate_rows', 0):,}")
        st.success(
            "Random Forest is active. It learned provisional patterns from this uploaded dataset and the existing detection signals."
        )
        st.caption(
            "This is a model-generated anomaly score based on provisional labels from the rules, IQR and Isolation Forest. It is not a validated probability of fraud. Review flagged records before taking action."
        )
    else:
        st.info(rf_status.get(
            "message",
            "Automatic Random Forest pattern learning needs enough clear examples from the other detection signals. Existing detection results remain available."
        ))

    st.caption(
        f"Average prioritisation score: {summary.get('mean_risk_score', 0):.1f}/100. "
        "Potential exposure is an estimate from concrete rule discrepancies only; "
        "it is not an audited loss figure."
    )

    st.divider()
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("#### Risk distribution")
        risk_order = ["Critical", "High", "Moderate", "Low"]
        risk_data = pd.DataFrame({
            "Risk level": risk_order,
            "Records": [summary.get(level.lower(), 0) for level in risk_order],
        })
        fig = px.bar(
            risk_data,
            x="Risk level",
            y="Records",
            color="Risk level",
            color_discrete_map={"Critical": "#C75C72", "High": "#3D52A0", "Moderate": "#C58B3B", "Low": "#4F927B"},
            category_orders={"Risk level": risk_order},
            title="Transaction review priority",
        )
        fig.update_layout(
            template="plotly_white", font=dict(family="Inter, sans-serif", color="#8697C4"), title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"), xaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), yaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        selected_score_band = None
        if "risk_score" in results.columns:
            score_values = pd.to_numeric(results["risk_score"], errors="coerce").dropna().clip(0, 100)
            if not score_values.empty:
                score_bins = [0, 20, 40, 60, 80, 101]
                score_labels = ["0–19", "20–39", "40–59", "60–79", "80–100"]
                score_plot = pd.DataFrame({"_score": score_values})
                score_plot["Score band"] = pd.cut(
                    score_plot["_score"],
                    bins=score_bins,
                    labels=score_labels,
                    right=False,
                    include_lowest=True,
                )
                score_counts = (
                    score_plot.groupby("Score band", observed=False)
                    .size()
                    .reindex(score_labels, fill_value=0)
                    .rename("Transactions")
                    .reset_index()
                )
                score_fig = px.bar(
                    score_counts,
                    x="Score band",
                    y="Transactions",
                    title="Risk score distribution — click a band to filter the queue",
                    color_discrete_sequence=["#7091E6"],
                    category_orders={"Score band": score_labels},
                )
                score_fig.update_traces(
                    marker_line_color="#3D52A0",
                    marker_line_width=1,
                    hovertemplate="Score band: %{x}<br>Transactions: %{y}<extra></extra>",
                )
                score_fig.update_layout(
                    template="plotly_white",
                    font=dict(family="Inter, sans-serif", color="#26324A"),
                    title_font=dict(family="Space Grotesk, sans-serif", color="#202A40"),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    xaxis=dict(title="Prioritisation score (0–100)", gridcolor="#E3E7F0"),
                    yaxis=dict(title="Transactions", gridcolor="#E3E7F0"),
                    margin=dict(l=15, r=15, t=65, b=15),
                    clickmode="event+select",
                )
                score_event = st.plotly_chart(
                    score_fig,
                    use_container_width=True,
                    key="interactive_risk_score_bands",
                    on_select="rerun",
                    selection_mode="points",
                )
                selected_points = []
                try:
                    selected_points = score_event.selection.points
                except (AttributeError, TypeError):
                    try:
                        selected_points = score_event.get("selection", {}).get("points", [])
                    except AttributeError:
                        selected_points = []
                if selected_points:
                    selected_score_band = selected_points[-1].get("x")
                    if selected_score_band not in score_labels:
                        selected_score_band = None
                if selected_score_band:
                    st.info(
                        f"Chart selection active: score band {selected_score_band}. "
                        "The transaction review queue below will be filtered to this range."
                    )
                else:
                    st.caption("Click any score band to filter the transaction review queue below.")

    with right:
        st.markdown("#### Detection signals")
        signal_counts = metadata.get("signal_counts", {})
        signal_data = pd.DataFrame([
            {"Method": "Business rules", "Records": signal_counts.get("rule_based", 0)},
            {"Method": "IQR statistics", "Records": signal_counts.get("iqr", 0)},
            {"Method": "Isolation Forest", "Records": signal_counts.get("isolation_forest", 0)},
            {"Method": "Random Forest", "Records": signal_counts.get("random_forest", 0)},
        ])
        fig = px.bar(
            signal_data,
            x="Records",
            y="Method",
            orientation="h",
            title="Records flagged by each method",
        )
        fig.update_layout(
            template="plotly_white", font=dict(family="Inter, sans-serif", color="#8697C4"), title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"), xaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), yaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Counts can overlap because one transaction may be flagged by multiple methods.")

    # --------------------------------------------------
    # TRANSACTION SPEND & BEHAVIOUR ANALYTICS
    # --------------------------------------------------
    st.divider()
    st.markdown("#### Transaction patterns")
    st.caption(
        "Explore recorded transaction values and purchasing behaviour. "
        "These charts describe the uploaded data; they do not imply that high spend is leakage."
    )

    chart_df = results.copy()
    if "total_amount" in chart_df.columns:
        chart_df["_chart_amount"] = pd.to_numeric(chart_df["total_amount"], errors="coerce")
    else:
        chart_df["_chart_amount"] = np.nan

    if "date" in chart_df.columns:
        chart_df["_chart_date"] = pd.to_datetime(chart_df["date"], errors="coerce", dayfirst=True)
    else:
        chart_df["_chart_date"] = pd.NaT

    spend_left, spend_right = st.columns(2)

    with spend_left:
        if chart_df["_chart_date"].notna().any() and chart_df["_chart_amount"].notna().any():
            monthly = (
                chart_df.dropna(subset=["_chart_date", "_chart_amount"])
                .assign(Month=lambda x: x["_chart_date"].dt.to_period("M").dt.to_timestamp())
                .groupby("Month", as_index=False)["_chart_amount"].sum()
            )
            monthly = monthly.rename(columns={"_chart_amount": "Recorded transaction value"})
            trend_fig = px.line(
                monthly,
                x="Month",
                y="Recorded transaction value",
                markers=True,
                title="Transaction value over time",
            )
            trend_fig.update_traces(line=dict(color="#3D52A0", width=3), marker=dict(size=7))
            trend_fig.update_layout(
                template="plotly_white",
                font=dict(family="Inter, sans-serif", color="#26324A"),
                title_font=dict(family="Space Grotesk, sans-serif", color="#202A40"),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(gridcolor="#E3E7F0", title="Month"),
                yaxis=dict(gridcolor="#E3E7F0", title="Recorded value"),
                margin=dict(l=15, r=15, t=55, b=15),
            )
            st.plotly_chart(trend_fig, use_container_width=True)
        else:
            st.info("A transaction timeline will appear when valid date and total_amount fields are available.")

    with spend_right:
        vendor_col = next((c for c in ["vendor_name", "vendor_id"] if c in chart_df.columns), None)
        if vendor_col and chart_df["_chart_amount"].notna().any():
            vendor_spend = (
                chart_df.dropna(subset=["_chart_amount"])
                .groupby(vendor_col, dropna=False)["_chart_amount"]
                .sum()
                .nlargest(10)
                .sort_values()
                .reset_index()
            )
            vendor_spend.columns = ["Vendor", "Recorded transaction value"]
            vendor_fig = px.bar(
                vendor_spend,
                x="Recorded transaction value",
                y="Vendor",
                orientation="h",
                title="Top 10 vendors by recorded value",
                color_discrete_sequence=["#7091E6"],
            )
            vendor_fig.update_layout(
                template="plotly_white",
                font=dict(family="Inter, sans-serif", color="#26324A"),
                title_font=dict(family="Space Grotesk, sans-serif", color="#202A40"),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(gridcolor="#E3E7F0", title="Recorded value"),
                yaxis=dict(gridcolor="#E3E7F0", title=""),
                margin=dict(l=15, r=15, t=55, b=15),
            )
            st.plotly_chart(vendor_fig, use_container_width=True)
        else:
            st.info("Vendor spending comparison will appear when vendor and total_amount fields are available.")

    # Product-level spending and transaction behaviour.
    product_col = next((c for c in ["product_name", "product_id"] if c in chart_df.columns), None)
    if product_col and chart_df["_chart_amount"].notna().any():
        product_spend = (
            chart_df.dropna(subset=["_chart_amount"])
            .groupby(product_col, dropna=False)["_chart_amount"]
            .sum()
            .nlargest(10)
            .sort_values()
            .reset_index()
        )
        product_spend.columns = ["Product", "Recorded transaction value"]
        product_fig = px.bar(
            product_spend,
            x="Recorded transaction value",
            y="Product",
            orientation="h",
            title="Top 10 products by recorded value",
            color_discrete_sequence=["#8697C4"],
        )
        product_fig.update_layout(
            template="plotly_white",
            font=dict(family="Inter, sans-serif", color="#26324A"),
            title_font=dict(family="Space Grotesk, sans-serif", color="#202A40"),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(gridcolor="#E3E7F0", title="Recorded value"),
            yaxis=dict(gridcolor="#E3E7F0", title=""),
            margin=dict(l=15, r=15, t=55, b=15),
        )
        st.plotly_chart(product_fig, use_container_width=True)

    if {"quantity", "unit_price"}.issubset(chart_df.columns):
        scatter_df = chart_df.copy()
        scatter_df["quantity"] = pd.to_numeric(scatter_df["quantity"], errors="coerce")
        scatter_df["unit_price"] = pd.to_numeric(scatter_df["unit_price"], errors="coerce")
        scatter_df = scatter_df.dropna(subset=["quantity", "unit_price"])
        if not scatter_df.empty:
            hover_cols = [c for c in ["transaction_id", "vendor_name", "product_name", "risk_level"] if c in scatter_df.columns]
            scatter_fig = px.scatter(
                scatter_df,
                x="quantity",
                y="unit_price",
                color="risk_level" if "risk_level" in scatter_df.columns else None,
                hover_data=hover_cols,
                title="Quantity versus unit price",
                color_discrete_map={
                    "Critical": "#C75C72",
                    "High": "#3D52A0",
                    "Moderate": "#C58B3B",
                    "Low": "#4F927B",
                },
                opacity=0.72,
            )
            scatter_fig.update_layout(
                template="plotly_white",
                font=dict(family="Inter, sans-serif", color="#26324A"),
                title_font=dict(family="Space Grotesk, sans-serif", color="#202A40"),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(gridcolor="#E3E7F0"),
                yaxis=dict(gridcolor="#E3E7F0"),
                margin=dict(l=15, r=15, t=55, b=15),
            )
            st.plotly_chart(scatter_fig, use_container_width=True)
            st.caption("Use this view to explore purchasing patterns. Unusual points require context and review.")


    model_status = metadata.get("model_status", "unknown")
    if model_status == "trained":
        st.success(f"Isolation Forest trained. {metadata.get('model_message', '')}")
    else:
        st.info(f"Isolation Forest was skipped. {metadata.get('model_message', '')}")

    st.divider()
    st.markdown("#### Transaction review queue")
    base_flagged = pd.to_numeric(results["risk_score"], errors="coerce").ge(30)
    rf_flagged = results.get("rf_flag", pd.Series(False, index=results.index)).fillna(False).astype(bool)
    flagged = results.loc[base_flagged | rf_flagged].copy()
    if flagged.empty:
        st.success("No transactions reached the current review threshold.")
    else:
        risk_counts = flagged["risk_level"].value_counts()
        risk_filter_options = ["All risk levels"] + [
            f"{level} ({int(risk_counts.get(level, 0))})"
            for level in ["Critical", "High", "Moderate"]
        ]
        selected_risk_option = st.radio(
            "Focus investigation queue",
            options=risk_filter_options,
            horizontal=True,
            key="transaction_risk_category_focus",
            label_visibility="visible",
        )
        if selected_risk_option == "All risk levels":
            filtered = flagged.copy()
        else:
            selected_risk_level = selected_risk_option.split(" (", 1)[0]
            filtered = flagged[flagged["risk_level"].eq(selected_risk_level)].copy()

        # A selected bar in the risk-score chart narrows this same queue.
        if selected_score_band and not filtered.empty:
            band_limits = {
                "0–19": (0, 20),
                "20–39": (20, 40),
                "40–59": (40, 60),
                "60–79": (60, 80),
                "80–100": (80, 101),
            }
            band_min, band_max = band_limits[selected_score_band]
            numeric_scores = pd.to_numeric(filtered["risk_score"], errors="coerce")
            filtered = filtered[numeric_scores.ge(band_min) & numeric_scores.lt(band_max)]

        # Optional threshold lets reviewers narrow the queue further without
        # changing the underlying model score or detection decisions.
        if not filtered.empty and "risk_score" in filtered.columns:
            min_score = int(pd.to_numeric(filtered["risk_score"], errors="coerce").fillna(0).min())
            max_score = int(pd.to_numeric(filtered["risk_score"], errors="coerce").fillna(100).max())
            if max_score > min_score:
                score_floor = st.slider(
                    "Minimum prioritisation score",
                    min_value=max(0, min_score),
                    max_value=min(100, max_score),
                    value=max(0, min_score),
                    key="transaction_review_score_floor",
                )
                filtered = filtered[pd.to_numeric(filtered["risk_score"], errors="coerce") >= score_floor]

        st.caption(f"Showing {len(filtered):,} of {len(flagged):,} transactions in the review queue.")
        sort_cols = [c for c in ["hybrid_risk_score", "risk_score", "potential_exposure"] if c in filtered.columns]
        if sort_cols:
            filtered = filtered.sort_values(sort_cols, ascending=False)

        preferred = [
            "transaction_id", "date", "vendor_name", "vendor_id",
            "product_name", "product_id", "quantity", "unit_price",
            "total_amount",
            # Existing detection scores
            "risk_score", "risk_level",
            # Random Forest results
            "RF anomaly score (%)", "rf_probability", "rf_flag", "hybrid_risk_score",
            # Evidence and detection signals
            "evidence", "potential_exposure", "rule_duplicate_id",
            "rule_duplicate_fingerprint", "rule_amount_mismatch",
            "rule_high_product_price", "iqr_flag", "ml_flag",
        ]
        display_cols = [c for c in preferred if c in filtered.columns]
        if not display_cols:
            display_cols = list(filtered.columns)
        if "rf_probability" in filtered.columns:
            filtered["RF anomaly score (%)"] = (
                pd.to_numeric(filtered["rf_probability"], errors="coerce") * 100
            ).round(2)
            st.caption(
                "RF score is a model-generated anomaly score, not a confirmed fraud probability."
            )
            display_cols = [c for c in preferred if c in filtered.columns]

        st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
        st.download_button(
            "Download flagged transaction review queue",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="leakguard_transaction_review_queue.csv",
            mime="text/csv",
            key="download_transaction_review_queue",
        )

        # --------------------------------------------------
        # TRANSACTION INVESTIGATION PANEL
        # --------------------------------------------------
        st.divider()
        st.markdown("#### Investigate a transaction")
        st.caption(
            "Select a flagged record to inspect its product-relative price and quantity, "
            "the detection signals, and the evidence behind its review priority."
        )

        # Use the dataframe's stable row index for selection, not the transaction ID,
        # because duplicate transaction IDs are themselves a detection rule.
        investigation_rows = filtered.copy().reset_index(drop=False).rename(
            columns={"index": "_result_row"}
        )

        def investigation_label(row):
            txn = row.get("transaction_id", f"Row {int(row['_result_row']) + 1}")
            product = row.get("product_name", row.get("product_id", "Product not specified"))
            risk = row.get("risk_level", "Unclassified")
            score = row.get("risk_score", 0)
            return f"{txn}  |  {product}  |  {risk} ({score}/100)"

        selected_row_id = st.selectbox(
            "Choose a flagged transaction",
            investigation_rows["_result_row"].tolist(),
            format_func=lambda row_id: investigation_label(
                investigation_rows.loc[investigation_rows["_result_row"].eq(row_id)].iloc[0]
            ),
            key="transaction_investigation_selection",
        )
        selected = results.loc[selected_row_id]

        # Main transaction context
        detail_a, detail_b, detail_c, detail_d = st.columns(4)
        detail_a.metric("Risk score", f"{int(selected.get('risk_score', 0))}/100")
        detail_b.metric("Risk level", str(selected.get("risk_level", "—")))
        detail_c.metric(
            "Unit price",
            money(float(selected["unit_price"])) if pd.notna(selected.get("unit_price")) else "—",
        )
        detail_d.metric(
            "Quantity",
            f"{float(selected['quantity']):,.2f}" if pd.notna(selected.get("quantity")) else "—",
        )

        # Product-relative comparisons
        price_cols = st.columns(2)
        with price_cols[0]:
            st.markdown("**Unit-price comparison**")
            if pd.notna(selected.get("product_median_price")):
                median_price = float(selected["product_median_price"])
                actual_price = float(selected["unit_price"]) if pd.notna(selected.get("unit_price")) else 0.0
                deviation = float(selected.get("price_deviation_pct", 0) or 0)
                st.metric("Product median unit price", money(median_price))
                st.metric("Deviation from product median", f"{deviation:+.1f}%")
                price_comparison = pd.DataFrame({
                    "Measure": ["Selected transaction", "Product median"],
                    "Unit price": [actual_price, median_price],
                })
                price_fig = px.bar(
                    price_comparison,
                    x="Measure",
                    y="Unit price",
                    color="Measure",
                    color_discrete_sequence=["#3D52A0", "#8697C4"],
                    title="Selected price vs product median",
                )
                price_fig.update_layout(
                    template="plotly_white", font=dict(family="Inter, sans-serif", color="#8697C4"), title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"), xaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), yaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF", showlegend=False,
                )
                st.plotly_chart(price_fig, use_container_width=True)
            else:
                st.info("A product-level price baseline is unavailable for this record. Check that product IDs and unit prices are present and that enough peer records exist.")

        with price_cols[1]:
            st.markdown("**Quantity comparison**")
            if pd.notna(selected.get("product_median_quantity")):
                median_qty = float(selected["product_median_quantity"])
                actual_qty = float(selected["quantity"]) if pd.notna(selected.get("quantity")) else 0.0
                deviation_qty = float(selected.get("quantity_deviation_pct", 0) or 0)
                st.metric("Product median quantity", f"{median_qty:,.2f}")
                st.metric("Deviation from product median", f"{deviation_qty:+.1f}%")
                quantity_comparison = pd.DataFrame({
                    "Measure": ["Selected transaction", "Product median"],
                    "Quantity": [actual_qty, median_qty],
                })
                quantity_fig = px.bar(
                    quantity_comparison,
                    x="Measure",
                    y="Quantity",
                    color="Measure",
                    color_discrete_sequence=["#3D52A0", "#8697C4"],
                    title="Selected quantity vs product median",
                )
                quantity_fig.update_layout(
                    template="plotly_white", font=dict(family="Inter, sans-serif", color="#8697C4"), title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"), xaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), yaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF", showlegend=False,
                )
                st.plotly_chart(quantity_fig, use_container_width=True)
            else:
                st.info("A product-level quantity baseline is unavailable for this record. Check that product IDs and quantities are present and that enough peer records exist.")

        # Explain each active signal in plain language.
        st.markdown("**Why was this transaction flagged?**")
        signal_explanations = [
            ("rule_duplicate_id", "Duplicate transaction ID", "The transaction ID appears on more than one row."),
            ("rule_duplicate_fingerprint", "Matching transaction fingerprint", "The business fields match another transaction record."),
            ("rule_amount_mismatch", "Amount reconciliation mismatch", "Quantity × unit price does not reconcile with the recorded total amount."),
            ("rule_high_product_price", "High product-relative unit price", "The unit price exceeds the configured threshold above the median for this product."),
            ("iqr_price_flag", "Product-relative price IQR signal", "The price deviation is outside the statistical IQR range."),
            ("iqr_quantity_flag", "Product-relative quantity IQR signal", "The quantity deviation is outside the statistical IQR range."),
            ("ml_flag", "Isolation Forest signal", "The combination of product-relative price and quantity features was unusual compared with the dataset."),
            ("rf_flag", "Random Forest pattern match", "The model found a pattern similar to records provisionally flagged by the existing rules and anomaly detectors. This is a review signal, not confirmation of leakage."),
        ]
        active_signals = [item for item in signal_explanations if bool(selected.get(item[0], False))]
        if active_signals:
            for _, title, explanation in active_signals:
                st.markdown(f"- **{title}:** {explanation}")
        else:
            st.info("This record entered the review queue through the combined prioritisation score, but no individual hard signal is marked. Review its component scores below.")

        score_cols = st.columns(4)
        score_cols[0].metric("Business-rule score", f"{float(selected.get('rule_score', 0)):.0f}")
        score_cols[1].metric("IQR score", f"{float(selected.get('iqr_score', 0)):.0f}")
        score_cols[2].metric("Isolation Forest score", f"{float(selected.get('ml_anomaly_score', 0)):.0f}")
        rf_probability = pd.to_numeric(pd.Series([selected.get("rf_probability", np.nan)]), errors="coerce").iloc[0]
        score_cols[3].metric(
            "RF anomaly score",
            f"{float(rf_probability) * 100:.1f}/100" if pd.notna(rf_probability) else "Unavailable"
        )

        if str(selected.get("evidence", "")).strip():
            st.info(str(selected["evidence"]))
        else:
            st.caption("No textual evidence was generated for this record.")

        with st.expander("View complete transaction record"):
            detail_record = selected.drop(labels=["original_row_index"], errors="ignore")
            st.dataframe(
                detail_record.to_frame(name="Value"),
                use_container_width=True,
            )

    with st.expander("How the risk score works"):
        st.write(metadata.get("score_semantics", "Scores are prioritisation signals."))
        st.write(
            "The engine combines business-rule severity, IQR outlier signals, "
            "Isolation Forest anomaly ranking and (when trained) Random Forest predictions. "
            "The hybrid score is a prioritisation score, not a calibrated probability. "
            "Duplicate IDs, duplicate transaction "
            "fingerprints and arithmetic mismatches receive a minimum critical-priority "
            "score so that an ML result cannot cancel a clear rule-based discrepancy."
        )
        if metadata.get("model_features"):
            st.write("Isolation Forest features:", ", ".join(metadata["model_features"]))

    # --------------------------------------------------
    # VENDOR INTELLIGENCE
    # --------------------------------------------------
    st.divider()
    with st.expander("Vendor Intelligence — rank and investigate suppliers", expanded=False):
        render_vendor_intelligence(df)

    # --------------------------------------------------
    # INVENTORY RECONCILIATION + CROSS-MODULE CONTEXT
    # --------------------------------------------------
    st.divider()
    with st.expander("Inventory reconciliation", expanded=False):
        inventory_required = {
            "opening_stock", "received_quantity", "sold_quantity", "closing_stock"
        }
        if inventory_required.issubset(df.columns):
            try:
                inventory_results, inventory_summary = reconcile_inventory(df)
                inventory_results = add_transaction_context(
                    inventory_results,
                    transactions=df,
                    detection_results=results,
                )

                inv_a, inv_b, inv_c, inv_d = st.columns(4)
                inv_a.metric("Products checked", f"{inventory_summary['products']:,}")
                inv_b.metric("Products for review", f"{inventory_summary['flagged_products']:,}")
                inv_c.metric("Stock mismatches", f"{inventory_summary['stock_mismatches']:,}")
                inv_d.metric("Receiving shortfalls", f"{inventory_summary['receiving_shortfalls']:,}")

                st.dataframe(
                    inventory_results.sort_values("risk_score", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )

                if "linked_transaction_count" in inventory_results.columns:
                    st.markdown("**Cross-module product activity**")
                    context_cols = [
                        col for col in [
                            "product_id", "product_name", "linked_transaction_count",
                            "linked_transaction_value", "linked_flagged_transactions",
                            "risk_level", "evidence"
                        ] if col in inventory_results.columns
                    ]
                    st.dataframe(
                        inventory_results[context_cols].sort_values(
                            "linked_flagged_transactions" if "linked_flagged_transactions" in context_cols else "linked_transaction_count",
                            ascending=False,
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.download_button(
                    "Download inventory reconciliation report",
                    inventory_results.to_csv(index=False).encode("utf-8-sig"),
                    file_name="leakguard_inventory_reconciliation.csv",
                    mime="text/csv",
                    key="download_inventory_reconciliation",
                )
                st.caption(inventory_summary["score_semantics"])
            except Exception as error:
                st.error(f"Inventory reconciliation could not run: {error}")
        else:
            st.info(
                "Inventory checks appear automatically when this uploaded dataset includes "
                "opening_stock, received_quantity, sold_quantity and closing_stock columns."
            )


def render_fdi_intelligence(df):
    """Render country-level FDI intelligence from the reconstructed FDI dataset."""
    st.markdown("### FDI INTELLIGENCE")
    st.caption(
        "Country-wise FDI equity inflows from the supplied reconstructed report. "
        "These are investment statistics, not transaction-level fraud records."
    )

    year_columns = [c for c in df.columns if re.fullmatch(r"(?:19|20)\d{2}(?:\.0)?", str(c).strip())]
    country_col = next((c for c in ("country_name", "country", "name") if c in df.columns), None)
    if country_col and len(year_columns) >= 3:
        keep = [country_col] + (["country_code"] if "country_code" in df.columns else []) + year_columns
        long_fdi = df[keep].melt(id_vars=[c for c in keep if c not in year_columns], value_vars=year_columns, var_name="year", value_name="net_inflows_usd")
        long_fdi["year"] = pd.to_numeric(long_fdi["year"].astype(str).str.replace(".0", "", regex=False), errors="coerce")
        long_fdi["net_inflows_usd"] = pd.to_numeric(long_fdi["net_inflows_usd"], errors="coerce")
        long_fdi = long_fdi.dropna(subset=["year", "net_inflows_usd"]).rename(columns={country_col: "country"})
        if long_fdi.empty:
            st.warning("No usable country/year FDI values were found.")
            st.dataframe(df, use_container_width=True, hide_index=True)
            return
        latest_year = int(long_fdi["year"].max())
        latest = long_fdi[long_fdi["year"] == latest_year].sort_values("net_inflows_usd", ascending=False)
        top = latest.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Countries / economies", f"{long_fdi['country'].nunique():,}")
        m2.metric("Latest available year", str(latest_year))
        m3.metric("Largest reported inflow", str(top["country"]))
        m4.metric("Largest inflow (USD)", f"${float(top['net_inflows_usd']):,.0f}")
        st.caption("This is country-level FDI macroeconomic data, not transaction-level activity; a financial leakage risk score is not applicable.")
        left, right = st.columns([1.35, 1])
        with left:
            chart_latest = latest.head(12).sort_values("net_inflows_usd")
            fig = px.bar(chart_latest, x="net_inflows_usd", y="country", orientation="h", title=f"Top reported inflows — {latest_year}", labels={"net_inflows_usd": "Net inflows (current US$)", "country": "Economy"})
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            trend = long_fdi.groupby("year", as_index=False)["net_inflows_usd"].sum()
            fig = px.line(trend, x="year", y="net_inflows_usd", markers=True, title="Sum of reported economies by year", labels={"net_inflows_usd": "Net inflows (current US$)", "year": "Year"})
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        with st.expander("View extracted country/year data"):
            st.dataframe(long_fdi, use_container_width=True, hide_index=True)
        st.download_button("Download FDI analysis data", data=long_fdi.to_csv(index=False).encode("utf-8-sig"), file_name="leakguard_fdi_timeseries.csv", mime="text/csv", key="download_fdi_timeseries")
        return

    required = {"name", "cumulative_usd_million"}
    if not required.issubset(df.columns):
        st.error(
            "This FDI table is missing required columns: "
            + ", ".join(sorted(required - set(df.columns)))
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    fdi = df.copy()
    fdi["name"] = fdi["name"].astype(str).str.strip()
    fdi["cumulative_usd_million"] = pd.to_numeric(
        fdi["cumulative_usd_million"], errors="coerce"
    )
    if "share_percent" in fdi.columns:
        fdi["share_percent"] = pd.to_numeric(fdi["share_percent"], errors="coerce")
    fdi = fdi.dropna(subset=["name", "cumulative_usd_million"])
    fdi = fdi.sort_values("cumulative_usd_million", ascending=False)

    if fdi.empty:
        st.warning("No usable country-level FDI values were found.")
        return

    total_fdi = float(fdi["cumulative_usd_million"].sum())
    country_count = int(fdi["name"].nunique())
    top_country = fdi.iloc[0]["name"]
    top_value = float(fdi.iloc[0]["cumulative_usd_million"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Countries listed", f"{country_count:,}")
    k2.metric("Sum of listed cumulative FDI", f"${total_fdi:,.0f}M")
    k3.metric("Top investing country", str(top_country))
    k4.metric("Top country inflow", f"${top_value:,.0f}M")

    st.caption(
        "The cumulative total is the sum of the countries present in this uploaded table; "
        "it should not be interpreted as a complete national total unless the source table is complete."
    )

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Cumulative FDI by country")
        chart_df = fdi.head(10).sort_values("cumulative_usd_million")
        fig = px.bar(
            chart_df,
            x="cumulative_usd_million",
            y="name",
            orientation="h",
            color_discrete_sequence=["#3D52A0"],
            labels={
                "cumulative_usd_million": "Cumulative FDI (USD million)",
                "name": "Country"
            },
            title="Top countries by cumulative FDI"
        )
        fig.update_traces(marker_color="#3D52A0")
        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", color="#8697C4"),
            title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"),
            xaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"),
            yaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"),
            margin=dict(l=10, r=15, t=45, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("#### Share of listed FDI")
        if "share_percent" in fdi.columns and fdi["share_percent"].notna().any():
            share_df = fdi.dropna(subset=["share_percent"]).nlargest(8, "share_percent")
            fig = px.pie(
                share_df,
                names="name",
                values="share_percent",
                hole=0.62,
                title="Country-wise share"
            )
            fig.update_traces(
                marker=dict(
                    colors=["#3D52A0", "#3D52A0", "#8697C4", "#7091E6",
                            "#8697C4", "#F7F8FC", "#ADBBDA", "#C58B3B"]
                ),
                textposition="inside",
                textinfo="percent"
            )
            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color="#8697C4"),
                title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"),
                margin=dict(l=10, r=10, t=45, b=10),
                legend_title_text=""
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Chart shows the largest listed shares; smaller entries may be omitted.")
        else:
            st.info("Share percentage is not available in this table.")

    with st.expander("View reconstructed country-level FDI data", expanded=True):
        st.dataframe(fdi, use_container_width=True, hide_index=True)

    st.download_button(
        "Download FDI intelligence report",
        data=fdi.to_csv(index=False).encode("utf-8-sig"),
        file_name="leakguard_fdi_country_intelligence.csv",
        mime="text/csv",
        key="download_fdi_intelligence"
    )


def render_overview(df, dataset_type):
    report = analyze_dataframe(df)

    if "error" in report:
        st.warning(report["error"])
        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Columns", f"{len(df.columns):,}")
    c3.metric("Missing values", f"{df.isna().sum().sum():,}")
    c4.metric("Duplicate rows", f"{df.duplicated().sum():,}")

    st.divider()

    st.subheader("Key findings")

    findings = report.get("insights", [])

    if findings:
        for finding in findings[:5]:
            st.write("•", finding)
    else:
        st.info("No major patterns identified.")

    st.divider()

    numeric_columns = report.get("numeric", [])

    if numeric_columns:
        st.subheader("Numerical analysis")

        selected = st.selectbox(
            "Choose a metric",
            numeric_columns,
            key="overview_numeric"
        )

        left, right = st.columns([1.5, 1])

        with left:
            fig = px.histogram(
                df,
                x=selected,
                marginal="box",
                title=f"Distribution of {selected}"
            )
            fig.update_layout(
                template="plotly_white", font=dict(family="Inter, sans-serif", color="#8697C4"), title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"), xaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), yaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF"
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            stats = report.get("statistics", {}).get(selected)

            if stats:
                st.markdown("#### Statistical summary")
                st.dataframe(
                    pd.DataFrame(
                        stats.items(),
                        columns=["Measure", "Value"]
                    ),
                    hide_index=True,
                    use_container_width=True
                )

    if report.get("correlations") is not None:
        st.subheader("Relationships between variables")

        fig = px.imshow(
            report["correlations"],
            text_auto=".2f",
            aspect="auto",
            title="Correlation heatmap"
        )

        fig.update_layout(
            template="plotly_white", font=dict(family="Inter, sans-serif", color="#8697C4"), title_font=dict(family="Space Grotesk, sans-serif", color="#222A3A"), xaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"), yaxis=dict(gridcolor="#E3E7F0", zerolinecolor="#DCE2F0"),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF"
        )

        st.plotly_chart(fig, use_container_width=True)

    if report.get("outliers"):
        st.subheader("Potential statistical outliers")

        outlier_df = pd.DataFrame(report["outliers"]).T
        outlier_df.index.name = "Column"

        st.dataframe(outlier_df, use_container_width=True)

    # --------------------------------------------------
    # DATA QUALITY & CATEGORY OVERVIEW
    # --------------------------------------------------
    st.divider()
    st.subheader("Data quality and category overview")

    quality_col, category_col = st.columns(2)

    with quality_col:
        missing_by_column = df.isna().sum().sort_values(ascending=False)
        missing_by_column = missing_by_column[missing_by_column > 0].head(12)
        if not missing_by_column.empty:
            missing_plot = missing_by_column.rename_axis("Field").reset_index(name="Missing values")
            missing_fig = px.bar(
                missing_plot.sort_values("Missing values"),
                x="Missing values",
                y="Field",
                orientation="h",
                title="Fields with missing values",
                color_discrete_sequence=["#C58B3B"],
            )
            missing_fig.update_layout(
                template="plotly_white",
                font=dict(family="Inter, sans-serif", color="#26324A"),
                title_font=dict(family="Space Grotesk, sans-serif", color="#202A40"),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(gridcolor="#E3E7F0"),
                yaxis=dict(gridcolor="#E3E7F0"),
                margin=dict(l=15, r=15, t=55, b=15),
            )
            st.plotly_chart(missing_fig, use_container_width=True)
        else:
            st.success("No missing values were found in the uploaded dataset.")

    with category_col:
        categorical_columns = [
            c for c in df.select_dtypes(include=["object", "category", "bool"]).columns
            if 1 < df[c].nunique(dropna=True) <= max(30, min(200, len(df) // 2))
        ]
        if categorical_columns:
            category_field = st.selectbox(
                "Choose a category field",
                categorical_columns,
                key="overview_category_field",
            )
            category_counts = (
                df[category_field].fillna("Missing").astype(str)
                .value_counts()
                .head(10)
                .sort_values()
                .reset_index()
            )
            category_counts.columns = ["Category", "Records"]
            category_fig = px.bar(
                category_counts,
                x="Records",
                y="Category",
                orientation="h",
                title=f"Most common {category_field} values",
                color_discrete_sequence=["#7091E6"],
            )
            category_fig.update_layout(
                template="plotly_white",
                font=dict(family="Inter, sans-serif", color="#26324A"),
                title_font=dict(family="Space Grotesk, sans-serif", color="#202A40"),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(gridcolor="#E3E7F0"),
                yaxis=dict(gridcolor="#E3E7F0"),
                margin=dict(l=15, r=15, t=55, b=15),
            )
            st.plotly_chart(category_fig, use_container_width=True)
        else:
            st.info("A category chart will appear when the dataset contains suitable categorical fields.")



def render_suspicious_patterns(df, dataset_type):
    st.subheader("Suspicious patterns to review")
    st.write(
        "These are records that look unusual or incomplete. "
        "They are worth checking, but they are not automatically errors or fraud."
    )

    findings = []

    # Missing information: one clear summary row per affected column
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        if missing_count:
            findings.append({
                "Pattern": "Missing information",
                "Where": col,
                "Value": f"{missing_count} blank cells",
                "Why it was flagged": "Some records are missing information in this column."
            })

    # Exact repeated rows
    duplicate_mask = df.duplicated(keep=False)
    duplicate_rows = df.index[duplicate_mask].tolist()

    if duplicate_rows:
        findings.append({
            "Pattern": "Repeated records",
            "Where": "Whole row",
            "Value": f"{len(duplicate_rows)} rows",
            "Why it was flagged": "These rows exactly match another row. Check whether they were entered twice."
        })

    # Unusually high or low numeric values, using the IQR rule
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        values = df[col].dropna()

        if len(values) < 8 or values.nunique() < 2:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        spread = q3 - q1

        if spread == 0:
            continue

        lower_limit = q1 - 1.5 * spread
        upper_limit = q3 + 1.5 * spread

        outliers = df[(df[col] < lower_limit) | (df[col] > upper_limit)]

        for row_index, value in outliers[col].items():
            findings.append({
                "Pattern": "Unusual value",
                "Where": f"{col} — row {row_index + 2}",
                "Value": value,
                "Why it was flagged": "This number is far from the other values in this column. Check whether it is correct or reflects a real event."
            })

    if findings:
        result_df = pd.DataFrame(findings)

        # Avoid overwhelming the screen with a huge table
        st.dataframe(
            result_df.head(100),
            use_container_width=True,
            hide_index=True
        )

        if len(result_df) > 100:
            st.caption("Showing the first 100 findings. Download the data to review the rest.")
    else:
        st.success("No missing values, exact repeated rows, or unusual numeric values were found by these checks.")

    st.caption(
        "Note: columns named 'unnamed' need proper headers before LeakGuard can explain "
        "what their values represent. The app keeps those names visible rather than guessing."
    )


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-top">
        <div class="section-label"><span class="pulse"></span>FINANCIAL INTELLIGENCE COMMAND CENTRE</div>
        <div class="chip-row">
            <span class="chip chip-green">● AI ENGINE ONLINE</span>
            <span class="chip chip-orange">HYBRID DETECTION</span>
            <span class="chip">RULES · IQR · ISOLATION · RF</span>
        </div>
    </div>
    <h1>LEAKGUARD AI <span class="accent"></span> </h1>
    <p>
        Monitor financial activity, detect potential leakage,
        investigate anomalies and turn business data into actionable intelligence.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SINGLE UPLOAD
# --------------------------------------------------

st.markdown("### DATA INGESTION")
st.caption("Upload one dataset to analyse.")

uploaded_file = st.file_uploader(
    "Choose your dataset",
    type=SUPPORTED_TYPES,
    accept_multiple_files=False,
    key="main_upload",
    help="Supported formats: CSV, XLSX, PDF, DOCX and JSON."
)


if not uploaded_file:
    st.info("Upload one dataset to get started.")

    st.markdown("#### What LeakGuard can analyse")

    a, b = st.columns(2)

    with a:
        st.markdown("**Data Intelligence**")
        st.write(
            "• Statistical summaries\n"
            "• Missing data and duplicates\n"
            "• Outlier detection\n"
            "• Correlations and trends\n"
            "• Category comparisons"
        )

    with b:
        st.markdown("**Financial Leakage Intelligence**")
        st.write(
            "• Possible duplicate payments\n"
            "• Unusual supplier pricing\n"
            "• Transaction review flags\n"
            "• Vendor-level patterns\n"
            "• Investigation reports"
        )

    st.stop()


# --------------------------------------------------
# FILE EXTRACTION
# --------------------------------------------------

try:
    with st.spinner("Extracting and preparing your data..."):
        extraction = extract_uploaded_file(uploaded_file)

except Exception as error:
    st.error(f"Unable to process this file: {error}")
    st.stop()


st.success(f"Successfully processed: {uploaded_file.name}")

for message in extraction.get("messages", []):
    st.caption(message)

if extraction.get("text"):
    with st.expander("View extracted text"):
        st.text(extraction["text"][:12000])

tables = extraction.get("tables", [])

if not tables:
    st.warning(
        "No structured tables were extracted. "
        "If this is a scanned PDF, OCR support is not enabled yet."
    )
    st.stop()


# --------------------------------------------------
# DATASET SELECTION
# --------------------------------------------------

table_names = [
    item.get("name", f"Table {i + 1}")
    for i, item in enumerate(tables)
]

if len(tables) > 1:
    preferred_indices = [i for i, name in enumerate(table_names) if not any(x in name.lower() for x in ("metadata", "readme", "notes"))]
    default_table = preferred_indices[0] if preferred_indices else 0
    selected_table = st.selectbox(
        "Select a sheet or table to analyse",
        range(len(tables)),
        index=default_table,
        format_func=lambda i: table_names[i]
    )
else:
    selected_table = 0

df = prepare_dataframe(tables[selected_table]["data"])

if df.empty:
    st.warning("The selected table contains no usable data.")
    st.stop()
# Random Forest uses this same upload. If ground-truth labels exist, it uses them;
# otherwise the engine builds conservative provisional labels from detector consensus.
label_columns = {"leakage_label", "is_leakage", "confirmed_leakage", "label"}
labelled_df = df.copy() if label_columns.intersection(df.columns) else None

# --------------------------------------------------
# CLASSIFICATION
# --------------------------------------------------

detected_type = detect_dataset_type(df)

st.divider()

left, right = st.columns([1, 2])

with left:
    st.markdown("**Automatically detected dataset**")
    st.info(detected_type)

with right:
    analysis_mode = st.selectbox(
        "Choose analysis mode",
        [
            "Automatic",
            "Data Intelligence",
            "Financial Leakage Intelligence",
            "FDI Intelligence"
        ],
        help="Automatic selects a suitable analysis based on the columns."
    )

if analysis_mode == "Automatic":
    if detected_type == "Financial Transactions":
        active_mode = "Financial Leakage Intelligence"
    elif detected_type == "FDI Dataset":
        active_mode = "FDI Intelligence"
    else:
        active_mode = "Data Intelligence"
else:
    active_mode = analysis_mode


# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------

st.divider()

st.subheader("Dataset preview")

p1, p2, p3 = st.columns(3)
p1.metric("Rows", f"{len(df):,}")
p2.metric("Columns", f"{len(df.columns):,}")
p3.metric("File format", extraction["file_type"].upper())

with st.expander("View uploaded data", expanded=True):
    st.dataframe(df.head(100), use_container_width=True)


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

st.divider()

if active_mode == "Financial Leakage Intelligence":
    render_transaction_detection(df, labelled_df)

elif active_mode == "FDI Intelligence":
    render_fdi_intelligence(df)

else:
    st.subheader("Data Intelligence")
    render_overview(df, active_mode)
    st.divider()
    render_suspicious_patterns(df, active_mode)


# --------------------------------------------------
# DOWNLOAD CLEANED DATA
# --------------------------------------------------

st.divider()

st.subheader("Export")

st.download_button(
    "Download cleaned dataset",
    df.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"{Path(uploaded_file.name).stem}_cleaned.csv",
    mime="text/csv"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "LEAKGUARD AI  •  Data Intelligence & Financial Leakage Detection  "
    "•  Findings require human verification."
)