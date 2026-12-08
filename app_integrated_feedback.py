import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from vendor_engine import render_vendor_intelligence

from file_processor import extract_uploaded_file
from analysis_engine import analyze_dataframe
from detection_engine_v2 import detect_leakage, detection_summary
from inventory_engine import reconcile_inventory, add_transaction_context
from data_quality_engine import profile_dataset
from investigation_feedback import (
    LABELS, make_dataset_id, make_case_id, save_feedback,
    load_feedback, load_labeled_examples,
)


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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
 --lg-bg:#EDE8F5;
 --lg-card:#FFFFFF;
 --lg-raised:#F7F8FC;
 --lg-border:#DCE2F0;
 --lg-indigo:#3D52A0;
 --lg-periwinkle:#7091E6;
 --lg-lavender:#8697C4;
 --lg-bluegrey:#ADBBDA;
 --lg-text:#222A3A;
 --lg-muted:#596783;
 --lg-critical:#C75C72;
 --lg-warning:#C58B3B;
 --lg-safe:#4F927B;
}

html,body,[class*="css"] {
 font-family:'Inter',sans-serif;
 color:var(--lg-text);
 color-scheme:light;
}
h1,h2,h3,h4,[data-testid="stMetricValue"] {
 font-family:'Space Grotesk',sans-serif!important;
}
.stApp {
 background:
  radial-gradient(ellipse at 8% 0%,rgba(112,145,230,.14),transparent 34%),
  radial-gradient(ellipse at 92% 12%,rgba(134,151,196,.14),transparent 32%),
  linear-gradient(180deg,#F7F6FB 0%,#EDE8F5 100%);
 color:var(--lg-text);
}
[data-testid="stHeader"] {background:rgba(247,246,251,.94);}
[data-testid="stSidebar"] {
 background:linear-gradient(180deg,#E5EAF8 0%,#F1EEF8 100%);
 border-right:1px solid #D7DEEF;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {color:#465477!important;}
.block-container {padding-top:1.35rem;padding-bottom:3rem;max-width:1600px;}

.hero {
 position:relative;
 overflow:hidden;
 background:linear-gradient(115deg,#FFFFFF 0%,#F4F5FC 56%,#DCE5FA 100%);
 border:1px solid #D9E0F0;
 border-radius:20px;
 padding:28px 32px;
 margin-bottom:22px;
 box-shadow:0 12px 35px rgba(61,82,160,.08);
}
.hero:after {
 content:"";
 position:absolute;
 width:240px;height:240px;right:-70px;top:-120px;
 border:1px solid rgba(61,82,160,.18);border-radius:50%;
 box-shadow:0 0 0 22px rgba(112,145,230,.055),0 0 0 46px rgba(134,151,196,.035);
 pointer-events:none;
}
.hero .section-label,.section-label {
 color:#5268A8;font-size:.72rem;font-weight:800;
 letter-spacing:1.8px;text-transform:uppercase;
}
.hero h1 {
 color:#222A3A;font-family:'Space Grotesk',sans-serif;
 font-size:2.25rem;font-weight:700;letter-spacing:-1.2px;margin:0 0 6px;
}
.hero p {color:#596783;margin:0;font-size:.96rem;max-width:760px;line-height:1.6;}
h1,h2,h3,h4 {color:#222A3A;letter-spacing:-.35px;}
h2,h3 {font-family:'Space Grotesk',sans-serif!important;}
p,label,[data-testid="stCaptionContainer"] {color:#596783;}
.stApp [data-testid="stCaptionContainer"] p,
.stApp .stMarkdown p,
.stApp label,
.stApp [data-testid="stWidgetLabel"] p {color:#4F5B73!important;opacity:1!important;}

div[data-testid="stMetric"] {
 background:linear-gradient(145deg,#FFFFFF,#F8F9FD);
 border:1px solid #DCE2F0;
 padding:16px 18px;border-radius:14px;
 box-shadow:0 5px 18px rgba(61,82,160,.055);
}
div[data-testid="stMetricLabel"] {color:#596783;font-size:.78rem;font-weight:700;}
div[data-testid="stMetricValue"] {color:#3D52A0;font-weight:700;}
div[data-testid="stMetricDelta"] {color:#4F927B;}

.upload-panel {background:#FFFFFF;border:1px solid #DCE2F0;padding:22px;border-radius:14px;}
div[data-testid="stFileUploader"] {
 background:#FFFFFF;border:1px dashed #AAB7D8;border-radius:12px;padding:13px;
}
[data-testid="stFileUploaderDropzone"] {
 background:#FFFFFF!important;border:1px dashed #AAB7D8!important;border-radius:12px!important;
}
[data-testid="stFileUploaderDropzone"] * {color:#465477!important;}
[data-testid="stFileUploaderDropzone"] button {
 background:#3D52A0!important;color:#FFFFFF!important;border:1px solid #3D52A0!important;
 border-radius:9px!important;font-weight:700!important;
}
[data-testid="stFileUploaderDropzone"] button * {color:#FFFFFF!important;fill:#FFFFFF!important;}

.stTabs [data-baseweb="tab-list"] {
 gap:12px;background:#E5EAF8;border:1px solid #D8E0F2;
 border-radius:12px;padding:5px;
}
.stTabs [data-baseweb="tab"] {color:#52617F;font-weight:600;}
.stTabs [aria-selected="true"] {
 color:#FFFFFF!important;background:#3D52A0!important;border-radius:8px;
}
.stButton>button,.stDownloadButton>button {
 background:#3D52A0;color:#FFFFFF;border:1px solid #3D52A0;
 border-radius:9px;font-weight:700;transition:all 160ms ease;
}
.stButton>button:hover,.stDownloadButton>button:hover {
 background:#30458E;color:#FFFFFF;border-color:#30458E;
 box-shadow:0 5px 14px rgba(61,82,160,.18);
}
.stButton>button:disabled {background:#AAB7D8;color:#FFFFFF;border-color:#AAB7D8;}

div[data-baseweb="select"]>div,
div[data-baseweb="input"]>div,
div[data-baseweb="textarea"]>div {
 background:#FFFFFF!important;border:1px solid #C9D3E8!important;border-radius:9px;
}
div[data-baseweb="select"] *,
div[data-baseweb="input"] *,
div[data-baseweb="textarea"] * {color:#26324A!important;}
[data-baseweb="popover"],[data-baseweb="menu"],[role="listbox"] {
 background:#FFFFFF!important;color:#26324A!important;
}
[role="option"] {background:#FFFFFF!important;color:#26324A!important;}
[role="option"]:hover,[aria-selected="true"][role="option"] {
 background:#E5EAF8!important;color:#263B78!important;
}

.stAlert {background:#FFFFFF;border-radius:10px;border:1px solid #DCE2F0;}
[data-testid="stDataFrame"] {
 background:#FFFFFF!important;color-scheme:light!important;
 border:1px solid #DCE2F0;border-radius:10px;overflow:hidden;
 --gdg-bg-cell:#FFFFFF;
 --gdg-bg-cell-medium:#F7F8FC;
 --gdg-bg-header:#E5EAF8;
 --gdg-bg-header-hover:#DCE4F7;
 --gdg-text-dark:#222A3A;
 --gdg-text-medium:#4F5B73;
 --gdg-text-light:#66718A;
 --gdg-border-color:#DCE2F0;
 --gdg-accent-color:#3D52A0;
}
[data-testid="stExpander"] {background:rgba(255,255,255,.86);border:1px solid #DCE2F0;border-radius:11px;}
hr {border-color:#DCE2F0;}
footer {visibility:hidden;}

/* =========================================================
   ACCESSIBILITY / CONTRAST OVERRIDES
   Visual-only rules. No application behaviour is modified.
   ========================================================= */

/* Global default text on the light canvas */
.stApp,
.stApp div,
.stApp span,
.stApp li,
.stApp p,
.stApp label,
.stApp small,
.stApp summary {
    color: #26324A;
}

/* Headings and markdown content */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,
.stApp [data-testid="stMarkdownContainer"] h4,
.stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stMarkdownContainer"] b {
    color: #202A40 !important;
    opacity: 1 !important;
}
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stCaptionContainer"] p,
.stApp .stCaption,
.stApp small,
.stApp label,
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] span {
    color: #46536D !important;
    opacity: 1 !important;
}

/* Sidebar is also light: enforce dark readable copy */
.stApp [data-testid="stSidebar"],
.stApp [data-testid="stSidebar"] * {
    color: #26324A !important;
}
.stApp [data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
.stApp [data-testid="stSidebar"] small {
    color: #52617B !important;
}

/* Inputs: text, placeholders, selected values, icons */
.stApp input,
.stApp textarea,
.stApp [role="combobox"],
.stApp [data-baseweb="select"] *,
.stApp [data-baseweb="input"] *,
.stApp [data-baseweb="textarea"] *,
.stApp [data-testid="stNumberInput"] *,
.stApp [data-testid="stDateInput"] *,
.stApp [data-testid="stTimeInput"] * {
    color: #202A40 !important;
    -webkit-text-fill-color: #202A40 !important;
    opacity: 1 !important;
}
.stApp input::placeholder,
.stApp textarea::placeholder,
.stApp [data-baseweb="select"] input::placeholder {
    color: #69758C !important;
    -webkit-text-fill-color: #69758C !important;
    opacity: 1 !important;
}
.stApp [data-baseweb="select"] svg,
.stApp [data-baseweb="input"] svg {
    fill: #3D52A0 !important;
    color: #3D52A0 !important;
}

/* Dropdown menus rendered in a portal */
[data-baseweb="popover"],
[data-baseweb="popover"] *,
[data-baseweb="menu"],
[data-baseweb="menu"] *,
[role="listbox"],
[role="listbox"] *,
[role="option"] {
    color: #202A40 !important;
    -webkit-text-fill-color: #202A40 !important;
    opacity: 1 !important;
}
[role="option"]:hover,
[aria-selected="true"][role="option"] {
    background: #E5EAF8 !important;
    color: #263B78 !important;
}

/* Buttons: white text only on saturated indigo backgrounds */
.stApp .stButton button,
.stApp .stDownloadButton button,
.stApp [data-testid="stFileUploaderDropzone"] button,
.stApp button[kind="primary"] {
    background: #344A91 !important;
    border-color: #344A91 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}
.stApp .stButton button *,
.stApp .stDownloadButton button *,
.stApp [data-testid="stFileUploaderDropzone"] button *,
.stApp button[kind="primary"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    fill: #FFFFFF !important;
}
.stApp .stButton button:disabled,
.stApp .stDownloadButton button:disabled {
    background: #6679B2 !important;
    border-color: #6679B2 !important;
    color: #FFFFFF !important;
}

/* Metrics: dark labels and strong indigo values on white cards */
.stApp [data-testid="stMetric"],
.stApp [data-testid="stMetric"] * {
    color: #26324A !important;
}
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricLabel"] * {
    color: #52617B !important;
    opacity: 1 !important;
}
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricValue"] * {
    color: #344A91 !important;
    opacity: 1 !important;
}
.stApp [data-testid="stMetricDelta"] * {
    color: #286B56 !important;
}

/* Alerts, status boxes and notification content */
.stApp [data-testid="stAlert"],
.stApp [data-testid="stAlert"] *,
.stApp [data-testid="stNotification"],
.stApp [data-testid="stNotification"] * {
    color: #26324A !important;
    opacity: 1 !important;
}
.stApp [data-testid="stAlert"] a {
    color: #344A91 !important;
    text-decoration: underline;
}

/* Expanders and their collapsed/expanded labels */
.stApp [data-testid="stExpander"],
.stApp [data-testid="stExpander"] *,
.stApp details,
.stApp details summary {
    color: #26324A !important;
    opacity: 1 !important;
}
.stApp [data-testid="stExpander"] svg,
.stApp details summary svg {
    fill: #344A91 !important;
    color: #344A91 !important;
}

/* Tabs: dark inactive text, white active text on indigo */
.stApp [data-baseweb="tab"] {
    color: #46536D !important;
    opacity: 1 !important;
}
.stApp [data-baseweb="tab"][aria-selected="true"] {
    background: #344A91 !important;
    color: #FFFFFF !important;
}
.stApp [data-baseweb="tab"][aria-selected="true"] * {
    color: #FFFFFF !important;
}

/* Dataframes: enforce the light grid's own text and surface tokens */
.stApp [data-testid="stDataFrame"] {
    color-scheme: light !important;
    --gdg-bg-cell: #FFFFFF !important;
    --gdg-bg-cell-medium: #F7F8FC !important;
    --gdg-bg-header: #E5EAF8 !important;
    --gdg-bg-header-hover: #DCE4F7 !important;
    --gdg-bg-bubble: #EEF1FA !important;
    --gdg-text-dark: #202A40 !important;
    --gdg-text-medium: #34415A !important;
    --gdg-text-light: #52617B !important;
    --gdg-text-header: #263B78 !important;
    --gdg-border-color: #D5DDED !important;
    --gdg-accent-color: #344A91 !important;
    --gdg-link-color: #344A91 !important;
}
.stApp table,
.stApp thead,
.stApp tbody,
.stApp tr,
.stApp th,
.stApp td {
    background-color: #FFFFFF;
    color: #26324A !important;
    border-color: #D5DDED !important;
}
.stApp th {
    background: #E5EAF8 !important;
    color: #263B78 !important;
    font-weight: 700 !important;
}

/* Plotly SVG/canvas labels and toolbar */
.stApp .js-plotly-plot,
.stApp .js-plotly-plot text,
.stApp .js-plotly-plot .xtick text,
.stApp .js-plotly-plot .ytick text,
.stApp .js-plotly-plot .legend text,
.stApp .js-plotly-plot .gtitle,
.stApp .js-plotly-plot .annotation-text {
    color: #26324A !important;
    fill: #26324A !important;
}
.stApp .modebar {background: rgba(255,255,255,.96) !important;}
.stApp .modebar-btn path {fill: #46536D !important;}
.stApp .modebar-btn:hover path {fill: #344A91 !important;}

/* File uploader: readable help text, filename and drag/drop copy */
.stApp [data-testid="stFileUploader"] *,
.stApp [data-testid="stFileUploaderDropzone"] * {
    color: #46536D !important;
}
.stApp [data-testid="stFileUploaderDropzone"] button,
.stApp [data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Links and keyboard focus */
.stApp a {color: #344A91 !important;}
.stApp a:hover {color: #263B78 !important;}
.stApp :focus-visible {
    outline: 2px solid #344A91 !important;
    outline-offset: 2px !important;
}


/* ---------- Final component-level contrast fixes ---------- */

/* Streamlit info/status panels intentionally use a dark navy surface:
   therefore all text and icons inside them must be light. */
.stApp [data-testid="stAlert"],
.stApp [data-testid="stAlert"] > div,
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span,
.stApp [data-testid="stAlert"] div,
.stApp [data-testid="stAlert"] svg {
    background-color: #202D42 !important;
    color: #F7F9FF !important;
    -webkit-text-fill-color: #F7F9FF !important;
    fill: #F7F9FF !important;
    opacity: 1 !important;
}
.stApp [data-testid="stAlert"] a {
    color: #B9CBFF !important;
    -webkit-text-fill-color: #B9CBFF !important;
}

/* Dataset classification and analysis-mode controls use light surfaces. */
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div > div {
    background: #FFFFFF !important;
    border-color: #AAB7D1 !important;
    color: #202A40 !important;
}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] *,
.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] * {
    color: #202A40 !important;
    -webkit-text-fill-color: #202A40 !important;
    opacity: 1 !important;
}
.stApp [data-testid="stSelectbox"] svg,
.stApp [data-testid="stMultiSelect"] svg {
    fill: #344A91 !important;
    color: #344A91 !important;
}

/* Expander headers and bodies: white surface, dark readable text. */
.stApp [data-testid="stExpander"] details,
.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary:hover,
.stApp [data-testid="stExpander"] > details > div {
    background: #FFFFFF !important;
    color: #202A40 !important;
    -webkit-text-fill-color: #202A40 !important;
}
.stApp [data-testid="stExpander"] summary *,
.stApp [data-testid="stExpander"] summary p,
.stApp [data-testid="stExpander"] summary span {
    color: #202A40 !important;
    -webkit-text-fill-color: #202A40 !important;
    opacity: 1 !important;
}

/* Dataframe's canvas renderer reads these theme tokens from its host.
   This keeps the grid light with dark body text and a pale indigo header. */
.stApp [data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    color-scheme: light !important;
    --gdg-bg-cell: #FFFFFF;
    --gdg-bg-cell-medium: #F7F8FC;
    --gdg-bg-cell-light: #FFFFFF;
    --gdg-bg-header: #E5EAF8;
    --gdg-bg-header-hover: #DCE4F7;
    --gdg-bg-header-hasFocus: #DCE4F7;
    --gdg-bg-header-hasFocus-hover: #DCE4F7;
    --gdg-text-dark: #202A40;
    --gdg-text-medium: #34415A;
    --gdg-text-light: #52617B;
    --gdg-text-header: #263B78;
    --gdg-border-color: #D5DDED;
    --gdg-accent-color: #344A91;
    --gdg-link-color: #344A91;
    --gdg-header-font-style: 600 13px Inter, sans-serif;
    --gdg-font-style: 13px Inter, sans-serif;
}
.stApp [data-testid="stDataFrame"] canvas {
    color-scheme: light !important;
}

/* Ensure labels above controls remain dark on the pale page. */
.stApp [data-testid="stSelectbox"] label,
.stApp [data-testid="stMultiSelect"] label,
.stApp [data-testid="stRadio"] label,
.stApp [data-testid="stCheckbox"] label {
    color: #26324A !important;
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)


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

    return df


def detect_dataset_type(df):
    columns = set(df.columns)

    transaction_signals = {
        "transaction_id",
        "vendor_id",
        "vendor_name",
        "supplier_id",
        "supplier_name",
        "invoice_id",
        "invoice_number",
        "unit_price",
        "total_amount",
        "quantity"
    }

    inventory_signals = {
        "opening_stock",
        "purchased_quantity",
        "received_quantity",
        "sold_quantity",
        "closing_stock"
    }

    transaction_score = len(columns & transaction_signals)
    inventory_score = len(columns & inventory_signals)

    fdi_signals = {
        "rank", "name", "cumulative_usd_million",
        "cumulative_inr_crore", "share_percent"
    }
    fdi_score = len(columns & fdi_signals)

    if transaction_score >= 4 and {
        "quantity", "unit_price", "total_amount"
    }.issubset(columns):
        return "Financial Transactions"

    if inventory_score >= 3:
        return "Inventory Data"

    if {"name", "cumulative_usd_million"}.issubset(columns) and fdi_score >= 3:
        return "FDI Dataset"

    return "General Dataset"


def money(value):
    return f"₹{value:,.2f}"



def render_transaction_detection(df):
    """Run the hybrid engine and render an explainable transaction review dashboard."""
    st.subheader("Hybrid financial leakage detection")
    st.caption(
        "Combines deterministic business rules, IQR outlier checks and Isolation Forest. "
        "Flags are review signals, not proof of fraud or confirmed loss."
    )

    try:
        results, metadata = detect_leakage(df)
        summary = detection_summary(results)
    except Exception as error:
        st.error(f"Transaction detection could not run: {error}")
        st.info(
            "Check that the uploaded table contains transaction fields such as "
            "quantity, unit_price and total_amount."
        )
        return

    # Stable source-dataset identity links reviewer decisions to this upload.
    feedback_dataset_id = make_dataset_id(df)

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Transactions analysed", f"{summary['transactions']:,}")
    k2.metric("Records for review", f"{summary['flagged']:,}")
    k3.metric("Critical findings", f"{summary.get('critical', 0):,}")
    k4.metric("Estimated potential exposure", money(summary.get('potential_exposure', 0)))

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
        st.plotly_chart(fig, width="stretch")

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
                    width="stretch",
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
        st.plotly_chart(fig, width="stretch")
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
            st.plotly_chart(trend_fig, width="stretch")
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
            st.plotly_chart(vendor_fig, width="stretch")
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
        st.plotly_chart(product_fig, width="stretch")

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
            st.plotly_chart(scatter_fig, width="stretch")
            st.caption("Use this view to explore purchasing patterns. Unusual points require context and review.")


    model_status = metadata.get("model_status", "unknown")
    if model_status == "trained":
        st.success(f"Isolation Forest trained. {metadata.get('model_message', '')}")
    else:
        st.info(f"Isolation Forest was skipped. {metadata.get('model_message', '')}")

    st.divider()
    st.markdown("#### Transaction review queue")
    flagged = results.loc[results["risk_score"] >= 30].copy()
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
        sort_cols = [c for c in ["risk_score", "potential_exposure"] if c in filtered.columns]
        if sort_cols:
            filtered = filtered.sort_values(sort_cols, ascending=False)

        preferred = [
            "transaction_id", "date", "vendor_name", "vendor_id",
            "product_name", "product_id", "quantity", "unit_price",
            "total_amount", "risk_score", "risk_level", "evidence",
            "potential_exposure", "rule_duplicate_id",
            "rule_duplicate_fingerprint", "rule_amount_mismatch",
            "rule_high_product_price", "iqr_flag", "ml_flag",
        ]
        display_cols = [c for c in preferred if c in filtered.columns]
        if not display_cols:
            display_cols = list(filtered.columns)
        st.dataframe(filtered[display_cols], width="stretch", hide_index=True)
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
        selected = results.iloc[int(selected_row_id)]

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
                st.plotly_chart(price_fig, width="stretch")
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
                st.plotly_chart(quantity_fig, width="stretch")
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
        ]
        active_signals = [item for item in signal_explanations if bool(selected.get(item[0], False))]
        if active_signals:
            for _, title, explanation in active_signals:
                st.markdown(f"- **{title}:** {explanation}")
        else:
            st.info("This record entered the review queue through the combined prioritisation score, but no individual hard signal is marked. Review its component scores below.")

        score_cols = st.columns(3)
        score_cols[0].metric("Business-rule score", f"{float(selected.get('rule_score', 0)):.0f}")
        score_cols[1].metric("IQR score", f"{float(selected.get('iqr_score', 0)):.0f}")
        score_cols[2].metric("Isolation Forest score", f"{float(selected.get('ml_anomaly_score', 0)):.0f}")

        if str(selected.get("evidence", "")).strip():
            st.info(str(selected["evidence"]))
        else:
            st.caption("No textual evidence was generated for this record.")

        with st.expander("View complete transaction record"):
            detail_record = selected.drop(labels=["original_row_index"], errors="ignore")
            st.dataframe(
                detail_record.to_frame(name="Value"),
                width="stretch",
            )

        # --------------------------------------------------
        # INVESTIGATOR FEEDBACK + VERIFIED LABEL CAPTURE
        # --------------------------------------------------
        st.divider()
        st.markdown("#### Record investigation outcome")
        st.caption(
            "Save a human-reviewed outcome for this exact source row. These decisions "
            "are stored locally and can later become supervised training examples. "
            "Model flags are never converted into labels automatically."
        )
        source_row_index = selected.get("original_row_index", selected_row_id)
        case_id = make_case_id(feedback_dataset_id, source_row_index)
        existing_feedback = load_feedback()
        existing_case = (
            existing_feedback[existing_feedback["case_id"].eq(case_id)]
            if not existing_feedback.empty else existing_feedback
        )
        if not existing_case.empty:
            previous = existing_case.iloc[0]
            st.info(
                f"Previously reviewed as **{previous['label_name']}** by "
                f"**{previous['reviewer']}** on {previous['reviewed_at']}. "
                "Submitting a new outcome will update this case's review record."
            )

        with st.form("investigator_feedback_form", clear_on_submit=True):
            outcome = st.selectbox(
                "Investigation outcome",
                options=list(LABELS.keys()),
                help="Only confirmed leakage and legitimate transactions are exported as training labels.",
            )
            reviewer_name = st.text_input("Reviewer name / ID")
            investigation_notes = st.text_area(
                "Investigation notes (optional)",
                placeholder="For example: matched against invoice, purchase order and goods receipt note.",
            )
            feedback_submitted = st.form_submit_button("Save investigation outcome", type="primary")

        if feedback_submitted:
            if not reviewer_name.strip():
                st.error("Enter a reviewer name or ID before saving the outcome.")
            else:
                try:
                    save_feedback(
                        dataset_id=feedback_dataset_id,
                        source_row_index=source_row_index,
                        transaction=selected.to_dict(),
                        label_name=outcome,
                        reviewer=reviewer_name,
                        notes=investigation_notes,
                    )
                    st.success("Investigation outcome saved to the local feedback database.")
                    st.rerun()
                except Exception as feedback_error:
                    st.error(f"Could not save investigator feedback: {feedback_error}")

        labeled_examples = load_labeled_examples()
        feedback_log = load_feedback()
        fb1, fb2, fb3 = st.columns(3)
        fb1.metric("Saved review decisions", f"{len(feedback_log):,}")
        fb2.metric("Verified training labels", f"{len(labeled_examples):,}")
        fb3.metric(
            "Pending investigation",
            f"{int((feedback_log['leakage_label'] == -1).sum()) if not feedback_log.empty else 0:,}",
        )
        if not labeled_examples.empty:
            st.download_button(
                "Export verified labelled training data (CSV)",
                data=labeled_examples.to_csv(index=False).encode("utf-8-sig"),
                file_name="leakguard_verified_training_labels.csv",
                mime="text/csv",
                key="download_verified_feedback_labels",
            )
            with st.expander("Preview verified training labels"):
                st.dataframe(labeled_examples, width="stretch", hide_index=True)
        else:
            st.info(
                "No verified training labels yet. Pending investigations are intentionally "
                "excluded until an investigator confirms an outcome."
            )
        if not feedback_log.empty:
            with st.expander("Investigator review history"):
                st.dataframe(
                    feedback_log[["transaction_id", "label_name", "reviewer", "reviewed_at", "notes"]],
                    width="stretch", hide_index=True,
                )

    with st.expander("How the risk score works"):
        st.write(metadata.get("score_semantics", "Scores are prioritisation signals."))
        st.write(
            "The engine combines business-rule severity, IQR outlier signals and "
            "Isolation Forest anomaly ranking. Duplicate IDs, duplicate transaction "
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
    st.markdown("#### Inventory reconciliation")
    st.caption(
        "Optionally upload a stock register to compare expected and recorded closing stock, "
        "identify receiving shortfalls, and link inventory findings to transaction activity."
    )
    inventory_file = st.file_uploader(
        "Upload supporting inventory data (CSV or XLSX)",
        type=["csv", "xlsx"],
        key="supporting_inventory_upload",
    )

    if inventory_file is not None:
        try:
            if inventory_file.name.lower().endswith(".csv"):
                inventory_df = pd.read_csv(inventory_file)
            else:
                inventory_df = pd.read_excel(inventory_file)

            inventory_results, inventory_summary = reconcile_inventory(inventory_df)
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
                width="stretch",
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
                    width="stretch",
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
            st.info(
                "Required columns: opening_stock, received_quantity, sold_quantity, "
                "and closing_stock. Purchased quantity and wastage are optional."
            )


def render_fdi_intelligence(df):
    """Render country-level FDI intelligence from the reconstructed FDI dataset."""
    st.markdown("### FDI INTELLIGENCE")
    st.caption(
        "Country-wise FDI equity inflows from the supplied reconstructed report. "
        "These are investment statistics, not transaction-level fraud records."
    )

    required = {"name", "cumulative_usd_million"}
    if not required.issubset(df.columns):
        st.error(
            "This FDI table is missing required columns: "
            + ", ".join(sorted(required - set(df.columns)))
        )
        st.dataframe(df, width="stretch", hide_index=True)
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
        st.plotly_chart(fig, width="stretch")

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
            st.plotly_chart(fig, width="stretch")
            st.caption("Chart shows the largest listed shares; smaller entries may be omitted.")
        else:
            st.info("Share percentage is not available in this table.")

    with st.expander("View reconstructed country-level FDI data", expanded=True):
        st.dataframe(fdi, width="stretch", hide_index=True)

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
            st.plotly_chart(fig, width="stretch")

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
                    width="stretch"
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

        st.plotly_chart(fig, width="stretch")

    if report.get("outliers"):
        st.subheader("Potential statistical outliers")

        outlier_df = pd.DataFrame(report["outliers"]).T
        outlier_df.index.name = "Column"

        st.dataframe(outlier_df, width="stretch")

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
            st.plotly_chart(missing_fig, width="stretch")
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
            st.plotly_chart(category_fig, width="stretch")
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
            width="stretch",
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
    <div class="section-label">FINANCIAL INTELLIGENCE COMMAND CENTRE</div>
    <h1>LEAKGUARD AI <span style="color:#3D52A0;">//</span> SYSTEM OVERVIEW</h1>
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
st.caption(
    "Import transaction, vendor, inventory or supporting business data. "
    "Supported formats: CSV, Excel workbook (XLSX), and PDF."
)

uploaded_file = st.file_uploader(
    "Choose a file",
    type=["csv", "xlsx", "pdf"],
    accept_multiple_files=False,
    key="main_upload"
)


if not uploaded_file:
    st.info(
        "Your workspace is ready. Upload a CSV, XLSX or PDF "
        "to start analysing."
    )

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
    with st.expander("View extracted PDF text"):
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
    selected_table = st.selectbox(
        "Select a sheet or table to analyse",
        range(len(tables)),
        format_func=lambda i: table_names[i]
    )
else:
    selected_table = 0

df = prepare_dataframe(tables[selected_table]["data"])

if df.empty:
    st.warning("The selected table contains no usable data.")
    st.stop()


# --------------------------------------------------
# CLASSIFICATION
# --------------------------------------------------

detected_type = detect_dataset_type(df)

# --------------------------------------------------
# DATA QUALITY & REAL-WORLD READINESS (READ-ONLY)
# --------------------------------------------------

quality_report = profile_dataset(df, dataset_type=detected_type)

with st.expander("Data quality & real-world readiness", expanded=True):
    st.caption(
        "A read-only diagnostic of the uploaded data. It does not alter records, "
        "change detection rules or represent model accuracy."
    )

    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Quality indicator", f"{quality_report['quality_score']:.1f}/100")
    q2.metric("Issues found", f"{quality_report['issue_count']:,}")
    q3.metric("Missing cells", f"{quality_report['missing_cells']:,}")
    q4.metric("Parse failures", f"{quality_report['parse_failure_cells']:,}")
    q5.metric("Exact duplicate rows", f"{quality_report['exact_duplicate_rows']:,}")

    st.caption(
        f"Readiness assessment: **{quality_report['grade']}** · "
        f"{quality_report['rows']:,} rows · {quality_report['columns']:,} columns. "
        "The quality indicator is a transparent heuristic, not a validated accuracy score."
    )

    if quality_report["issues"].empty:
        st.success("No issues were detected by the current structural checks.")
    else:
        st.markdown("**Findings requiring review**")
        st.dataframe(
            quality_report["issues"],
            width="stretch",
            hide_index=True,
        )

    with st.expander("Field-level data profile"):
        field_profile = pd.DataFrame(quality_report["columns_detail"])
        if not field_profile.empty:
            st.dataframe(field_profile, width="stretch", hide_index=True)

    with st.expander("Suggested canonical field mapping"):
        mapping_df = pd.DataFrame(
            [
                {"Uploaded column": original, "Recognised field": canonical}
                for original, canonical in quality_report["canonical_columns"].items()
            ]
        )
        st.dataframe(mapping_df, width="stretch", hide_index=True)

    for recommendation in quality_report["recommendations"]:
        st.info(recommendation)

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
    st.dataframe(df.head(100), width="stretch")


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

st.divider()

if active_mode == "Financial Leakage Intelligence":
    render_transaction_detection(df)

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