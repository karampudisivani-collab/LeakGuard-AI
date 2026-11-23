import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from vendor_engine import render_vendor_intelligence

from file_processor import extract_uploaded_file
from analysis_engine import analyze_dataframe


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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #0b1120;
        color: #e5eaf3;
    }

    [data-testid="stSidebar"] {
        background: #101a2c;
        border-right: 1px solid #24334b;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    .hero {
        background: linear-gradient(120deg, #172642, #111a30);
        border: 1px solid #2b4268;
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: #f4f7ff;
        font-size: 2.2rem;
        margin-bottom: 5px;
    }

    .hero p {
        color: #a9bad5;
        margin: 0;
        font-size: 1rem;
    }

    .section-label {
        color: #91a9ce;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    div[data-testid="stMetric"] {
        background: #131f33;
        border: 1px solid #263954;
        padding: 17px;
        border-radius: 13px;
    }

    div[data-testid="stMetricLabel"] {
        color: #9eb0ca;
    }

    div[data-testid="stMetricValue"] {
        color: #f1f5ff;
    }

    .upload-panel {
        background: #111d31;
        border: 1px solid #2b4268;
        padding: 22px;
        border-radius: 16px;
    }

    div[data-testid="stFileUploader"] {
        background: #111d31;
        border: 1px dashed #45618c;
        border-radius: 12px;
        padding: 15px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 18px;
        border-bottom: 1px solid #263954;
    }

    .stTabs [data-baseweb="tab"] {
        color: #9eb0ca;
    }

    .stTabs [aria-selected="true"] {
        color: #8eb8ff !important;
    }

    .stAlert {
        border-radius: 12px;
    }

    h1, h2, h3 {
        color: #f1f5ff;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #263954;
        border-radius: 10px;
    }

    footer {
        visibility: hidden;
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

    if transaction_score >= 4 and {
        "quantity", "unit_price", "total_amount"
    }.issubset(columns):
        return "Financial Transactions"

    if inventory_score >= 3:
        return "Inventory Data"

    return "General Dataset"


def money(value):
    return f"₹{value:,.2f}"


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
                template="plotly_dark",
                paper_bgcolor="#111d31",
                plot_bgcolor="#111d31"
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
            template="plotly_dark",
            paper_bgcolor="#111d31",
            plot_bgcolor="#111d31"
        )

        st.plotly_chart(fig, use_container_width=True)

    if report.get("outliers"):
        st.subheader("Potential statistical outliers")

        outlier_df = pd.DataFrame(report["outliers"]).T
        outlier_df.index.name = "Column"

        st.dataframe(outlier_df, use_container_width=True)


def render_overview(df, dataset_type):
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
    <div class="section-label">INTELLIGENCE PLATFORM</div>
    <h1>🛡️ LeakGuard AI</h1>
    <p>
        Turn raw business data into clear findings.
        Detect unusual patterns, investigate potential leakage,
        and understand your data.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SINGLE UPLOAD
# --------------------------------------------------

st.markdown("### Upload your data")
st.caption(
    "Supported formats: CSV, Excel workbook (XLSX), and PDF. "
    "Upload a file to begin."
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
            "Financial Leakage Intelligence"
        ],
        help="Automatic selects a suitable analysis based on the columns."
    )

if analysis_mode == "Automatic":
    active_mode = (
        "Financial Leakage Intelligence"
        if detected_type == "Financial Transactions"
        else "Data Intelligence"
    )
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
    render_overview(df, active_mode)

else:
    st.subheader("Data Intelligence")
    render_overview(df, active_mode)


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