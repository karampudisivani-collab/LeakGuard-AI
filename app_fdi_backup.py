from analysis_engine import render_analysis
import os
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EXCEL_PATH = "fdi_inflows.xlsx"
PROCESSED_DIR = "fdi_processed"
CLEANED_DIR = "fdi_cleaned"

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():

    # World Bank Excel workbook
    wb = pd.read_excel(
        EXCEL_PATH,
        sheet_name="Data",
        header=3
    )

    wb = wb.dropna(
        subset=["Country Name", "Country Code"]
    )

    year_columns = [
        col for col in wb.columns
        if str(col).replace(".0", "").isdigit()
    ]

    world = wb[
        ["Country Name", "Country Code"] + year_columns
    ].melt(
        id_vars=["Country Name", "Country Code"],
        var_name="Year",
        value_name="FDI"
    )

    world["Year"] = pd.to_numeric(
        world["Year"], errors="coerce"
    )

    world["FDI"] = pd.to_numeric(
        world["FDI"], errors="coerce"
    )

    world = world.dropna(
        subset=["Year", "FDI"]
    )

    world["Year"] = world["Year"].astype(int)

    # Reconstructed PDF datasets
    country = pd.read_csv(
        os.path.join(CLEANED_DIR, "country_fdi_2000_2023.csv")
    )

    sector = pd.read_csv(
        os.path.join(CLEANED_DIR, "sector_fdi_2000_2023.csv")
    )

    state = pd.read_csv(
        os.path.join(CLEANED_DIR, "state_fdi_2000_2023.csv")
    )

    return world, country, sector, state


# --------------------------------------------------
# DOCUMENT UPLOAD AND PROCESSING
# --------------------------------------------------

def process_uploaded_documents(
    excel_file,
    historical_pdf,
    recent_pdf
):

    from fdi_processor import process_pdf
    from fdi_reconstruction import reconstruct_table

    # Save uploaded Excel workbook
    with open(EXCEL_PATH, "wb") as f:
        f.write(excel_file.getvalue())

    # Save uploaded PDFs
    uploads = [
        ("1991_2005", historical_pdf),
        ("2000_2023", recent_pdf)
    ]

    for period, pdf in uploads:

        filename = f"fdi_{period}.pdf"

        with open(filename, "wb") as f:
            f.write(pdf.getvalue())

        # Extract PDF text and tables
        process_pdf(period, filename)

    # Reconstruct recent report tables
    tables = {
        "country": "fdi_2000_2023_page_2_table_1.csv",
        "sector": "fdi_2000_2023_page_3_table_1.csv",
        "state": "fdi_2000_2023_page_4_table_1.csv"
    }

    for category, filename in tables.items():

        path = os.path.join(PROCESSED_DIR, filename)

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Expected extracted table not found: {path}"
            )

        reconstruct_table(filename, category)


# --------------------------------------------------
# MAIN FDI DASHBOARD
# --------------------------------------------------

def render_fdi_tab():

    st.header("🌍 FDI Intelligence")

    st.caption(
        "Foreign Direct Investment monitoring, "
        "financial analysis and anomaly detection."
    )

    # Upload interface
    with st.expander(
        "📂 Upload and Process FDI Documents",
        expanded=False
    ):

        st.write(
            "Upload the World Bank workbook and both "
            "government FDI fact sheets."
        )

        excel_file = st.file_uploader(
            "World Bank FDI Excel workbook",
            type=["xlsx"],
            key="fdi_excel"
        )

        historical_pdf = st.file_uploader(
            "Historical FDI report (1991–2005)",
            type=["pdf"],
            key="fdi_historical"
        )

        recent_pdf = st.file_uploader(
            "FDI report (2000–2023)",
            type=["pdf"],
            key="fdi_recent"
        )

        if st.button(
            "⚙️ Process FDI Documents",
            type="primary"
        ):

            if not all([
                excel_file,
                historical_pdf,
                recent_pdf
            ]):
                st.error(
                    "Please upload all three documents."
                )

            else:

                try:
                    with st.spinner(
                        "Extracting, processing and reconstructing data..."
                    ):

                        process_uploaded_documents(
                            excel_file,
                            historical_pdf,
                            recent_pdf
                        )

                    load_data.clear()

                    st.success(
                        "Documents processed successfully!"
                    )

                    st.rerun()

                except Exception as e:
                    st.error(
                        f"Document processing failed: {e}"
                    )

    st.divider()

    # Load processed data
    try:
        world, country, sector, state = load_data()

    except Exception as e:

        st.warning(
            "FDI analysis data is not available yet. "
            "Upload and process the required documents above."
        )

        st.caption(f"Details: {e}")
        return

    # --------------------------------------------------
    # INDIA FDI OVERVIEW
    # --------------------------------------------------

    india = world[
        world["Country Code"] == "IND"
    ].sort_values("Year").copy()

    if india.empty:
        st.error("India observations were not found.")
        return

    latest = india.iloc[-1]

    previous = (
        india.iloc[-2]
        if len(india) > 1
        else None
    )

    st.subheader("India FDI Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Latest available FDI",
        f"${latest['FDI'] / 1e9:,.2f}B"
    )

    c2.metric(
        "Latest observation",
        int(latest["Year"])
    )

    if previous is not None:

        change = latest["FDI"] - previous["FDI"]

        c3.metric(
            "Year-on-year change",
            f"${change / 1e9:,.2f}B"
        )

    st.divider()

    # --------------------------------------------------
    # INDIA HISTORICAL TREND
    # --------------------------------------------------

    st.subheader("1. India's Historical FDI Trend")

    fig = px.line(
        india,
        x="Year",
        y="FDI",
        markers=True,
        title="Annual Net FDI Inflows — India",
        labels={
            "Year": "Year",
            "FDI": "FDI (Current US$)"
        }
    )

    fig.update_layout(height=420)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # INTERNATIONAL COMPARISON
    # --------------------------------------------------

    st.subheader("2. International FDI Comparison")

    available_years = sorted(
        world["Year"].unique()
    )

    selected_year = st.selectbox(
        "Select year",
        available_years,
        index=len(available_years) - 1
    )

    comparison = world[
        world["Year"] == selected_year
    ].nlargest(15, "FDI")

    fig = px.bar(
        comparison.sort_values("FDI"),
        x="FDI",
        y="Country Name",
        orientation="h",
        title=f"Top 15 Countries by FDI — {selected_year}",
        labels={
            "FDI": "Net FDI inflows (Current US$)",
            "Country Name": "Country"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # COUNTRY ANALYSIS
    # --------------------------------------------------

    st.subheader("3. Country-wise Investment Analysis")

    country = country.sort_values(
        "cumulative_usd_million",
        ascending=False
    )

    fig = px.bar(
        country,
        x="name",
        y="cumulative_usd_million",
        color="share_percent",
        title="Top Investing Countries — April 2000 to December 2023",
        labels={
            "name": "Country",
            "cumulative_usd_million": "Cumulative FDI (USD Million)",
            "share_percent": "Share (%)"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        country,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # SECTOR ANALYSIS
    # --------------------------------------------------

    st.subheader("4. Sector-wise Investment Analysis")

    sector = sector.sort_values(
        "cumulative_usd_million",
        ascending=True
    )

    fig = px.bar(
        sector,
        x="cumulative_usd_million",
        y="name",
        orientation="h",
        color="share_percent",
        title="Leading Investment Sectors",
        labels={
            "name": "Sector",
            "cumulative_usd_million": "Cumulative FDI (USD Million)",
            "share_percent": "Share (%)"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        sector,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # STATE ANALYSIS
    # --------------------------------------------------

    st.subheader("5. State-wise Investment Analysis")

    state = state.sort_values(
        "cumulative_usd_million",
        ascending=True
    )

    fig = px.bar(
        state,
        x="cumulative_usd_million",
        y="name",
        orientation="h",
        color="share_percent",
        title="Leading FDI Recipient States/Regions",
        labels={
            "name": "State/Region",
            "cumulative_usd_million": "Cumulative FDI (USD Million)",
            "share_percent": "Share (%)"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        state,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # ANOMALY DETECTION
    # --------------------------------------------------

    st.subheader("6. FDI Anomaly Detection")

    st.caption(
        "Isolation Forest identifies statistically unusual "
        "annual FDI observations."
    )

    if len(india) >= 10:

        model = IsolationForest(
            contamination=0.08,
            random_state=42
        )

        india["Anomaly"] = (
            model.fit_predict(india[["FDI"]]) == -1
        )

        fig = px.scatter(
            india,
            x="Year",
            y="FDI",
            color="Anomaly",
            color_discrete_map={
                True: "red",
                False: "blue"
            },
            title="Unusual Annual FDI Observations",
            labels={
                "FDI": "FDI (Current US$)",
                "Year": "Year"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        flagged = india[
            india["Anomaly"]
        ][["Year", "FDI"]]

        st.write("Flagged observations")

        st.dataframe(
            flagged,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "Insufficient observations for anomaly detection."
        )

    st.warning(
        "Statistical anomalies are signals for investigation. "
        "They do not establish fraud, illegal activity or financial leakage."
    )

    # --------------------------------------------------
    # DOWNLOADS
    # --------------------------------------------------

    st.subheader("7. Download Processed Data")

    downloads = [
        ("Country FDI", country, "country_fdi.csv"),
        ("Sector FDI", sector, "sector_fdi.csv"),
        ("State FDI", state, "state_fdi.csv"),
        ("India historical FDI", india, "india_fdi_history.csv")
    ]

    columns = st.columns(2)

    for i, (label, dataframe, filename) in enumerate(downloads):

        with columns[i % 2]:

            st.download_button(
                f"⬇️ Download {label}",
                dataframe.to_csv(index=False).encode("utf-8"),
                file_name=filename,
                mime="text/csv"
            )
