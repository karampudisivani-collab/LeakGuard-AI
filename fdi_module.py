
import os
import sys
import subprocess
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

    # Load World Bank Excel workbook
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

    # Load reconstructed PDF datasets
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

def render_fdi_upload():

    st.subheader("📂 Upload FDI Documents")

    st.write(
        "Upload the World Bank Excel workbook and both "
        "government FDI reports. LeakGuard will extract, "
        "clean and prepare the data for analysis."
    )

    excel_file = st.file_uploader(
        "1. World Bank FDI Excel workbook",
        type=["xlsx"],
        key="upload_fdi_excel"
    )

    historical_pdf = st.file_uploader(
        "2. Historical FDI report (1991–2005)",
        type=["pdf"],
        key="upload_fdi_historical"
    )

    recent_pdf = st.file_uploader(
        "3. Recent FDI report (2000–2023)",
        type=["pdf"],
        key="upload_fdi_recent"
    )

    if st.button(
        "🚀 Process Uploaded Documents",
        type="primary",
        use_container_width=True
    ):

        if not all([
            excel_file,
            historical_pdf,
            recent_pdf
        ]):
            st.error("Please upload all three documents.")
            return

        try:

            # Save uploaded documents
            uploaded_files = {
                EXCEL_PATH: excel_file,
                "fdi_1991_2005.pdf": historical_pdf,
                "fdi_2000_2023.pdf": recent_pdf
            }

            for filename, uploaded_file in uploaded_files.items():

                with open(filename, "wb") as file:
                    file.write(uploaded_file.getvalue())

            st.success("Documents uploaded successfully.")

            # Run PDF extraction
            st.write("### Step 1: Extracting PDF data")

            with st.spinner("Extracting tables and text..."):

                extraction = subprocess.run(
                    [sys.executable, "fdi_processor.py"],
                    capture_output=True,
                    text=True,
                    check=True
                )

            with st.expander("PDF extraction log"):
                st.code(extraction.stdout)

            # Run cleaning and reconstruction
            st.write("### Step 2: Cleaning and reconstructing data")

            with st.spinner("Cleaning and preparing datasets..."):

                cleaning = subprocess.run(
                    [sys.executable, "fdi_cleaner.py"],
                    capture_output=True,
                    text=True,
                    check=True
                )

            with st.expander("Data cleaning log"):
                st.code(cleaning.stdout)

            # Clear cached datasets
            load_data.clear()

            st.success(
                "FDI documents processed successfully! "
                "Your dashboard is ready."
            )

            st.rerun()

        except subprocess.CalledProcessError as error:

            st.error("A processing script failed.")

            if error.stdout:
                st.text("Output:")
                st.code(error.stdout)

            if error.stderr:
                st.text("Error details:")
                st.code(error.stderr)

        except Exception as error:

            st.error(f"Processing failed: {error}")


# --------------------------------------------------
# FDI DASHBOARD
# --------------------------------------------------

def render_fdi_tab():

    st.header("🌍 FDI Intelligence")

    st.caption(
        "Foreign Direct Investment monitoring and anomaly analysis"
    )

    # Upload interface
    render_fdi_upload()

    st.divider()

    # Check whether processed data exists
    required_files = [
        EXCEL_PATH,
        os.path.join(CLEANED_DIR, "country_fdi_2000_2023.csv"),
        os.path.join(CLEANED_DIR, "sector_fdi_2000_2023.csv"),
        os.path.join(CLEANED_DIR, "state_fdi_2000_2023.csv")
    ]

    missing_files = [
        filename for filename in required_files
        if not os.path.exists(filename)
    ]

    if missing_files:

        st.info(
            "Upload and process the FDI documents above "
            "to generate the intelligence dashboard."
        )

        return

    # Load datasets
    try:

        world, country, sector, state = load_data()

    except Exception as error:

        st.error(f"Data loading error: {error}")

        return

    # --------------------------------------------------
    # INDIA FDI TREND
    # --------------------------------------------------

    india = world[
        world["Country Code"] == "IND"
    ].sort_values("Year")

    if india.empty:

        st.error("India observations unavailable.")

        return

    latest = india.iloc[-1]

    previous = india.iloc[-2] if len(india) > 1 else latest

    a, b, c = st.columns(3)

    a.metric(
        "Latest India FDI",
        f"${latest.FDI / 1e9:,.2f}B"
    )

    b.metric(
        "Latest observation year",
        int(latest.Year)
    )

    c.metric(
        "Year-on-year change",
        f"${(latest.FDI - previous.FDI) / 1e9:,.2f}B"
    )

    st.divider()

    # --------------------------------------------------
    # 1. INDIA'S LONG-TERM FDI TREND
    # --------------------------------------------------

    st.subheader("1. India's Long-Term FDI Trend")

    fig = px.line(
        india,
        x="Year",
        y="FDI",
        markers=True,
        labels={
            "FDI": "Net inflows (current US$)",
            "Year": "Year"
        },
        title="India's FDI inflows over time"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # 2. COUNTRY-WISE INVESTMENT
    # --------------------------------------------------

    st.subheader("2. Country-wise Investment")

    country = country.sort_values(
        "cumulative_usd_million",
        ascending=False
    )

    fig = px.bar(
        country,
        x="name",
        y="cumulative_usd_million",
        color="share_percent",
        labels={
            "name": "Investing country",
            "cumulative_usd_million":
                "Cumulative equity inflow (USD million)",
            "share_percent": "Share (%)"
        },
        title="Top Investing Countries (April 2000–December 2023)"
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
    # 3. SECTOR-WISE INVESTMENT
    # --------------------------------------------------

    st.subheader("3. Sector-wise Investment")

    sector = sector.sort_values(
        "cumulative_usd_million",
        ascending=False
    )

    fig = px.bar(
        sector,
        x="cumulative_usd_million",
        y="name",
        orientation="h",
        color="share_percent",
        labels={
            "name": "Sector",
            "cumulative_usd_million":
                "Cumulative equity inflow (USD million)",
            "share_percent": "Share (%)"
        },
        title="Leading Investment Sectors"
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
    # 4. STATE-WISE INVESTMENT
    # --------------------------------------------------

    st.subheader("4. State-wise Investment")

    state = state.sort_values(
        "cumulative_usd_million",
        ascending=False
    )

    fig = px.bar(
        state,
        x="name",
        y="cumulative_usd_million",
        color="share_percent",
        labels={
            "name": "Indian state/region",
            "cumulative_usd_million":
                "Cumulative equity inflow (USD million)",
            "share_percent": "Share (%)"
        },
        title="Leading Recipient States and Regions"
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
    # 5. UNUSUAL FDI MOVEMENTS
    # --------------------------------------------------

    st.subheader("5. Unusual FDI Movements")

    if len(india) >= 10:

        model = IsolationForest(
            contamination=0.08,
            random_state=42
        )

        india = india.copy()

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
            title="Statistically Unusual Annual FDI Observations"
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
        "They do not establish fraud, illegal activity "
        "or financial leakage."
    )

    # --------------------------------------------------
    # 6. DOWNLOAD PROCESSED DATASETS
    # --------------------------------------------------

    st.subheader("6. Download Processed Datasets")

    downloads = [
        ("Country FDI", country, "country_fdi.csv"),
        ("Sector FDI", sector, "sector_fdi.csv"),
        ("State FDI", state, "state_fdi.csv")
    ]

    columns = st.columns(3)

    for i, (label, dataframe, filename) in enumerate(downloads):

        with columns[i]:

            st.download_button(
                f"📥 Download {label}",
                dataframe.to_csv(index=False).encode("utf-8"),
                file_name=filename,
                mime="text/csv",
                use_container_width=True
            )
