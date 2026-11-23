
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

from leakage_engine import detect_duplicate_payments


def analyze_dataframe(df):
    """Profile and analyse a structured dataset."""

    if not isinstance(df, pd.DataFrame) or df.empty:
        return {"error": "No usable tabular data found."}

    data = df.copy()

    report = {
        "rows": len(data),
        "columns": len(data.columns),
        "missing": int(data.isna().sum().sum()),
        "duplicates": int(data.duplicated().sum()),
        "numeric": [],
        "categorical": [],
        "dates": [],
        "outliers": {},
        "correlations": None,
        "insights": [],
        "statistics": {},
        "category_counts": {},
        "trend_data": {}
    }

    # DATE DETECTION
    for col in data.columns:

        if pd.api.types.is_datetime64_any_dtype(data[col]):
            report["dates"].append(col)
            continue

        if data[col].dtype == "object":

            parsed = pd.to_datetime(
                data[col],
                errors="coerce"
            )

            if parsed.notna().mean() >= 0.8 and parsed.notna().sum() > 1:
                data[col] = parsed
                report["dates"].append(col)

    # NUMERIC AND CATEGORICAL DETECTION
    for col in data.columns:

        if col in report["dates"]:
            continue

        if pd.api.types.is_numeric_dtype(data[col]):
            report["numeric"].append(col)

        elif data[col].nunique(dropna=True) <= 50:
            report["categorical"].append(col)

    # NUMERICAL ANALYSIS
    for col in report["numeric"]:

        series = pd.to_numeric(
            data[col],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = series[
            (series < lower) | (series > upper)
        ]

        report["outliers"][col] = {
            "count": len(outliers),
            "percentage": round(
                len(outliers) / len(series) * 100, 2
            )
        }

        report["statistics"][col] = {
            "mean": float(series.mean()),
            "median": float(series.median()),
            "min": float(series.min()),
            "max": float(series.max()),
            "std": float(series.std()) if len(series) > 1 else 0
        }

        if len(outliers):

            report["insights"].append(
                f"{col}: {len(outliers)} potential statistical "
                f"outliers detected "
                f"({len(outliers) / len(series) * 100:.1f}%)."
            )

    # MISSING VALUES
    for col in data.columns:

        missing_count = int(data[col].isna().sum())

        if missing_count:

            report["insights"].append(
                f"{col}: {missing_count} missing values "
                f"({missing_count / len(data) * 100:.1f}%)."
            )

    # DUPLICATE ROWS
    if report["duplicates"]:

        report["insights"].append(
            f"{report['duplicates']} completely duplicate rows found."
        )

    # CATEGORICAL ANALYSIS
    for col in report["categorical"]:

        counts = data[col].value_counts(dropna=True)

        if not counts.empty:

            report["category_counts"][col] = counts.head(10)

            share = counts.iloc[0] / counts.sum() * 100

            report["insights"].append(
                f"{col}: '{counts.index[0]}' is the most frequent "
                f"category ({share:.1f}%)."
            )

    # CORRELATION ANALYSIS
    if len(report["numeric"]) >= 2:

        corr = data[report["numeric"]].corr()

        report["correlations"] = corr

        for i in range(len(corr.columns)):

            for j in range(i + 1, len(corr.columns)):

                value = corr.iloc[i, j]

                if pd.notna(value) and abs(value) >= 0.7:

                    direction = (
                        "positive" if value > 0 else "negative"
                    )

                    report["insights"].append(
                        f"{corr.columns[i]} and {corr.columns[j]} "
                        f"have a strong {direction} correlation "
                        f"({value:.2f})."
                    )

    # DATE-BASED TRENDS
    for date_col in report["dates"]:

        for num_col in report["numeric"]:

            trend = data[[date_col, num_col]].dropna().copy()

            if len(trend) < 3:
                continue

            trend = trend.sort_values(date_col)

            trend = (
                trend.set_index(date_col)[num_col]
                .resample("ME")
                .mean()
                .dropna()
            )

            if len(trend) >= 2:

                change = trend.iloc[-1] - trend.iloc[0]

                direction = (
                    "increased" if change > 0 else "decreased"
                )

                report["trend_data"][
                    (date_col, num_col)
                ] = trend

                report["insights"].append(
                    f"{num_col} {direction} by "
                    f"{abs(change):,.2f} between monthly averages."
                )

    if not report["insights"]:

        report["insights"].append(
            "No major patterns identified."
        )

    return report


def render_analysis(tables):
    """Render general analysis and financial leakage detection."""

    st.header("🧠 Automatic Data Analysis")

    st.caption(
        "LeakGuard analyses uploaded datasets and identifies "
        "potential financial leakage."
    )

    usable = [
        item for item in tables
        if isinstance(item.get("data"), pd.DataFrame)
        and not item["data"].empty
    ]

    if not usable:
        st.info("No structured tables available for analysis.")
        return

    transaction_columns = {
        "transaction_id",
        "date",
        "vendor_id",
        "vendor_name",
        "product_id",
        "product_name",
        "quantity",
        "unit_price",
        "total_amount",
        "employee_id"
    }

    for index, item in enumerate(usable):

        df = item["data"]
        name = item.get("name", f"Table {index + 1}")

        with st.expander(
            f"📊 Analysis: {name}",
            expanded=(index == 0)
        ):

            # GENERAL DATA ANALYSIS
            report = analyze_dataframe(df)

            if "error" in report:
                st.warning(report["error"])
                continue

            # FINANCIAL LEAKAGE DETECTION
            if transaction_columns.issubset(df.columns):

                st.subheader("🔍 Financial Leakage Detection")

                try:

                    findings = detect_duplicate_payments(df)

                    if findings.empty:

                        st.success(
                            "No potential duplicate transactions detected."
                        )

                    else:

                        st.warning(
                            f"{len(findings)} transaction records "
                            "flagged for investigation."
                        )

                        st.dataframe(
                            findings,
                            use_container_width=True
                        )

                        st.metric(
                            "Potential duplicate records",
                            len(findings)
                        )

                except Exception as exc:

                    st.error(
                        f"Leakage detection error: {exc}"
                    )

            # GENERAL ANALYSIS METRICS
            st.subheader("Dataset Overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Rows", f"{report['rows']:,}")
            c2.metric("Columns", report["columns"])
            c3.metric("Missing values", report["missing"])
            c4.metric("Duplicate rows", report["duplicates"])

            # KEY FINDINGS
            st.subheader("Key Findings")

            for insight in report["insights"]:
                st.write("• " + insight)

            # NUMERICAL DISTRIBUTIONS
            if report["numeric"]:

                st.subheader("Numerical Distributions")

                selected = st.selectbox(
                    "Choose a numerical column",
                    report["numeric"],
                    key=f"num_{index}"
                )

                fig = px.histogram(
                    df,
                    x=selected,
                    title=f"Distribution of {selected}",
                    marginal="box"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                stats = report["statistics"].get(selected)

                if stats:

                    st.dataframe(
                        pd.DataFrame(
                            [stats],
                            index=[selected]
                        ),
                        use_container_width=True
                    )

            # CATEGORICAL BREAKDOWN
            if report["categorical"]:

                st.subheader("Category Breakdown")

                selected_cat = st.selectbox(
                    "Choose a category",
                    report["categorical"],
                    key=f"cat_{index}"
                )

                counts = (
                    df[selected_cat]
                    .value_counts()
                    .head(10)
                    .reset_index()
                )

                counts.columns = [selected_cat, "Count"]

                fig = px.bar(
                    counts,
                    x=selected_cat,
                    y="Count",
                    title=f"Top categories in {selected_cat}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # CORRELATION HEATMAP
            if report["correlations"] is not None:

                st.subheader("Correlation Heatmap")

                fig = px.imshow(
                    report["correlations"],
                    text_auto=".2f",
                    aspect="auto",
                    title="Relationships between numerical variables"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # TIME TRENDS
            if report["trend_data"]:

                st.subheader("Time-Based Trends")

                for (date_col, num_col), series in (
                    report["trend_data"].items()
                ):

                    trend_df = (
                        series.rename("Average")
                        .reset_index()
                    )

                    fig = px.line(
                        trend_df,
                        x=date_col,
                        y="Average",
                        markers=True,
                        title=f"{num_col} over time"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            # STATISTICAL OUTLIERS
            if report["outliers"]:

                st.subheader("Potential Statistical Outliers")

                outlier_df = pd.DataFrame(
                    report["outliers"]
                ).T

                outlier_df.index.name = "Column"

                st.dataframe(
                    outlier_df,
                    use_container_width=True
                )
