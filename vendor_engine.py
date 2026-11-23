import pandas as pd
import streamlit as st


def _find_column(df, possible_names):
    """Find a column even if its name uses different spelling."""
    normalized = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    for name in possible_names:
        if name in normalized:
            return normalized[name]

    return None


def _risk_level(score):
    if score >= 75:
        return "Critical"
    if score >= 50:
        return "High"
    if score >= 25:
        return "Moderate"
    return "Low"


def build_vendor_risk(df):
    """
    Returns:
        vendor_summary: one row per vendor with risk score and evidence
        transaction_details: uploaded transactions with flags and reasons
    """

    data = df.copy()

    vendor_col = _find_column(data, [
        "vendor_name", "supplier_name", "vendor", "supplier",
        "vendor_id", "supplier_id"
    ])

    amount_col = _find_column(data, [
        "total_amount", "amount", "transaction_amount",
        "payment_amount", "invoice_amount", "total"
    ])

    product_col = _find_column(data, [
        "product_id", "product_name", "product", "item",
        "item_name", "description"
    ])

    unit_price_col = _find_column(data, [
        "unit_price", "price", "rate", "item_price"
    ])

    quantity_col = _find_column(data, [
        "quantity", "qty", "units"
    ])

    invoice_col = _find_column(data, [
        "invoice_id", "invoice_number", "invoice_no",
        "transaction_id", "payment_id"
    ])

    if vendor_col is None:
        raise ValueError(
            "No vendor or supplier column was found. "
            "This file cannot be used for vendor risk ranking."
        )

    if amount_col is None and unit_price_col is None:
        raise ValueError(
            "No amount or unit-price column was found. "
            "Vendor risk scoring needs payment or price data."
        )

    data["_vendor"] = (
        data[vendor_col].fillna("Unknown vendor").astype(str).str.strip()
    )

    if amount_col:
        data["_amount"] = pd.to_numeric(
            data[amount_col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )
    elif unit_price_col and quantity_col:
        price = pd.to_numeric(data[unit_price_col], errors="coerce")
        quantity = pd.to_numeric(data[quantity_col], errors="coerce")
        data["_amount"] = price * quantity
    else:
        data["_amount"] = pd.to_numeric(
            data[unit_price_col], errors="coerce"
        )

    data["_duplicate_flag"] = False
    data["_price_flag"] = False
    data["_amount_flag"] = False
    data["_reasons"] = ""

    # 1. Possible duplicate payments
    duplicate_fields = []

    if invoice_col:
        duplicate_fields = [invoice_col]
    else:
        for col in [vendor_col, product_col, quantity_col,
                    unit_price_col, amount_col]:
            if col and col not in duplicate_fields:
                duplicate_fields.append(col)

    if duplicate_fields:
        data["_duplicate_flag"] = data.duplicated(
            subset=duplicate_fields, keep=False
        )

    # 2. Unusually high unit price compared with the same product
    if product_col and unit_price_col:
        data["_unit_price"] = pd.to_numeric(
            data[unit_price_col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )

        product_median = data.groupby(product_col)["_unit_price"].transform(
            "median"
        )

        data["_price_deviation_pct"] = (
            (data["_unit_price"] - product_median)
            / product_median.replace(0, pd.NA)
            * 100
        )

        data["_price_flag"] = data["_price_deviation_pct"] > 25

    # 3. Unusually large payment compared with other payments in the file
    valid_amounts = data["_amount"].dropna()

    if len(valid_amounts) >= 5:
        q1 = valid_amounts.quantile(0.25)
        q3 = valid_amounts.quantile(0.75)
        iqr = q3 - q1
        upper_limit = q3 + 1.5 * iqr

        data["_amount_flag"] = data["_amount"] > upper_limit

    # Add plain-English evidence for every flagged transaction
    for idx, row in data.iterrows():
        reasons = []

        if row["_duplicate_flag"]:
            reasons.append("Possible duplicate payment pattern")

        if row["_price_flag"]:
            deviation = row.get("_price_deviation_pct")
            if pd.notna(deviation):
                reasons.append(
                    f"Unit price is {deviation:.1f}% above the "
                    "median for this product"
                )

        if row["_amount_flag"]:
            reasons.append("Payment amount is unusually high")

        data.at[idx, "_reasons"] = "; ".join(reasons)

    # Vendor-level score uses the share of transactions with each signal.
    # Only available signals contribute to the score.
    summary_rows = []

    for vendor, group in data.groupby("_vendor", dropna=False):
        signals = []

        duplicate_rate = group["_duplicate_flag"].mean()
        signals.append((duplicate_rate, 40, "Duplicate payment patterns"))

        if product_col and unit_price_col:
            price_rate = group["_price_flag"].mean()
            signals.append((price_rate, 35, "Unusual product pricing"))

        if len(valid_amounts) >= 5:
            amount_rate = group["_amount_flag"].mean()
            signals.append((amount_rate, 25, "Unusually large payments"))

        total_weight = sum(weight for _, weight, _ in signals)
        score = (
            sum(rate * weight for rate, weight, _ in signals)
            / total_weight * 100
            if total_weight else 0
        )

        evidence = []
        for flag_col, label in [
            ("_duplicate_flag", "Possible duplicate payment patterns"),
            ("_price_flag", "Unusually high product prices"),
            ("_amount_flag", "Unusually large payments"),
        ]:
            if flag_col in group.columns and group[flag_col].any():
                evidence.append(label)

        flagged_count = int(
            (
                group["_duplicate_flag"]
                | group["_price_flag"]
                | group["_amount_flag"]
            ).sum()
        )

        summary_rows.append({
            "Vendor": vendor,
            "Risk Score": round(score),
            "Risk Level": _risk_level(score),
            "Transactions": len(group),
            "Flagged Transactions": flagged_count,
            "Transaction Value": group["_amount"].sum(),
            "Main Concerns": "; ".join(evidence) if evidence else
                "No unusual patterns detected by current checks",
        })

    vendor_summary = pd.DataFrame(summary_rows).sort_values(
        ["Risk Score", "Flagged Transactions"],
        ascending=False
    )

    # Friendly transaction table for the investigation view
    details = data.copy()
    details["Vendor"] = details["_vendor"]
    details["Amount"] = details["_amount"]
    details["Flagged"] = (
        details["_duplicate_flag"]
        | details["_price_flag"]
        | details["_amount_flag"]
    )

    details = details.rename(columns={
        "_reasons": "Why It Was Flagged"
    })

    return vendor_summary, details


def render_vendor_intelligence(df):
    st.subheader("Vendor Risk Ranking")
    st.caption(
        "Risk scores help prioritize review. A flagged pattern is not proof "
        "of fraud or wrongdoing."
    )

    try:
        vendors, transactions = build_vendor_risk(df)
    except ValueError as exc:
        st.warning(str(exc))
        return

    if vendors.empty:
        st.info("No vendor records were found in this dataset.")
        return

    st.dataframe(
        vendors,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score / 100",
                min_value=0,
                max_value=100,
                format="%d"
            ),
            "Transaction Value": st.column_config.NumberColumn(
                "Transaction Value",
                format="%.2f"
            ),
        }
    )

    st.divider()
    st.subheader("Investigate a Vendor")

    selected_vendor = st.selectbox(
        "Choose a vendor",
        vendors["Vendor"].astype(str).tolist(),
        key="vendor_investigation_select"
    )

    selected_rows = transactions[
        transactions["Vendor"].astype(str) == selected_vendor
    ].copy()

    selected_summary = vendors[
        vendors["Vendor"].astype(str) == selected_vendor
    ].iloc[0]

    left, middle, right = st.columns(3)

    left.metric("Risk score", f"{selected_summary['Risk Score']}/100")
    middle.metric("Flagged transactions", selected_summary["Flagged Transactions"])
    right.metric("Transactions", selected_summary["Transactions"])

    st.markdown("**Why this vendor was flagged**")
    st.write(selected_summary["Main Concerns"])

    flagged_rows = selected_rows[selected_rows["Flagged"]]

    if flagged_rows.empty:
        st.success("No unusual patterns were detected by the current checks.")
    else:
        st.markdown("**Transactions to review**")
        visible_cols = [
            col for col in [
                "Vendor", invoice_col if "invoice_col" in locals() else None,
                "Amount", "Flagged", "Why It Was Flagged"
            ]
            if col and col in flagged_rows.columns
        ]

        # Keep original uploaded columns alongside the explanation.
        extra_cols = [
            col for col in flagged_rows.columns
            if not col.startswith("_")
            and col not in visible_cols
            and col not in ["Vendor", "Amount", "Flagged", "Why It Was Flagged"]
        ]

        st.dataframe(
            flagged_rows[visible_cols + extra_cols],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download flagged transactions",
            flagged_rows.to_csv(index=False).encode("utf-8-sig"),
            file_name="leakguard_flagged_transactions.csv",
            mime="text/csv"
        )