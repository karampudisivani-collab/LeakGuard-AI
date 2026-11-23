
import pandas as pd


def detect_duplicate_payments(df):
    """
    Detect repeated transaction IDs and identical
    business transactions.
    """

    required = [
        "transaction_id",
        "date",
        "vendor_id",
        "product_id",
        "quantity",
        "unit_price",
        "total_amount"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy()

    # Identify repeated transaction IDs
    repeated_ids = data.duplicated(
        subset=["transaction_id"],
        keep=False
    )

    # Identify identical business transactions,
    # even if their transaction IDs differ.
    business_fields = [
        "date",
        "vendor_id",
        "product_id",
        "quantity",
        "unit_price",
        "total_amount"
    ]

    exact_duplicates = data.duplicated(
        subset=business_fields,
        keep=False
    )

    findings = []

    for idx in data.index:

        if not repeated_ids.loc[idx] and not exact_duplicates.loc[idx]:
            continue

        row = data.loc[idx]

        if exact_duplicates.loc[idx]:
            reason = "Identical business transaction detected"
            risk = 95

        else:
            reason = "Transaction ID reused"
            risk = 80

        findings.append({
            "transaction_id": row["transaction_id"],
            "date": row["date"],
            "vendor": row["vendor_name"],
            "product": row["product_name"],
            "amount": row["total_amount"],
            "risk_score": risk,
            "reason": reason
        })

    return pd.DataFrame(findings)
