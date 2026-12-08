"""Preview-first, non-destructive data normalisation for LeakGuard AI."""
from __future__ import annotations
import re
from typing import Any
import pandas as pd

ALIASES = {
    "txn_id":"transaction_id", "transaction_no":"transaction_id",
    "transaction_number":"transaction_id", "supplier":"vendor_name",
    "supplier_name":"vendor_name", "supplier_id":"vendor_id",
    "vendor":"vendor_name", "invoice_no":"invoice_id",
    "invoice_number":"invoice_id", "bill_no":"invoice_id",
    "item":"product_name", "item_name":"product_name",
    "item_code":"product_id", "rate":"unit_price",
    "price_per_unit":"unit_price", "amount":"total_amount",
    "total":"total_amount", "qty":"quantity", "units":"quantity",
}
NUMERIC_HINTS = {
    "quantity","unit_price","total_amount","amount","price","opening_stock",
    "purchased_quantity","received_quantity","sold_quantity","closing_stock",
    "wastage","rank","cumulative_usd_million","cumulative_inr_crore","share_percent",
}

def _snake_case(label: Any) -> str:
    value = str(label).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unnamed_column"

def _parse_numeric(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    for symbol in (",", "₹", "$", "€", "£"):
        text = text.str.replace(symbol, "", regex=False)
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(text, errors="coerce")

def build_normalization_preview(source: pd.DataFrame) -> dict[str, Any]:
    original = source.copy(deep=True)
    proposed = source.copy(deep=True)
    original_columns = list(original.columns)
    seen, new_columns, mapping_rows, transformations = {}, [], [], []

    for old in original_columns:
        base = _snake_case(old)
        canonical = ALIASES.get(base, base)
        seen[canonical] = seen.get(canonical, 0) + 1
        new = canonical if seen[canonical] == 1 else f"{canonical}_{seen[canonical]}"
        new_columns.append(new)
        if str(old) != new:
            mapping_rows.append({"Uploaded column": str(old), "Proposed field": new})
    proposed.columns = new_columns

    for col in proposed.columns:
        series = proposed[col]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            trimmed = series.map(lambda v: v.strip() if isinstance(v, str) else v)
            trimmed = trimmed.map(lambda v: pd.NA if isinstance(v, str) and v == "" else v)
            if not trimmed.equals(series):
                proposed[col] = trimmed
                transformations.append(f"Trim whitespace / standardise blank cells in '{col}'")

        numeric = _parse_numeric(proposed[col])
        populated = proposed[col].notna()
        ratio = float(numeric[populated].notna().mean()) if populated.any() else 0.0
        if populated.sum() >= 2 and ratio >= 0.80 and (col in NUMERIC_HINTS or ratio >= 0.90):
            if not numeric.equals(proposed[col]):
                proposed[col] = numeric
                transformations.append(f"Parse numeric values in '{col}'")

        if any(token in col for token in ("date", "datetime", "timestamp")):
            dates = pd.to_datetime(proposed[col], errors="coerce", dayfirst=True)
            populated = proposed[col].notna()
            date_ratio = float(dates[populated].notna().mean()) if populated.any() else 0.0
            if populated.sum() >= 2 and date_ratio >= 0.80 and not dates.equals(proposed[col]):
                proposed[col] = dates
                transformations.append(f"Parse date values in '{col}'")

    changes = []
    for row in range(min(len(original), 1000)):
        for pos, new_col in enumerate(proposed.columns):
            old, new = original.iloc[row, pos], proposed.iloc[row, pos]
            old_text = "" if pd.isna(old) else str(old)
            new_text = "" if pd.isna(new) else str(new)
            if old_text != new_text:
                changes.append({
                    "Row": row + 1, "Original column": str(original_columns[pos]),
                    "Proposed field": str(new_col), "Original value": old_text[:160],
                    "Proposed value": new_text[:160],
                })
                if len(changes) >= 500:
                    break
        if len(changes) >= 500:
            break

    return {
        "original": original, "proposed": proposed,
        "changes": pd.DataFrame(changes, columns=[
            "Row","Original column","Proposed field","Original value","Proposed value"
        ]),
        "column_mapping": pd.DataFrame(mapping_rows, columns=["Uploaded column","Proposed field"]),
        "transformations": transformations,
        "change_preview_truncated": len(changes) >= 500,
    }
