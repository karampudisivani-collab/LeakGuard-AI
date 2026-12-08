"""
LeakGuard AI - real-world data quality profiling.

This module is intentionally read-only: it diagnoses common data problems
without silently changing uploaded values or detection outcomes.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


ALIASES = {
    "transaction_id": {"transaction_id", "txn_id", "transaction", "transaction_number"},
    "date": {"date", "transaction_date", "invoice_date", "payment_date", "order_date"},
    "vendor_id": {"vendor_id", "supplier_id", "vendor_code", "supplier_code"},
    "vendor_name": {"vendor_name", "supplier_name", "vendor", "supplier"},
    "product_id": {"product_id", "item_id", "sku", "product_code"},
    "product_name": {"product_name", "item_name", "product", "item", "description"},
    "quantity": {"quantity", "qty", "units", "ordered_quantity"},
    "unit_price": {"unit_price", "price", "rate", "item_price", "purchase_price"},
    "total_amount": {"total_amount", "amount", "transaction_amount", "payment_amount", "invoice_amount", "total"},
    "invoice_id": {"invoice_id", "invoice_number", "invoice_no", "bill_number"},
    "payment_id": {"payment_id", "payment_number", "utr", "reference_number"},
}

NUMERIC_FIELDS = {
    "quantity", "unit_price", "total_amount", "amount", "tax",
    "discount", "opening_stock", "purchased_quantity", "received_quantity",
    "sold_quantity", "closing_stock", "wastage", "payment_amount",
}
DATE_FIELDS = {"date", "transaction_date", "invoice_date", "payment_date", "order_date", "due_date"}


def normalise_column_name(value: Any) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"[\s\-/]+", "_", value)
    value = re.sub(r"[^a-z0-9_]", "", value)
    return re.sub(r"_+", "_", value).strip("_")


def _canonical_column_map(columns) -> dict[str, str]:
    alias_to_canonical = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases | {canonical}:
            alias_to_canonical[normalise_column_name(alias)] = canonical
    result = {}
    for original in columns:
        normalized = normalise_column_name(original)
        result[str(original)] = alias_to_canonical.get(normalized, normalized)
    return result


def _numeric_parse(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Conservatively parse common currency/number strings; retain ambiguous values as invalid."""
    raw = series.astype("string").str.strip()
    cleaned = raw.str.replace(r"^[^\d\-\(\.]+", "", regex=True)
    cleaned = cleaned.str.replace(r"[^\d\-\.\(\)]$", "", regex=True)
    cleaned = cleaned.str.replace(",", "", regex=False)
    negative_parentheses = cleaned.str.match(r"^\(.*\)$", na=False)
    cleaned = cleaned.str.replace(r"[\(\)]", "", regex=True)
    parsed = pd.to_numeric(cleaned, errors="coerce")
    parsed.loc[negative_parentheses & parsed.notna()] *= -1
    invalid = raw.notna() & raw.ne("") & parsed.isna()
    return parsed, invalid


def profile_dataset(df: pd.DataFrame, dataset_type: str = "auto") -> dict[str, Any]:
    """
    Produce a non-destructive data-quality report.

    Returns summary metrics, a row-level issues DataFrame, per-column details,
    suggested canonical names and actionable recommendations.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if df.empty or len(df.columns) == 0:
        return {
            "rows": int(len(df)), "columns": int(len(df.columns)),
            "quality_score": 0, "grade": "No data", "issues": pd.DataFrame(),
            "columns_detail": [], "recommendations": ["Upload a non-empty table."],
            "canonical_columns": {},
        }

    data = df.copy()
    canonical_map = _canonical_column_map(data.columns)
    normalized_names = [normalise_column_name(c) for c in data.columns]
    duplicate_normalized = {
        name for name in normalized_names if normalized_names.count(name) > 1
    }

    issue_rows: list[dict[str, Any]] = []

    def add_issue(severity: str, category: str, field: str, count: int, detail: str, recommendation: str):
        if count > 0:
            issue_rows.append({
                "Severity": severity, "Category": category, "Field": field,
                "Affected records": int(count), "Finding": detail,
                "Recommended action": recommendation,
            })

    if duplicate_normalized:
        add_issue(
            "High", "Schema", ", ".join(sorted(duplicate_normalized)),
            len(duplicate_normalized),
            "Multiple columns become identical after header normalisation.",
            "Rename the duplicate columns explicitly before analysis.",
        )

    blank_rows = data.isna().all(axis=1) | data.astype("string").apply(
        lambda col: col.str.strip().eq("").fillna(False)
    ).all(axis=1)
    add_issue("Low", "Completeness", "Entire row", int(blank_rows.sum()),
              "Rows contain no usable values.", "Remove fully blank rows after reviewing the source.")

    exact_duplicates = int(data.duplicated(keep=False).sum())
    add_issue("Medium", "Duplicates", "Entire row", exact_duplicates,
              "Rows are exact duplicates of another row (count includes every row in each duplicate group).",
              "Verify whether these are repeated source records before deduplicating.")

    columns_detail = []
    total_cells = max(int(data.shape[0] * data.shape[1]), 1)
    missing_cells = int(data.isna().sum().sum())
    invalid_cells = 0
    high_count = 0
    medium_count = 0

    # Build a lookup by canonical field name; preserve all original values.
    canonical_to_original: dict[str, list[str]] = {}
    for original, canonical in canonical_map.items():
        canonical_to_original.setdefault(canonical, []).append(original)

    for col in data.columns:
        series = data[col]
        missing = int(series.isna().sum())
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            blank = int(series.astype("string").str.strip().eq("").fillna(False).sum())
        else:
            blank = 0
        unique = int(series.nunique(dropna=True))
        detail = {
            "field": str(col), "canonical_field": canonical_map[str(col)],
            "dtype": str(series.dtype), "missing": missing, "blank": blank,
            "unique": unique, "missing_pct": round(missing / len(data) * 100, 2),
            "parse_failures": 0,
        }
        canonical = canonical_map[str(col)]

        if canonical in NUMERIC_FIELDS:
            _, invalid_mask = _numeric_parse(series)
            parse_failures = int(invalid_mask.sum())
            detail["parse_failures"] = parse_failures
            invalid_cells += parse_failures
            add_issue("High" if parse_failures else "Low", "Type consistency", str(col),
                      parse_failures, "Values in a numeric-looking field could not be parsed safely.",
                      "Review currency symbols, decimal separators, text entries and source formatting.")

            parsed, _ = _numeric_parse(series)
            if canonical in {"quantity", "unit_price", "total_amount", "amount",
                             "opening_stock", "purchased_quantity", "received_quantity",
                             "sold_quantity", "closing_stock", "wastage"}:
                negative_count = int(parsed.lt(0).sum())
                if negative_count:
                    # Negative amounts may be valid credits/refunds; flag for contextual review.
                    add_issue("Medium", "Domain validation", str(col), negative_count,
                              "Negative values found. These may represent returns, credits or corrections.",
                              "Confirm whether negative values are valid for this field in the source system.")

        if canonical in DATE_FIELDS or "date" in canonical:
            parsed_dates = pd.to_datetime(series, errors="coerce", dayfirst=False)
            nonblank = series.notna() & series.astype("string").str.strip().ne("")
            failures = int((nonblank & parsed_dates.isna()).sum())
            detail["parse_failures"] = max(detail["parse_failures"], failures)
            invalid_cells += failures
            add_issue("Medium", "Date validity", str(col), failures,
                      "Non-empty date values could not be interpreted consistently.",
                      "Confirm the source date format and standardise it before time-based analysis.")

        if missing:
            add_issue("Medium", "Completeness", str(col), missing,
                      "Missing values are present in this field.",
                      "Determine whether the field is required; do not automatically fill identifiers.")
        if blank:
            add_issue("Low", "Completeness", str(col), blank,
                      "Blank strings are present and are not counted as null by pandas.",
                      "Convert blank strings to missing values during a reviewed cleaning step.")

        columns_detail.append(detail)

    # Check duplicate values in likely transaction identifiers, excluding blanks.
    for key in ("transaction_id", "invoice_id", "payment_id"):
        originals = canonical_to_original.get(key, [])
        for col in originals:
            values = data[col].astype("string").str.strip()
            valid = values.notna() & values.ne("")
            duplicate_mask = valid & values.duplicated(keep=False)
            duplicate_count = int(duplicate_mask.sum())
            add_issue("High", "Identifier duplication", str(col), duplicate_count,
                      f"Repeated {key} values detected; repeats may be legitimate depending on source workflow.",
                      "Check whether the identifier should be unique and whether multiple line items per invoice are expected.")

    # Transaction arithmetic check is diagnostic only.
    for canonical in ("quantity", "unit_price", "total_amount"):
        if canonical not in canonical_to_original:
            continue
    if all(k in canonical_to_original for k in ("quantity", "unit_price", "total_amount")):
        q = _numeric_parse(data[canonical_to_original["quantity"][0]])[0]
        p = _numeric_parse(data[canonical_to_original["unit_price"][0]])[0]
        amount = _numeric_parse(data[canonical_to_original["total_amount"][0]])[0]
        expected = q * p
        valid = q.notna() & p.notna() & amount.notna() & expected.ne(0)
        mismatch = valid & (((amount - expected).abs() / expected.abs()) > 0.01)
        add_issue("Medium", "Reconciliation", "total_amount", int(mismatch.sum()),
                  "total_amount differs from quantity × unit_price by more than 1%; tax, discounts and freight may explain differences.",
                  "Reconcile against invoice tax, discounts, freight and currency rules before treating as leakage.")

    issue_df = pd.DataFrame(issue_rows, columns=[
        "Severity", "Category", "Field", "Affected records", "Finding", "Recommended action"
    ])
    if issue_df.empty:
        issue_df = pd.DataFrame(columns=[
            "Severity", "Category", "Field", "Affected records", "Finding", "Recommended action"
        ])

    # A transparent data-quality indicator, not a model-accuracy metric.
    weighted_penalty = 0
    for row in issue_rows:
        weight = {"High": 3, "Medium": 2, "Low": 1}[row["Severity"]]
        weighted_penalty += min(row["Affected records"], len(data)) * weight
    quality_score = max(
        0.0,
        round(
            100 - (
                weighted_penalty
                / max(len(data), 1)
                * 100
            ),
            1,
        ),
    )

    recommendations = []
    if duplicate_normalized:
        recommendations.append("Resolve duplicate or colliding column names before mapping fields.")
    if invalid_cells:
        recommendations.append("Review numeric/date parsing failures; ambiguous values are not silently converted.")
    if missing_cells:
        recommendations.append("Review missing fields and decide which are mandatory for each analysis module.")
    if exact_duplicates:
        recommendations.append("Investigate exact duplicate rows before removing them.")
    if not recommendations:
        recommendations.append("No major structural issues were detected by these checks; validate business meaning and source completeness.")

    high_count = sum(1 for x in issue_rows if x["Severity"] == "High")
    medium_count = sum(1 for x in issue_rows if x["Severity"] == "Medium")
    low_count = sum(1 for x in issue_rows if x["Severity"] == "Low")

    return {
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "missing_cells": missing_cells,
        "blank_cells": int(sum(x["blank"] for x in columns_detail)),
        "exact_duplicate_rows": exact_duplicates,
        "parse_failure_cells": invalid_cells,
        "issue_count": int(len(issue_rows)),
        "high_issues": high_count,
        "medium_issues": medium_count,
        "low_issues": low_count,
        "quality_score": float(quality_score),
        "grade": "Strong" if quality_score >= 90 else "Needs review" if quality_score >= 70 else "Poor",
        "issues": issue_df,
        "columns_detail": columns_detail,
        "recommendations": recommendations,
        "canonical_columns": canonical_map,
        "dataset_type": dataset_type,
        "read_only": True,
    }
