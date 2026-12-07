"""Inventory reconciliation engine for LeakGuard AI.

Checks stock movement arithmetic and supplier receiving shortfalls.
Scores are review-priority indicators, not proof of theft or loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


ALIASES = {
    "product_id": ["product_id", "item_id", "sku", "product_code"],
    "product_name": ["product_name", "item_name", "product", "item", "description"],
    "opening_stock": ["opening_stock", "opening_quantity", "opening", "beginning_stock"],
    "purchased_quantity": ["purchased_quantity", "purchase_quantity", "purchased", "ordered_quantity", "quantity_ordered"],
    "received_quantity": ["received_quantity", "quantity_received", "received", "goods_received"],
    "sold_quantity": ["sold_quantity", "quantity_sold", "sold", "sales_quantity"],
    "wastage": ["wastage", "waste", "damaged_quantity", "write_off_quantity"],
    "closing_stock": ["closing_stock", "closing_quantity", "closing", "ending_stock", "physical_stock"],
}


@dataclass(frozen=True)
class InventoryConfig:
    tolerance: float = 0.0
    shortfall_tolerance: float = 0.0

    def __post_init__(self):
        if self.tolerance < 0 or self.shortfall_tolerance < 0:
            raise ValueError("Inventory tolerances must be non-negative.")


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    lookup = {str(col).strip().lower().replace(" ", "_"): col for col in data.columns}
    rename = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            if alias in lookup:
                rename[lookup[alias]] = canonical
                break
    return data.rename(columns=rename)


def reconcile_inventory(
    inventory_df: pd.DataFrame,
    config: Optional[InventoryConfig] = None,
) -> tuple[pd.DataFrame, dict]:
    """Return row-level reconciliation results and summary metadata."""
    config = config or InventoryConfig()
    if inventory_df is None or inventory_df.empty:
        raise ValueError("The inventory dataset is empty.")

    data = _normalise_columns(inventory_df)
    required = ["opening_stock", "received_quantity", "sold_quantity", "closing_stock"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError("Missing required inventory columns: " + ", ".join(missing))

    numeric_cols = [c for c in ["opening_stock", "purchased_quantity", "received_quantity", "sold_quantity", "wastage", "closing_stock"] if c in data.columns]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col].astype(str).str.replace(",", "", regex=False), errors="coerce")

    data["wastage"] = data["wastage"] if "wastage" in data.columns else 0.0
    data["wastage"] = data["wastage"].fillna(0.0)
    data["expected_closing_stock"] = (
        data["opening_stock"] + data["received_quantity"]
        - data["sold_quantity"] - data["wastage"]
    )
    data["stock_variance"] = data["closing_stock"] - data["expected_closing_stock"]
    data["stock_mismatch_flag"] = data["stock_variance"].abs() > config.tolerance

    if "purchased_quantity" in data.columns:
        data["receiving_shortfall"] = data["purchased_quantity"] - data["received_quantity"]
        data["receiving_shortfall_flag"] = data["receiving_shortfall"] > config.shortfall_tolerance
    else:
        data["receiving_shortfall"] = pd.NA
        data["receiving_shortfall_flag"] = False

    data["risk_score"] = (
        data["stock_mismatch_flag"].astype(int) * 60
        + data["receiving_shortfall_flag"].astype(int) * 40
    ).clip(upper=100)
    data["risk_level"] = pd.cut(
        data["risk_score"], bins=[-1, 0, 39, 69, 100],
        labels=["Low", "Moderate", "High", "Critical"]
    ).astype(str)
    data["evidence"] = ""

    for idx, row in data.iterrows():
        reasons = []
        if bool(row["stock_mismatch_flag"]):
            reasons.append(
                f"Recorded closing stock differs from expected stock by {row['stock_variance']:.2f} units"
            )
        if bool(row["receiving_shortfall_flag"]):
            reasons.append(
                f"Received quantity is {row['receiving_shortfall']:.2f} units below purchased quantity"
            )
        data.at[idx, "evidence"] = "; ".join(reasons) if reasons else "Stock movement reconciles under current checks"

    flagged = data["stock_mismatch_flag"] | data["receiving_shortfall_flag"]
    product_col = "product_name" if "product_name" in data.columns else "product_id" if "product_id" in data.columns else None
    summary = {
        "products": int(len(data)),
        "flagged_products": int(flagged.sum()),
        "stock_mismatches": int(data["stock_mismatch_flag"].sum()),
        "receiving_shortfalls": int(data["receiving_shortfall_flag"].sum()),
        "reconciled_products": int((~flagged).sum()),
        "product_column": product_col,
        "score_semantics": "Inventory scores are rule-based review priorities, not probabilities or confirmed financial losses.",
    }
    return data, summary


def add_transaction_context(
    inventory_results: pd.DataFrame,
    transactions: Optional[pd.DataFrame] = None,
    detection_results: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach transaction activity by product ID when matching keys exist."""
    result = inventory_results.copy()
    if transactions is None or transactions.empty or "product_id" not in result.columns or "product_id" not in transactions.columns:
        return result

    tx = transactions.copy()
    if "total_amount" in tx.columns:
        tx["total_amount"] = pd.to_numeric(tx["total_amount"], errors="coerce").fillna(0)
    else:
        tx["total_amount"] = 0.0
    grouped = tx.groupby("product_id", dropna=False).agg(
        linked_transaction_count=("product_id", "size"),
        linked_transaction_value=("total_amount", "sum"),
    ).reset_index()
    result = result.merge(grouped, on="product_id", how="left")
    result["linked_transaction_count"] = result["linked_transaction_count"].fillna(0).astype(int)
    result["linked_transaction_value"] = result["linked_transaction_value"].fillna(0.0)

    if detection_results is not None and not detection_results.empty and "product_id" in detection_results.columns:
        flagged = detection_results.copy()
        if "risk_score" in flagged.columns:
            flagged = flagged[flagged["risk_score"] >= 30]
        flagged_counts = flagged.groupby("product_id").size().rename("linked_flagged_transactions").reset_index()
        result = result.merge(flagged_counts, on="product_id", how="left")
        result["linked_flagged_transactions"] = result["linked_flagged_transactions"].fillna(0).astype(int)
    return result
