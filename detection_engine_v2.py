"""
LeakGuard AI - Hybrid transaction leakage detection engine.

Combines:
1. Deterministic business rules (duplicate IDs/fingerprints, arithmetic mismatch,
   unusually high product prices).
2. IQR statistical outlier detection on meaningful numeric transaction features.
3. Isolation Forest for multivariate anomaly detection.

Important:
- Anomaly scores are prioritization signals, not fraud probabilities.
- Isolation Forest is skipped for small/degenerate datasets.
- Rule-based critical findings are non-compensatory: ML normality cannot erase them.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


ALIASES = {
    "transaction_id": ["transaction_id", "txn_id", "transaction", "payment_id"],
    "date": ["date", "transaction_date", "invoice_date", "payment_date"],
    "vendor_id": ["vendor_id", "supplier_id"],
    "vendor_name": ["vendor_name", "supplier_name", "vendor", "supplier"],
    "product_id": ["product_id", "item_id", "sku"],
    "product_name": ["product_name", "item_name", "product", "item"],
    "quantity": ["quantity", "qty", "units"],
    "unit_price": ["unit_price", "price", "rate", "item_price"],
    "total_amount": ["total_amount", "amount", "transaction_amount",
                     "payment_amount", "invoice_amount", "total"],
}

# Product-relative features only. Raw transaction totals are excluded because
# large legitimate orders should not automatically be treated as anomalies.
ANOMALY_FEATURES = ["price_deviation_pct", "quantity_deviation_pct"]


@dataclass
class DetectionConfig:
    price_deviation_pct: float = 25.0
    amount_tolerance_pct: float = 1.0
    iqr_multiplier: float = 1.5
    min_iqr_rows: int = 8
    min_iforest_rows: int = 30
    contamination: str | float = 0.05
    random_state: int = 42
    rule_weight: float = 0.50
    iqr_weight: float = 0.25
    ml_weight: float = 0.25
    min_product_peer_rows: int = 5


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data.columns = [
        str(c).strip().lower().replace(" ", "_").replace("-", "_")
        for c in data.columns
    ]
    # Rename common aliases to canonical names without overwriting an existing canonical column.
    rename = {}
    for canonical, aliases in ALIASES.items():
        if canonical in data.columns:
            continue
        for alias in aliases:
            if alias in data.columns:
                rename[alias] = canonical
                break
    return data.rename(columns=rename)


def _numeric(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        text = series.astype("string").str.strip()
        # Support common accounting exports: currency symbols, thousands
        # separators, whitespace, and parenthesized negative values.
        negative = text.str.match(r"^\(.*\)$", na=False).fillna(False)
        text = (text.str.replace(r"[₹$€£,\s]", "", regex=True)
                    .str.replace(r"^\((.*)\)$", r"\1", regex=True))
        parsed = pd.to_numeric(text, errors="coerce")
        return parsed.where(~negative, -parsed.abs())
    return pd.to_numeric(series, errors="coerce")


def _safe_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.casefold()


def _risk_level(score: int) -> str:
    if score >= 80:
        return "Critical"
    if score >= 60:
        return "High"
    if score >= 30:
        return "Moderate"
    return "Low"


def _iqr_flags(values: pd.Series, multiplier: float, min_rows: int) -> tuple[pd.Series, dict[str, float] | None]:
    numeric = _numeric(values)
    valid = numeric.dropna()
    flags = pd.Series(False, index=values.index)
    if len(valid) < min_rows or valid.nunique() < 2:
        return flags, None
    q1, q3 = valid.quantile([0.25, 0.75])
    spread = q3 - q1
    if not np.isfinite(spread) or spread <= 0:
        return flags, None
    lower = float(q1 - multiplier * spread)
    upper = float(q3 + multiplier * spread)
    flags = numeric.lt(lower) | numeric.gt(upper)
    return flags.fillna(False), {"lower": lower, "upper": upper, "q1": float(q1), "q3": float(q3)}


def detect_leakage(
    transactions: pd.DataFrame,
    config: DetectionConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Return (annotated_transactions, metadata).

    Original columns are retained. Added columns include per-method flags,
    anomaly scores, risk_score, risk_level, evidence, and potential_exposure.
    """
    cfg = config or DetectionConfig()
    if not isinstance(transactions, pd.DataFrame) or transactions.empty:
        raise ValueError("Upload a non-empty transaction dataset.")
    weights = np.array([cfg.rule_weight, cfg.iqr_weight, cfg.ml_weight], dtype=float)
    if (not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0)):
        raise ValueError("Detection weights must be finite, non-negative, and sum to 1.")
    if cfg.price_deviation_pct < 0 or cfg.amount_tolerance_pct < 0:
        raise ValueError("Detection percentage thresholds must be non-negative.")
    if cfg.iqr_multiplier <= 0 or cfg.min_iqr_rows < 2 or cfg.min_iforest_rows < 2:
        raise ValueError("IQR multiplier must be positive and minimum row counts at least 2.")

    data = _normalise_columns(transactions)
    original_index = data.index
    data = data.reset_index(drop=True)
    n = len(data)

    for col in ("quantity", "unit_price", "total_amount"):
        if col in data.columns:
            data[col] = _numeric(data[col])

    # Initialize explicit, auditable signal columns.
    data["rule_duplicate_id"] = False
    data["rule_duplicate_fingerprint"] = False
    data["rule_amount_mismatch"] = False
    data["rule_high_product_price"] = False
    data["iqr_flag"] = False
    data["ml_flag"] = False
    data["rule_score"] = 0.0
    data["iqr_score"] = 0.0
    data["ml_anomaly_score"] = 0.0
    data["risk_score"] = 0
    data["risk_level"] = "Low"
    data["evidence"] = ""
    data["potential_exposure"] = 0.0

    evidence: list[list[str]] = [[] for _ in range(n)]

    def add_evidence(mask: pd.Series, message: str) -> None:
        for idx in np.flatnonzero(mask.to_numpy(dtype=bool)):
            evidence[idx].append(message)

    # 1) Deterministic rules.
    if "transaction_id" in data.columns:
        ids = _safe_text(data["transaction_id"])
        valid_ids = ids.ne("")
        data["rule_duplicate_id"] = valid_ids & ids.duplicated(keep=False)
        add_evidence(data["rule_duplicate_id"], "Transaction ID is reused.")

    fingerprint_cols = [
        c for c in ("date", "vendor_id", "vendor_name", "product_id",
                    "quantity", "unit_price", "total_amount")
        if c in data.columns
    ]
    if len(fingerprint_cols) >= 4:
        # A row with mostly blank fingerprint fields must not become a
        # duplicate merely because several unrelated rows are also blank.
        fingerprint = data[fingerprint_cols].copy()
        for c in fingerprint.select_dtypes(include="object").columns:
            fingerprint[c] = _safe_text(fingerprint[c])
        meaningful_values = fingerprint.notna().copy()
        for c in fingerprint.select_dtypes(include="object").columns:
            meaningful_values[c] = _safe_text(fingerprint[c]).ne("")
        meaningful = meaningful_values.sum(axis=1) >= min(4, len(fingerprint_cols))
        data["rule_duplicate_fingerprint"] = (
            meaningful & fingerprint.duplicated(keep=False)
        )
        add_evidence(
            data["rule_duplicate_fingerprint"],
            "Business transaction fingerprint matches another row."
        )

    if {"quantity", "unit_price", "total_amount"}.issubset(data.columns):
        expected = data["quantity"] * data["unit_price"]
        denominator = expected.abs().replace(0, np.nan)
        mismatch_pct = ((data["total_amount"] - expected).abs() / denominator) * 100
        data["amount_mismatch_pct"] = mismatch_pct.fillna(0)
        data["rule_amount_mismatch"] = (
            expected.notna()
            & data["total_amount"].notna()
            & mismatch_pct.gt(cfg.amount_tolerance_pct)
        )
        add_evidence(
            data["rule_amount_mismatch"],
            "Total amount does not reconcile with quantity × unit price."
        )

    # Product-relative baselines: compare prices and quantities only with
    # transactions for the same product, never with unrelated products.
    product_key_col = (
        "product_id" if "product_id" in data.columns
        else "product_name" if "product_name" in data.columns
        else None
    )
    product_key = (
        _safe_text(data[product_key_col])
        if product_key_col is not None
        else pd.Series("", index=data.index)
    )

    data["product_median_price"] = np.nan
    data["product_median_quantity"] = np.nan
    data["price_deviation_pct"] = 0.0
    data["quantity_deviation_pct"] = 0.0

    if product_key_col is not None and "unit_price" in data.columns:
        price = data["unit_price"]
        price_group = price.groupby(product_key)
        price_median = price_group.transform("median")
        price_count = price_group.transform("count")
        enough_price_peers = price_count.ge(cfg.min_product_peer_rows) & product_key.ne("")
        data["product_median_price"] = price_median
        price_deviation = (
            (price - price_median) / price_median.abs().replace(0, np.nan) * 100
        )
        data["price_deviation_pct"] = (
            price_deviation.where(enough_price_peers)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )
        data["rule_high_product_price"] = (
            enough_price_peers
            & price_median.gt(0)
            & data["price_deviation_pct"].gt(cfg.price_deviation_pct)
        )
        add_evidence(
            data["rule_high_product_price"],
            f"Unit price is more than {cfg.price_deviation_pct:.0f}% above its product median."
        )

    if product_key_col is not None and "quantity" in data.columns:
        quantity = data["quantity"]
        quantity_group = quantity.groupby(product_key)
        quantity_median = quantity_group.transform("median")
        quantity_count = quantity_group.transform("count")
        enough_quantity_peers = quantity_count.ge(cfg.min_product_peer_rows) & product_key.ne("")
        data["product_median_quantity"] = quantity_median
        quantity_deviation = (
            (quantity - quantity_median)
            / quantity_median.abs().replace(0, np.nan) * 100
        )
        data["quantity_deviation_pct"] = (
            quantity_deviation.where(enough_quantity_peers)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

    # IQR on product-relative deviations. Unit-price deviations have greater
    # influence than quantity-only deviations.
    iqr_bounds: dict[str, dict[str, float]] = {}
    data["iqr_price_flag"] = False
    data["iqr_quantity_flag"] = False

    price_mask, price_bounds = _iqr_flags(
        data["price_deviation_pct"], cfg.iqr_multiplier, cfg.min_iqr_rows
    )
    if price_bounds is not None:
        iqr_bounds["price_deviation_pct"] = price_bounds
        data["iqr_price_flag"] = price_mask
        add_evidence(price_mask, "Product-relative unit-price deviation is outside the IQR range.")

    quantity_mask, quantity_bounds = _iqr_flags(
        data["quantity_deviation_pct"], cfg.iqr_multiplier, cfg.min_iqr_rows
    )
    if quantity_bounds is not None:
        iqr_bounds["quantity_deviation_pct"] = quantity_bounds
        data["iqr_quantity_flag"] = quantity_mask
        add_evidence(quantity_mask, "Quantity differs unusually from the typical quantity for this product.")

    data["iqr_flag"] = data["iqr_price_flag"] | data["iqr_quantity_flag"]
    data["iqr_score"] = np.select(
        [data["iqr_price_flag"], data["iqr_quantity_flag"]],
        [100.0, 65.0],
        default=0.0,
    )

    # Isolation Forest uses product-relative features only. Raw total_amount,
    # raw unit_price and raw quantity are deliberately excluded.
    feature_cols = [c for c in ANOMALY_FEATURES if c in data.columns]
    model_status = "skipped"
    model_reason = ""
    if n < cfg.min_iforest_rows:
        model_reason = f"Requires at least {cfg.min_iforest_rows} rows; received {n}."
    else:
        feature_frame = data[feature_cols].replace([np.inf, -np.inf], np.nan)
        usable_cols = [
            c for c in feature_frame.columns
            if feature_frame[c].notna().sum() >= cfg.min_iforest_rows
            and feature_frame[c].nunique(dropna=True) > 1
        ]
        feature_frame = feature_frame[usable_cols]
        if len(usable_cols) < 2:
            model_reason = "At least two varying numeric features are required."
        else:
            medians = feature_frame.median()
            feature_frame = feature_frame.fillna(medians)
            scaler = RobustScaler()
            X = scaler.fit_transform(feature_frame)
            model = IsolationForest(
                n_estimators=200,
                contamination=cfg.contamination,
                random_state=cfg.random_state,
                n_jobs=-1,
            )
            model.fit(X)
            predictions = model.predict(X)
            raw_scores = -model.score_samples(X)  # larger means more anomalous
            # Percentile score is a relative ranking, not a fraud probability.
            ranks = pd.Series(raw_scores).rank(method="average", pct=True).to_numpy()
            data["ml_anomaly_score"] = np.round(ranks * 100, 2)
            data["ml_flag"] = predictions == -1
            add_evidence(
                data["ml_flag"],
                "Isolation Forest identified an unusual combination of transaction features."
            )
            model_status = "trained"
            model_reason = f"Trained on {n} rows and {len(usable_cols)} product-relative features."
            feature_cols = usable_cols

    # Rule score is severity-based; independent rules can raise it.
    rule_scores = np.zeros(n, dtype=float)
    rule_scores = np.maximum(rule_scores, data["rule_duplicate_id"].to_numpy() * 100)
    rule_scores = np.maximum(rule_scores, data["rule_duplicate_fingerprint"].to_numpy() * 95)
    rule_scores = np.maximum(rule_scores, data["rule_amount_mismatch"].to_numpy() * 85)
    rule_scores = np.maximum(rule_scores, data["rule_high_product_price"].to_numpy() * 70)
    data["rule_score"] = rule_scores

    blended = (
        cfg.rule_weight * data["rule_score"].to_numpy()
        + cfg.iqr_weight * data["iqr_score"].to_numpy()
        + cfg.ml_weight * data["ml_anomaly_score"].to_numpy()
    )

    # Non-compensatory floors: an anomaly model must not cancel a clear business-rule issue.
    critical_rule = (
        data["rule_duplicate_id"]
        | data["rule_duplicate_fingerprint"]
        | data["rule_amount_mismatch"]
    ).to_numpy()
    high_price_rule = data["rule_high_product_price"].to_numpy()

    # Clear deterministic inconsistencies remain high priority regardless
    # of the ML score. Product-specific price breaches receive a High floor.
    blended[critical_rule] = np.maximum(blended[critical_rule], 80)
    blended[high_price_rule] = np.maximum(blended[high_price_rule], 60)
    data["risk_score"] = np.clip(np.rint(blended), 0, 100).astype(int)
    data["risk_level"] = data["risk_score"].map(_risk_level)
    data["evidence"] = ["; ".join(items) for items in evidence]

    # Conservative exposure proxy. Only attach an estimate when a concrete
    # business-rule discrepancy exists; statistical/ML-only flags do not imply loss.
    if "total_amount" in data.columns:
        amount = data["total_amount"].fillna(0).clip(lower=0)
        exposure = pd.Series(0.0, index=data.index)
        # Count only the additional occurrence(s) in each duplicate group.
        # Summing every row in a duplicate cluster would multiply-count the
        # same suspected leakage. ID and fingerprint groups are unioned.
        duplicate_extra = pd.Series(False, index=data.index)
        if "transaction_id" in data.columns:
            ids = _safe_text(data["transaction_id"])
            valid_ids = ids.ne("")
            duplicate_extra |= (
                valid_ids & ids.duplicated(keep="first")
            )
        if len(fingerprint_cols) >= 4:
            fp = data[fingerprint_cols].copy()
            for c in fp.select_dtypes(include="object").columns:
                fp[c] = _safe_text(fp[c])
            meaningful_values = fp.notna().copy()
            for c in fp.select_dtypes(include="object").columns:
                meaningful_values[c] = _safe_text(fp[c]).ne("")
            meaningful = meaningful_values.sum(axis=1) >= min(4, len(fingerprint_cols))
            duplicate_extra |= meaningful & fp.duplicated(keep="first")
        exposure.loc[duplicate_extra] = amount.loc[duplicate_extra]
        if "amount_mismatch_pct" in data.columns:
            expected = data["quantity"] * data["unit_price"]
            mismatch_gap = (data["total_amount"] - expected).abs().fillna(0)
            exposure = np.maximum(exposure, mismatch_gap.where(data["rule_amount_mismatch"], 0))
        if product_key_col is not None and "unit_price" in data.columns:
            price_gap = (
                (data["unit_price"] - data["product_median_price"]).clip(lower=0)
                * data.get("quantity", pd.Series(1, index=data.index)).fillna(1)
            )
            exposure = np.maximum(
                exposure,
                price_gap.where(data["rule_high_product_price"], 0).fillna(0)
            )
        data["potential_exposure"] = exposure.round(2)

    data["original_row_index"] = list(original_index)

    metadata = {
        "rows_analyzed": n,
        "model_status": model_status,
        "model_message": model_reason,
        "model_features": feature_cols if model_status == "trained" else [],
        "iqr_bounds": iqr_bounds,
        "signal_counts": {
            "rule_based": int((data["rule_score"] > 0).sum()),
            "iqr": int(data["iqr_flag"].sum()),
            "isolation_forest": int(data["ml_flag"].sum()),
            "any_flag": int((data["risk_score"] >= 30).sum()),
        },
        "risk_counts": data["risk_level"].value_counts().reindex(
            ["Critical", "High", "Moderate", "Low"], fill_value=0
        ).astype(int).to_dict(),
        "score_semantics": (
            "Heuristic prioritization score (0-100), not a calibrated probability "
            "of fraud or confirmed leakage. Statistical/model features are "
            "product-relative price and quantity deviations; raw total_amount "
            "is excluded from anomaly detection."
        ),
        "anomaly_features": feature_cols if model_status == "trained" else [],
        "raw_total_amount_used_for_anomaly_detection": False,
    }
    return data, metadata


def detection_summary(results: pd.DataFrame) -> dict[str, Any]:
    """Compact KPI summary for dashboard use."""
    if results.empty:
        return {"transactions": 0, "flagged": 0, "potential_exposure": 0.0}
    return {
        "transactions": int(len(results)),
        "flagged": int(results["risk_score"].ge(30).sum()),
        "critical": int(results["risk_level"].eq("Critical").sum()),
        "high": int(results["risk_level"].eq("High").sum()),
        "moderate": int(results["risk_level"].eq("Moderate").sum()),
        "low": int(results["risk_level"].eq("Low").sum()),
        "potential_exposure": round(float(results["potential_exposure"].sum()), 2),
        "mean_risk_score": round(float(results["risk_score"].mean()), 2),
    }
