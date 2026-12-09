"""Weakly supervised Random Forest layer for single-upload LeakGuard AI.

Without ground-truth labels, the model learns provisional patterns from a
consensus of LeakGuard's existing detectors. Its output is an anomaly/review
score, NOT a probability of confirmed fraud.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

LABEL_COLUMNS = ("leakage_label", "is_leakage", "confirmed_leakage", "label")
POSITIVE_LABELS = {"1", "yes", "y", "true", "leakage", "fraud", "confirmed", "positive"}
NEGATIVE_LABELS = {"0", "no", "n", "false", "legitimate", "normal", "clean", "negative"}
EXCLUDED_COLUMNS = {
    *LABEL_COLUMNS,
    "transaction_id", "invoice_id", "invoice_number", "row_id", "id",
    "evidence", "risk_score", "risk_level", "rule_score", "iqr_score",
    "ml_anomaly_score", "potential_exposure", "rf_probability", "rf_flag",
    "hybrid_risk_score", "original_row_index", "rule_duplicate_id",
    "rule_duplicate_fingerprint", "rule_amount_mismatch", "rule_high_product_price",
    "iqr_flag", "iqr_price_flag", "iqr_quantity_flag", "ml_flag",
}


def _label_column(df: pd.DataFrame) -> str | None:
    return next((c for c in LABEL_COLUMNS if c in df.columns), None)


def _prepare_labels(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    mask = numeric.isin([0, 1])
    result.loc[mask] = numeric.loc[mask].astype(float)
    text = values.astype("string").str.strip().str.lower()
    result.loc[text.isin(POSITIVE_LABELS)] = 1.0
    result.loc[text.isin(NEGATIVE_LABELS)] = 0.0
    return result


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()
    features.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in features.columns]
    features = features.drop(columns=[c for c in features.columns if c in EXCLUDED_COLUMNS], errors="ignore")

    for col in list(features.columns):
        series = features[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            dt = pd.to_datetime(series, errors="coerce")
            features[col] = dt.astype("int64").where(dt.notna(), np.nan) / 1e9
        elif series.dtype == "object" or str(series.dtype).startswith("string"):
            if any(token in col for token in ("date", "time", "timestamp")):
                dt = pd.to_datetime(series, errors="coerce", dayfirst=True)
                if dt.notna().mean() >= 0.5:
                    features[col] = dt.astype("int64").where(dt.notna(), np.nan) / 1e9

    features = features.dropna(axis=1, how="all")
    features = features.loc[:, features.nunique(dropna=True) > 1]
    for col in features.columns:
        if not pd.api.types.is_numeric_dtype(features[col]):
            features[col] = features[col].astype("string").fillna(np.nan).astype(object)
    return features


def _fit_pipeline(X: pd.DataFrame, y: pd.Series):
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    transformers = []
    if numeric_cols:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_cols))
    pipeline = Pipeline([
        ("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop")),
        ("classifier", RandomForestClassifier(
            n_estimators=300, min_samples_split=4, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])
    pipeline.fit(X, y)
    return pipeline


def train_random_forest(labelled_df: pd.DataFrame):
    label_col = _label_column(labelled_df)
    if label_col is None:
        return None, {"status": "not_trained", "message": "No supported label column was found."}
    y_all = _prepare_labels(labelled_df[label_col])
    valid = y_all.notna()
    y = y_all.loc[valid].astype(int)
    X = prepare_features(labelled_df.loc[valid].drop(columns=[label_col], errors="ignore"))
    if len(y) < 20:
        return None, {"status": "not_trained", "message": f"At least 20 labelled rows are needed; found {len(y)}."}
    if y.nunique() < 2:
        return None, {"status": "not_trained", "message": "Both classes are required."}
    if X.empty:
        return None, {"status": "not_trained", "message": "No usable feature columns were found."}
    pipeline = _fit_pipeline(X, y)
    return {"pipeline": pipeline, "feature_columns": list(X.columns), "label_column": label_col}, {
        "status": "trained", "training_rows": int(len(y)),
        "leakage_rows": int((y == 1).sum()), "legitimate_rows": int((y == 0).sum()),
        "feature_count": int(X.shape[1]), "message": "Trained using dataset labels.",
    }


def predict_random_forest(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    X = prepare_features(df).reindex(columns=bundle["feature_columns"])
    model = bundle["pipeline"]
    probabilities = model.predict_proba(X)
    classes = list(model.named_steps["classifier"].classes_)
    return probabilities[:, classes.index(1)]


def _make_provisional_labels(results: pd.DataFrame) -> pd.Series:
    """Create conservative weak labels from independent detector signals.

    Positive: a strong deterministic rule, or at least two detector families.
    Negative: no detector signals and a very low baseline risk score.
    Ambiguous rows are excluded from training.
    """
    idx = results.index
    rule_cols = [c for c in ["rule_duplicate_id", "rule_duplicate_fingerprint", "rule_amount_mismatch", "rule_high_product_price"] if c in results]
    rule_any = results[rule_cols].fillna(False).astype(bool).any(axis=1) if rule_cols else pd.Series(False, index=idx)
    iqr = results.get("iqr_flag", pd.Series(False, index=idx)).fillna(False).astype(bool)
    isolation = results.get("ml_flag", pd.Series(False, index=idx)).fillna(False).astype(bool)
    rule_count = results[rule_cols].fillna(False).astype(bool).sum(axis=1) if rule_cols else pd.Series(0, index=idx)
    families = rule_any.astype(int) + iqr.astype(int) + isolation.astype(int)
    risk = pd.to_numeric(results.get("risk_score", pd.Series(0, index=idx)), errors="coerce").fillna(0)

    labels = pd.Series(np.nan, index=idx, dtype="float64")
    positive = (rule_count.ge(1) & (rule_cols != [])) | families.ge(2) | risk.ge(60)
    negative = families.eq(0) & risk.le(10)
    labels.loc[positive] = 1.0
    labels.loc[negative & ~positive] = 0.0
    return labels


def add_random_forest_results(results: pd.DataFrame, labelled_df: pd.DataFrame | None = None):
    output = results.copy()
    base_score = pd.to_numeric(output.get("risk_score", pd.Series(0, index=output.index)), errors="coerce").fillna(0).clip(0, 100)
    output["rf_probability"] = np.nan
    output["rf_flag"] = False
    output["hybrid_risk_score"] = base_score.astype(float)

    weakly_supervised = labelled_df is None
    if weakly_supervised:
        pseudo = output.copy()
        pseudo["leakage_label"] = _make_provisional_labels(output)
        labelled_df = pseudo.loc[pseudo["leakage_label"].notna()].copy()

    bundle, status = train_random_forest(labelled_df)
    if bundle is None:
        status["status"] = "not_trained"
        if weakly_supervised:
            status["message"] = (
                "Not enough clear examples for automatic pattern learning yet. "
                "The rules, IQR and Isolation Forest results are still available."
            )
        return output, status

    probabilities = predict_random_forest(bundle, output)
    label_col = bundle["label_column"]
    y_all = _prepare_labels(labelled_df[label_col])
    valid = y_all.notna()
    y = y_all.loc[valid].astype(int)
    min_class_count = int(y.value_counts().min())

    # Out-of-fold predictions for the provisional/labelled training rows avoid
    # scoring those rows only with a model that has already fitted them.
    if min_class_count >= 2 and labelled_df.index.isin(output.index).all():
        X_train = prepare_features(labelled_df.drop(columns=[label_col], errors="ignore"))
        X_train = X_train.reindex(columns=bundle["feature_columns"])
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof = cross_val_predict(bundle["pipeline"], X_train, y, cv=cv, method="predict_proba")
        classes = list(bundle["pipeline"].named_steps["classifier"].classes_)
        output_positions = output.index.get_indexer(labelled_df.index)
        probabilities[output_positions] = oof[:, classes.index(1)]
        status["prediction_method"] = f"{n_splits}-fold out-of-fold"
    else:
        status["prediction_method"] = "fitted model"

    output["rf_probability"] = probabilities
    output["rf_flag"] = output["rf_probability"].ge(0.5)
    output["hybrid_risk_score"] = (0.70 * base_score + 0.30 * output["rf_probability"] * 100).clip(0, 100)
    status["threshold"] = 0.5
    status["feature_count"] = len(bundle["feature_columns"])

    if weakly_supervised:
        status["status"] = "weakly_supervised"
        status["message"] = "Random Forest learned provisional patterns from the existing detection signals. This is not ground-truth fraud training."
        status["training_rows"] = int(len(y))
        status["leakage_rows"] = int((y == 1).sum())
        status["legitimate_rows"] = int((y == 0).sum())
        status["label_source"] = "rules + IQR + Isolation Forest consensus"
    return output, status
