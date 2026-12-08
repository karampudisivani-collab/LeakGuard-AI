"""Persistent investigator feedback store for LeakGuard AI.

Human-reviewed labels are stored separately from model outputs. Pending cases
are retained for audit but excluded from supervised training exports.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DB_PATH = Path(__file__).with_name("leakguard_feedback.db")
LABELS = {
    "Confirmed leakage": 1,
    "Legitimate transaction": 0,
    "Needs further investigation": -1,
}


def _connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS investigator_feedback (
            case_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            source_row_index TEXT NOT NULL,
            transaction_id TEXT,
            label_name TEXT NOT NULL,
            leakage_label INTEGER NOT NULL,
            reviewer TEXT NOT NULL,
            notes TEXT,
            reviewed_at TEXT NOT NULL,
            transaction_json TEXT NOT NULL
        )"""
    )
    conn.commit()
    return conn


def make_dataset_id(source_df: pd.DataFrame) -> str:
    """Stable ID for the uploaded source table (independent of model results)."""
    payload = source_df.to_json(orient="split", date_format="iso", default_handler=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def make_case_id(dataset_id: str, source_row_index: Any) -> str:
    return hashlib.sha256(f"{dataset_id}|{source_row_index}".encode("utf-8")).hexdigest()


def save_feedback(
    *, dataset_id: str, source_row_index: Any, transaction: dict[str, Any],
    label_name: str, reviewer: str, notes: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    if label_name not in LABELS:
        raise ValueError(f"Unsupported investigator outcome: {label_name}")
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("Reviewer name is required.")

    def safe(value: Any) -> Any:
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(value, "isoformat"):
            return value.isoformat()
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return value if isinstance(value, (str, int, float, bool)) else str(value)

    cleaned = {str(k): safe(v) for k, v in transaction.items()}
    txn_id = str(cleaned.get("transaction_id", ""))
    case_id = make_case_id(dataset_id, source_row_index)
    reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect(db_path)) as conn:
        conn.execute(
            """INSERT INTO investigator_feedback
            (case_id, dataset_id, source_row_index, transaction_id, label_name,
             leakage_label, reviewer, notes, reviewed_at, transaction_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(case_id) DO UPDATE SET
              transaction_id=excluded.transaction_id,
              label_name=excluded.label_name,
              leakage_label=excluded.leakage_label,
              reviewer=excluded.reviewer,
              notes=excluded.notes,
              reviewed_at=excluded.reviewed_at,
              transaction_json=excluded.transaction_json""",
            (case_id, dataset_id, str(source_row_index), txn_id, label_name,
             LABELS[label_name], reviewer, notes.strip(), reviewed_at,
             json.dumps(cleaned, ensure_ascii=False, default=str)),
        )
        conn.commit()


def load_feedback(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    with closing(_connect(db_path)) as conn:
        return pd.read_sql_query(
            "SELECT * FROM investigator_feedback ORDER BY reviewed_at DESC", conn
        )


def load_labeled_examples(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return only verified positive/negative labels; pending cases are excluded."""
    feedback = load_feedback(db_path)
    if feedback.empty:
        return pd.DataFrame(columns=["leakage_label", "reviewer", "reviewed_at"])
    feedback = feedback[feedback["leakage_label"].isin([0, 1])].copy()
    if feedback.empty:
        return pd.DataFrame(columns=["leakage_label", "reviewer", "reviewed_at"])
    records = feedback["transaction_json"].apply(json.loads).apply(pd.Series)
    records["leakage_label"] = feedback["leakage_label"].astype(int).to_numpy()
    records["reviewer"] = feedback["reviewer"].to_numpy()
    records["reviewed_at"] = feedback["reviewed_at"].to_numpy()
    records["feedback_case_id"] = feedback["case_id"].to_numpy()
    return records.reset_index(drop=True)
