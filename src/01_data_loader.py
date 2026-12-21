"""Step 1: Data Loading, Schema Audit & ML Target Readiness Check.

Fetches the real UCI Diabetes 130-US Hospitals dataset (ID: 296, 101,766 rows,
50 columns) directly from the UCI Machine Learning Repository website, or loads
a manually downloaded CSV from data/raw/diabetic_data.csv (e.g., from Kaggle).

Also performs Task 1 of the project guidelines:
  - Row/column shape
  - Column data types
  - Initial head(), info(), describe()
  - Missing-value & duplicate audit
  - ML target class balance check ('readmitted' & 'time_in_hospital')
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_CSV = RAW_DIR / "diabetic_data.csv"
DB_PATH = BASE_DIR / "data" / "hospital_ml.db"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
AUDIT_JSON = TABLES_DIR / "01_data_audit.json"


def fetch_or_load_raw(force_download: bool = False) -> pd.DataFrame:
    """Load raw CSV if present; otherwise fetch directly from UCI (id=296)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_CSV.exists() and not force_download:
        print(f"[INFO] Loading existing raw dataset: {RAW_CSV}")
        return pd.read_csv(RAW_CSV, low_memory=False)

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError(
            "ucimlrepo is not installed. Run `pip install ucimlrepo`, OR manually "
            f"place diabetic_data.csv at {RAW_CSV}"
        ) from exc

    print("[INFO] Fetching UCI Diabetes 130-US Hospitals dataset (ID=296)...")
    dataset = fetch_ucirepo(id=296)
    df = pd.concat(
        [dataset.data.ids, dataset.data.features, dataset.data.targets],
        axis=1,
    )
    df.to_csv(RAW_CSV, index=False)
    print(f"[INFO] Saved raw dataset to {RAW_CSV}")
    return df


def audit_dataset(df: pd.DataFrame) -> dict:
    """Run initial overview & ML target readiness audit."""
    df_norm = df.replace("?", np.nan)
    missing_counts = df_norm.isna().sum()
    missing_pct = (missing_counts / len(df_norm) * 100).round(2)

    numeric_cols = df_norm.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_norm.select_dtypes(exclude=[np.number]).columns.tolist()

    target_dist = (
        df_norm["readmitted"].value_counts(dropna=False).to_dict()
        if "readmitted" in df_norm.columns
        else {}
    )
    constant_cols = [c for c in df_norm.columns if df_norm[c].nunique(dropna=True) <= 1]

    audit = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_encounter_ids": (
            int(df["encounter_id"].duplicated().sum())
            if "encounter_id" in df.columns
            else 0
        ),
        "unique_patients": (
            int(df["patient_nbr"].nunique()) if "patient_nbr" in df.columns else None
        ),
        "numeric_columns_count": len(numeric_cols),
        "categorical_columns_count": len(cat_cols),
        "constant_columns": constant_cols,
        "missing_over_1_pct": {
            col: {"count": int(missing_counts[col]), "pct": float(missing_pct[col])}
            for col in missing_counts.index
            if missing_pct[col] >= 1.0
        },
        "ml_target_readmitted_counts": {str(k): int(v) for k, v in target_dist.items()},
        "ml_target_los_summary": (
            {
                "mean": round(float(df["time_in_hospital"].mean()), 2),
                "median": round(float(df["time_in_hospital"].median()), 2),
                "min": int(df["time_in_hospital"].min()),
                "max": int(df["time_in_hospital"].max()),
            }
            if "time_in_hospital" in df.columns
            else {}
        ),
    }
    return audit


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_or_load_raw()

    # Save unmodified raw snapshot to SQLite
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("raw_encounters", conn, if_exists="replace", index=False)

    print("\n=== DATASET SHAPE ===")
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")

    print("\n=== FIRST 5 ROWS (head) ===")
    print(df.head(5).iloc[:, :10].to_string())

    print("\n=== NUMERIC SUMMARY (describe) ===")
    print(df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2).to_string())

    audit = audit_dataset(df)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\n=== ML TARGET & DATA QUALITY AUDIT ===")
    print(json.dumps(audit, indent=2))
    print(f"\n[DONE] Audit saved to: {AUDIT_JSON}")
    print(f"[DONE] SQLite raw table 'raw_encounters' saved in: {DB_PATH}")


if __name__ == "__main__":
    main()
