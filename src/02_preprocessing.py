"""Step 2: Data Cleaning, Clinical Filtering & ML Feature Engineering.

Performs Task 2 of the project guidelines while keeping strict ML hygiene:
  - Normalizes '?' markers to NaN
  - Removes duplicate encounter rows
  - Drops high-missingness ('weight' ~97%) and zero-variance columns
  - Excludes expired/hospice discharges (cannot be readmitted -> prevents bias)
  - Filters invalid gender records
  - Imputes categorical fields cleanly ('Unknown' / 'Not Tested')
  - Maps primary ICD-9 diagnosis codes (diag_1) into 9 readable clinical groups
  - Engineers ML-ready features:
      * total_prior_visits
      * age_midpoint (numeric age from bracket e.g. '[70-80)' -> 75)
      * high_utilizer_flag
      * med_changes_count (count of medications changed 'Up'/'Down')
      * labs_per_day
      * diag_1_group
      * readmitted_30d (binary ML classification target: 1 if '<30' else 0)
  - Saves processed dataset to CSV + SQLite table 'clean_encounters'
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = BASE_DIR / "data" / "raw" / "diabetic_data.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "hospital_ml_ready.csv"
DB_PATH = BASE_DIR / "data" / "hospital_ml.db"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
SUMMARY_JSON = TABLES_DIR / "02_preprocessing_summary.json"

# Hospital discharge disposition IDs corresponding to expired or hospice patients
EXPIRED_OR_HOSPICE_IDS = [11, 13, 14, 19, 20, 21]

# Medication columns present in the UCI dataset
MED_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

AGE_MIDPOINT_MAP = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
}

ADMISSION_TYPE_MAP = {
    1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn",
    5: "Not Available", 6: "NULL", 7: "Trauma Center", 8: "Not Mapped",
}


def map_icd9_group(code) -> str:
    """Group ICD-9 diagnosis code into a high-level clinical category."""
    if pd.isna(code):
        return "Other"
    s = str(code).strip()
    if s.startswith(("V", "E")):
        return "Other"
    try:
        n = float(s)
    except ValueError:
        return "Other"

    if (390 <= n <= 459) or n == 785:
        return "Circulatory"
    if (460 <= n <= 519) or n == 786:
        return "Respiratory"
    if (520 <= n <= 579) or n == 787:
        return "Digestive"
    if 250 <= n < 251:
        return "Diabetes"
    if 800 <= n <= 999:
        return "Injury"
    if 710 <= n <= 739:
        return "Musculoskeletal"
    if (580 <= n <= 629) or n == 788:
        return "Genitourinary"
    if 140 <= n <= 239:
        return "Neoplasms"
    return "Other"


def clean_and_engineer(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict = {"raw_rows": int(len(df)), "raw_cols": int(df.shape[1])}

    # 1. Normalize '?' missing markers
    df = df.replace("?", np.nan).copy()

    # 2. Remove duplicate rows / duplicate encounter IDs
    before_dedup = len(df)
    if "encounter_id" in df.columns:
        df = df.drop_duplicates(subset=["encounter_id"], keep="first")
    else:
        df = df.drop_duplicates(keep="first")
    stats["duplicates_removed"] = int(before_dedup - len(df))

    # 3. Drop high-missingness & constant columns
    drop_cols = [c for c in ["weight", "examide", "citoglipton"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    stats["dropped_columns"] = drop_cols

    # 4. Exclude expired / hospice patients (cannot be readmitted)
    before_filter = len(df)
    if "discharge_disposition_id" in df.columns:
        df["discharge_disposition_id"] = pd.to_numeric(
            df["discharge_disposition_id"], errors="coerce"
        )
        df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE_IDS)]
    stats["expired_or_hospice_removed"] = int(before_filter - len(df))

    # 5. Filter valid gender categories
    before_gender = len(df)
    df = df[df["gender"].isin(["Female", "Male"])].copy()
    stats["invalid_gender_removed"] = int(before_gender - len(df))

    # 6. Correct data types for numeric columns
    num_cast_cols = [
        "admission_type_id", "discharge_disposition_id", "admission_source_id",
        "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency",
        "number_inpatient", "number_diagnoses",
    ]
    for col in num_cast_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # 7. Handle missing categorical values cleanly
    for col in ["race", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    for col in ["max_glu_serum", "A1Cresult"]:
        if col in df.columns:
            df[col] = df[col].fillna("Not Tested").astype(str).str.strip()

    # 8. Feature engineering for EDA & Machine Learning
    df["diag_1_group"] = df["diag_1"].apply(map_icd9_group)
    df["admission_type_label"] = df["admission_type_id"].map(ADMISSION_TYPE_MAP).fillna("Other")
    df["age_midpoint"] = df["age"].map(AGE_MIDPOINT_MAP).fillna(65).astype(int)

    df["total_prior_visits"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )
    df["high_utilizer_flag"] = (df["number_inpatient"] >= 2).astype(int)
    df["labs_per_day"] = (df["num_lab_procedures"] / df["time_in_hospital"].clip(lower=1)).round(2)

    present_meds = [c for c in MED_COLUMNS if c in df.columns]
    df["med_changes_count"] = df[present_meds].isin(["Up", "Down"]).sum(axis=1).astype(int)
    df["active_meds_count"] = df[present_meds].isin(["Up", "Down", "Steady"]).sum(axis=1).astype(int)

    # Binary ML target: 1 if readmitted within 30 days, else 0
    df["readmitted_30d"] = (df["readmitted"].astype(str).str.strip() == "<30").astype(int)

    stats["clean_rows"] = int(len(df))
    stats["clean_cols"] = int(df.shape[1])
    stats["unique_patients"] = int(df["patient_nbr"].nunique()) if "patient_nbr" in df.columns else None
    stats["readmitted_30d_rate_pct"] = round(float(df["readmitted_30d"].mean() * 100), 2)
    stats["remaining_nulls"] = int(df.isna().sum().sum())
    return df, stats


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_CSV}. Run `python src/01_data_loader.py` first."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(RAW_CSV, low_memory=False)
    clean_df, stats = clean_and_engineer(raw_df)

    clean_df.to_csv(CLEAN_CSV, index=False)
    with sqlite3.connect(DB_PATH) as conn:
        clean_df.to_sql("clean_encounters", conn, if_exists="replace", index=False)

    SUMMARY_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("=== PRE-PROCESSING SUMMARY ===")
    print(json.dumps(stats, indent=2))
    print(f"\n[DONE] Clean ML-ready CSV: {CLEAN_CSV}")
    print(f"[DONE] SQLite table 'clean_encounters' saved in: {DB_PATH}")


if __name__ == "__main__":
    main()
