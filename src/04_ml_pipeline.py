"""Step 4: Machine Learning Pipeline (Classification + Regression).

Uses patient-level GroupShuffleSplit on 'patient_nbr' to guarantee zero patient
overlap between training and testing sets (prevents data leakage).

Trains & compares:
  1. 30-Day Readmission Classifiers (target: readmitted_30d)
       - Logistic Regression (balanced class weights)
       - Random Forest Classifier
       - XGBoost Classifier
  2. Length of Stay Regressors (target: time_in_hospital)
       - Random Forest Regressor
       - XGBoost Regressor

Saves:
  - models/readmission_classifier.joblib
  - models/los_regressor.joblib
  - models/feature_metadata.json
  - outputs/reports/ml_metrics_summary.json
  - outputs/tables/04_test_predictions.npz  (used by Step 5 explainability)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "hospital_ml_ready.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

SEED = 42

READMIT_NUM_FEATURES = [
    "age_midpoint",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "total_prior_visits",
    "number_diagnoses",
    "med_changes_count",
    "active_meds_count",
    "labs_per_day",
]
READMIT_CAT_FEATURES = [
    "race",
    "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
    "diag_1_group",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "change",
    "diabetesMed",
]

# Exclude post-admission discharge/stay leakage for Length-of-Stay prediction
LOS_NUM_FEATURES = [
    "age_midpoint",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "total_prior_visits",
    "number_diagnoses",
    "active_meds_count",
]
LOS_CAT_FEATURES = [
    "race",
    "gender",
    "admission_type_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
    "diag_1_group",
    "max_glu_serum",
    "A1Cresult",
    "diabetesMed",
]


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )


def cast_cat_strings(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cat_cols:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def optimal_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = (2 * precision[:-1] * recall[:-1]) / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.argmax(f1_scores))])


def main() -> None:
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {CLEAN_CSV}. Run `python src/02_preprocessing.py` first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV, low_memory=False)
    groups = df["patient_nbr"].values

    # Patient-level 80/20 split (no patient overlap between train & test)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(df, df["readmitted_30d"], groups))

    # --- 1. 30-DAY READMISSION CLASSIFICATION ---
    print("=== TRAINING 30-DAY READMISSION CLASSIFIERS ===")
    X_clf = cast_cat_strings(df[READMIT_NUM_FEATURES + READMIT_CAT_FEATURES], READMIT_CAT_FEATURES)
    y_clf = df["readmitted_30d"].astype(int).values

    X_train_c, X_test_c = X_clf.iloc[train_idx], X_clf.iloc[test_idx]
    y_train_c, y_test_c = y_clf[train_idx], y_clf[test_idx]

    pos_weight = float((y_train_c == 0).sum() / max((y_train_c == 1).sum(), 1))

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", C=0.5, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=14,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=260,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    clf_metrics: dict = {}
    clf_probas_test: dict[str, np.ndarray] = {}
    best_clf_name = ""
    best_auc = -1.0
    best_thresh = 0.5
    best_clf_pipe = None

    for name, est in classifiers.items():
        pipe = Pipeline([
            ("pre", make_preprocessor(READMIT_NUM_FEATURES, READMIT_CAT_FEATURES)),
            ("model", est),
        ])
        pipe.fit(X_train_c, y_train_c)

        # Tune decision threshold strictly using training-set out-of-fold probabilities
        oof_proba = cross_val_predict(
            pipe, X_train_c, y_train_c, cv=3, method="predict_proba", n_jobs=1
        )[:, 1]
        thresh = optimal_f1_threshold(y_train_c, oof_proba)

        y_proba = pipe.predict_proba(X_test_c)[:, 1]
        y_pred = (y_proba >= thresh).astype(int)
        auc = float(roc_auc_score(y_test_c, y_proba))
        pr_auc = float(average_precision_score(y_test_c, y_proba))

        clf_metrics[name] = {
            "roc_auc": round(auc, 4),
            "pr_auc": round(pr_auc, 4),
            "f1": round(float(f1_score(y_test_c, y_pred)), 4),
            "recall": round(float(recall_score(y_test_c, y_pred)), 4),
            "precision": round(float(precision_score(y_test_c, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_test_c, y_pred)), 4),
            "threshold": round(thresh, 3),
        }
        clf_probas_test[name] = y_proba
        print(f"  {name}: ROC-AUC={auc:.4f}, PR-AUC={pr_auc:.4f}, F1={clf_metrics[name]['f1']:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_clf_name = name
            best_thresh = thresh
            best_clf_pipe = pipe

    # --- 2. LENGTH OF STAY REGRESSION ---
    print("\n=== TRAINING LENGTH OF STAY (LOS) REGRESSORS ===")
    X_reg = cast_cat_strings(df[LOS_NUM_FEATURES + LOS_CAT_FEATURES], LOS_CAT_FEATURES)
    y_reg = df["time_in_hospital"].astype(float).values

    X_train_r, X_test_r = X_reg.iloc[train_idx], X_reg.iloc[test_idx]
    y_train_r, y_test_r = y_reg[train_idx], y_reg[test_idx]

    regressors = {
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=180, max_depth=12, min_samples_leaf=8, random_state=SEED, n_jobs=-1
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=240,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    reg_metrics: dict = {}
    best_reg_name = ""
    best_rmse = float("inf")
    best_reg_pipe = None
    best_reg_preds = np.array([])

    for name, est in regressors.items():
        pipe = Pipeline([
            ("pre", make_preprocessor(LOS_NUM_FEATURES, LOS_CAT_FEATURES)),
            ("model", est),
        ])
        pipe.fit(X_train_r, y_train_r)
        y_pred = np.clip(pipe.predict(X_test_r), 1.0, 14.0)
        rmse = float(root_mean_squared_error(y_test_r, y_pred))
        mae = float(mean_absolute_error(y_test_r, y_pred))
        r2 = float(r2_score(y_test_r, y_pred))

        reg_metrics[name] = {
            "mae_days": round(mae, 3),
            "rmse_days": round(rmse, 3),
            "r2": round(r2, 4),
        }
        print(f"  {name}: MAE={mae:.3f}d, RMSE={rmse:.3f}d, R2={r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_reg_name = name
            best_reg_pipe = pipe
            best_reg_preds = y_pred

    # Save model bundles
    joblib.dump(best_clf_pipe, MODELS_DIR / "readmission_classifier.joblib")
    joblib.dump(best_reg_pipe, MODELS_DIR / "los_regressor.joblib")

    metadata = {
        "best_readmission_model": best_clf_name,
        "readmission_threshold": round(best_thresh, 3),
        "readmit_num_features": READMIT_NUM_FEATURES,
        "readmit_cat_features": READMIT_CAT_FEATURES,
        "best_los_model": best_reg_name,
        "los_num_features": LOS_NUM_FEATURES,
        "los_cat_features": LOS_CAT_FEATURES,
        "test_set_size": int(len(test_idx)),
        "split_strategy": "GroupShuffleSplit(group='patient_nbr', test_size=0.2, random_state=42)",
    }
    (MODELS_DIR / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    metrics_summary = {
        "readmission_classification": {"best_model": best_clf_name, "models": clf_metrics},
        "length_of_stay_regression": {"best_model": best_reg_name, "models": reg_metrics},
    }
    (REPORTS_DIR / "ml_metrics_summary.json").write_text(
        json.dumps(metrics_summary, indent=2), encoding="utf-8"
    )

    # Save out-of-sample predictions for Step 5 explainability & subgroup audit
    np.savez(
        TABLES_DIR / "04_test_predictions.npz",
        test_idx=test_idx,
        y_true_clf=y_test_c,
        proba_lr=clf_probas_test["Logistic Regression"],
        proba_rf=clf_probas_test["Random Forest"],
        proba_xgb=clf_probas_test["XGBoost"],
        proba_best=clf_probas_test[best_clf_name],
        y_true_reg=y_test_r,
        y_pred_reg=best_reg_preds,
    )

    print(f"\n[DONE] Best classifier: {best_clf_name} (ROC-AUC={best_auc:.4f}, threshold={best_thresh:.3f})")
    print(f"[DONE] Best LOS regressor: {best_reg_name} (RMSE={best_rmse:.3f} days)")
    print(f"[DONE] Artifacts saved in: {MODELS_DIR} and {REPORTS_DIR}")


if __name__ == "__main__":
    main()
