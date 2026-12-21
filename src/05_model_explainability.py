"""Step 5: ML Model Evaluation, Explainability & Subgroup Error Audit.

Generates 5 ML visualizations in outputs/figures/ (bringing project total to 13!):
  09_roc_curves.png              (ROC curve comparison: LR vs RF vs XGBoost)
  10_precision_recall_curves.png (PR curve comparison — crucial for imbalanced data)
  11_confusion_matrix.png        (Best classifier confusion matrix at tuned threshold)
  12_feature_importance.png      (Top 15 drivers of 30-day readmission)
  13_los_actual_vs_predicted.png (LOS regressor actual vs predicted scatter)

Also exports subgroup fairness/error audit CSV:
  outputs/tables/05_subgroup_error_audit.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "hospital_ml_ready.csv"
MODELS_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

plt.rcParams.update({"figure.facecolor": "white", "axes.titlesize": 12, "axes.titleweight": "bold"})


def extract_top_features(pipe, num_cols: list[str], cat_cols: list[str], top_k: int = 15) -> pd.DataFrame:
    pre = pipe.named_steps["pre"]
    model = pipe.named_steps["model"]
    ohe = pre.named_transformers_["cat"].named_steps["ohe"]
    names = list(num_cols) + list(ohe.get_feature_names_out(cat_cols))

    if hasattr(model, "feature_importances_"):
        scores = model.feature_importances_
        direction = np.ones_like(scores)
    elif hasattr(model, "coef_"):
        raw = model.coef_.ravel()
        scores = np.abs(raw)
        direction = np.sign(raw)
    else:
        return pd.DataFrame(columns=["feature", "importance", "direction"])

    df_imp = pd.DataFrame({"feature": names, "importance": scores, "direction": direction})
    return df_imp.sort_values("importance", ascending=False).head(top_k)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((MODELS_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    preds = np.load(TABLES_DIR / "04_test_predictions.npz")
    clf_pipe = joblib.load(MODELS_DIR / "readmission_classifier.joblib")
    df = pd.read_csv(CLEAN_CSV, low_memory=False)

    y_true = preds["y_true_clf"]
    probas = {
        "Logistic Regression": preds["proba_lr"],
        "Random Forest": preds["proba_rf"],
        "XGBoost": preds["proba_xgb"],
    }
    best_name = meta["best_readmission_model"]
    best_thresh = float(meta["readmission_threshold"])
    best_proba = preds["proba_best"]
    best_pred = (best_proba >= best_thresh).astype(int)

    colors = {"Logistic Regression": "#2563EB", "Random Forest": "#0D9488", "XGBoost": "#E05A47"}

    # 09. ROC Curve Comparison
    plt.figure(figsize=(8.2, 5.5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        auc = roc_auc_score(y_true, p)
        plt.plot(fpr, tpr, color=colors[name], linewidth=2.4 if name == best_name else 1.8,
                 label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="#94A3B8", label="Random Baseline (0.500)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("30-Day Readmission — ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_roc_curves.png", dpi=140)
    plt.close()

    # 10. Precision-Recall Curve Comparison
    plt.figure(figsize=(8.2, 5.5))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_true, p)
        ap = average_precision_score(y_true, p)
        plt.plot(rec, prec, color=colors[name], linewidth=2.4 if name == best_name else 1.8,
                 label=f"{name} (PR-AUC = {ap:.3f})")
    baseline = float(y_true.mean())
    plt.axhline(baseline, linestyle="--", color="#94A3B8", label=f"Positive Prevalence ({baseline:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("30-Day Readmission — Precision-Recall Curve Comparison")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_precision_recall_curves.png", dpi=140)
    plt.close()

    # 11. Confusion Matrix
    cm = confusion_matrix(y_true, best_pred)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ConfusionMatrixDisplay(cm, display_labels=["Not Readmitted", "Readmitted <30d"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Confusion Matrix — {best_name} (threshold={best_thresh:.3f})")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_confusion_matrix.png", dpi=140)
    plt.close(fig)

    # 12. Top 15 Feature Importances
    imp_df = extract_top_features(
        clf_pipe, meta["readmit_num_features"], meta["readmit_cat_features"], top_k=15
    )
    imp_df.to_csv(TABLES_DIR / "05_top_features.csv", index=False)
    plot_df = imp_df.iloc[::-1]
    bar_colors = ["#E05A47" if d >= 0 else "#0D9488" for d in plot_df["direction"]]
    plt.figure(figsize=(9.5, 6.0))
    plt.barh(plot_df["feature"], plot_df["importance"], color=bar_colors)
    plt.title(f"Top 15 Predictors of 30-Day Readmission ({best_name})\n(Red = Increases Risk | Teal = Decreases Risk for Linear Models)")
    plt.xlabel("Importance / Standardized Coefficient Magnitude")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "12_feature_importance.png", dpi=140)
    plt.close()

    # 13. Actual vs Predicted Length of Stay (sampled for clarity)
    y_true_r = preds["y_true_reg"]
    y_pred_r = preds["y_pred_reg"]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_true_r), size=min(2000, len(y_true_r)), replace=False)
    plt.figure(figsize=(7.6, 5.4))
    plt.scatter(y_true_r[idx], y_pred_r[idx], alpha=0.25, s=22, color="#0D9488")
    plt.plot([1, 14], [1, 14], "--", color="#E05A47", linewidth=1.8, label="Perfect Prediction")
    plt.title(f"Length of Stay — Actual vs Predicted ({meta['best_los_model']})")
    plt.xlabel("Actual Days in Hospital")
    plt.ylabel("Predicted Days in Hospital")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "13_los_actual_vs_predicted.png", dpi=140)
    plt.close()

    # Subgroup error/fairness audit across age & diagnosis groups
    test_df = df.iloc[preds["test_idx"]].copy()
    test_df["pred"] = best_pred
    test_df["proba"] = best_proba

    audit_rows = []
    for col in ["age", "gender", "diag_1_group"]:
        for val, grp in test_df.groupby(col):
            if len(grp) < 30:
                continue
            y_g = grp["readmitted_30d"].values
            p_g = grp["pred"].values
            audit_rows.append({
                "group_col": col,
                "group_val": str(val),
                "count": int(len(grp)),
                "actual_rate_pct": round(float(y_g.mean() * 100), 2),
                "predicted_rate_pct": round(float(p_g.mean() * 100), 2),
                "recall": round(float(recall_score(y_g, p_g, zero_division=0)), 3),
                "roc_auc": round(float(roc_auc_score(y_g, grp["proba"].values)), 3)
                if len(np.unique(y_g)) == 2 else None,
            })
    pd.DataFrame(audit_rows).to_csv(TABLES_DIR / "05_subgroup_error_audit.csv", index=False)

    print(f"[DONE] Saved 5 ML explainability charts in: {FIG_DIR}")
    print(f"[DONE] Saved subgroup error audit CSV in:   {TABLES_DIR / '05_subgroup_error_audit.csv'}")


if __name__ == "__main__":
    main()
