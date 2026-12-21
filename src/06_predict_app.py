"""Step 6: Executive Hospital Analytics & Readmission ML Command Center (Flask).

Designed specifically for hospital CEOs and executive leadership:
  - Executive KPI brief & financial exposure estimator
  - Interactive What-If Readmission Reduction & ROI Simulator
  - Strategic diagnosis priority breakdown
  - Curated EDA & ML chart gallery with lightbox zoom & CEO takeaways
  - Model governance, explainability & subgroup fairness audit
  - Human-friendly Patient Discharge Risk & LOS Simulator

Run:
    python src/06_predict_app.py
Then open http://127.0.0.1:5000 in your browser.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
DB_PATH = BASE_DIR / "data" / "hospital_ml.db"
MODELS_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

DEFAULT_COST_PER_READMIT = 15200  # Benchmark U.S. inpatient readmission cost (USD)

app = Flask(
    __name__,
    template_folder=str(SRC_DIR / "templates"),
    static_folder=str(SRC_DIR / "static"),
)

_clf = None
_reg = None
_meta = None

FIGURE_CATALOG = {
    "01_target_pie_and_los_hist.png": {
        "title": "Readmission Split & Length of Stay Profile",
        "category": "clinical",
        "takeaway": "Shows overall share of preventable 30-day readmissions alongside typical hospital bed-day stays.",
    },
    "02_readmission_by_age_bar.png": {
        "title": "30-Day Readmission Risk by Age Cohort",
        "category": "clinical",
        "takeaway": "Identifies older patient cohorts requiring enhanced discharge planning and care coordination.",
    },
    "03_readmission_by_diagnosis_bar.png": {
        "title": "Readmission Rate by Primary Diagnosis Line",
        "category": "clinical",
        "takeaway": "Pinpoints which clinical service lines contribute most heavily to repeat admissions.",
    },
    "04_prior_visits_line_trend.png": {
        "title": "Risk Escalation by Prior Inpatient Visits",
        "category": "clinical",
        "takeaway": "Highlights repeat-admission patients as the highest-ROI segment for transitional care.",
    },
    "05_los_by_admission_boxplot.png": {
        "title": "Length of Stay by Admission Pathway",
        "category": "clinical",
        "takeaway": "Compares bed-day spread across emergency, urgent, elective, and trauma care pathways.",
    },
    "06_meds_vs_labs_scatter.png": {
        "title": "Case Complexity: Medications vs Diagnostics",
        "category": "clinical",
        "takeaway": "Visualizes how polypharmacy and diagnostic intensity align with readmission risk.",
    },
    "07_age_x_inpatient_heatmap.png": {
        "title": "Executive Risk Matrix: Age × Prior Admissions",
        "category": "clinical",
        "takeaway": "Spots the highest-acuity intersection segments for immediate case-management focus.",
    },
    "08_numeric_correlation_heatmap.png": {
        "title": "Operational & Clinical Driver Correlations",
        "category": "clinical",
        "takeaway": "Summarizes relationships among utilization, acuity, and readmission outcomes.",
    },
    "09_roc_curves.png": {
        "title": "Model Discrimination — ROC Curve Comparison",
        "category": "ml",
        "takeaway": "Demonstrates how reliably each ML model separates high-risk from low-risk discharges.",
    },
    "10_precision_recall_curves.png": {
        "title": "Precision-Recall Tradeoff (Imbalanced Risk)",
        "category": "ml",
        "takeaway": "Guides capacity planning by showing alert accuracy as outreach coverage expands.",
    },
    "11_confusion_matrix.png": {
        "title": "Screening Accuracy — Confusion Matrix",
        "category": "ml",
        "takeaway": "Quantifies caught readmissions versus false alerts at the recommended threshold.",
    },
    "12_feature_importance.png": {
        "title": "Top 15 Risk Drivers Powering Predictions",
        "category": "ml",
        "takeaway": "Explains the concrete clinical and utilization factors moving each patient's risk score.",
    },
    "13_los_actual_vs_predicted.png": {
        "title": "Length of Stay Forecast Accuracy",
        "category": "ml",
        "takeaway": "Evaluates admission-time bed-day forecasts supporting staffing and bed-flow planning.",
    },
}


def load_artifacts():
    global _clf, _reg, _meta
    if _meta is None:
        meta_path = MODELS_DIR / "feature_metadata.json"
        clf_path = MODELS_DIR / "readmission_classifier.joblib"
        reg_path = MODELS_DIR / "los_regressor.joblib"
        if not (meta_path.exists() and clf_path.exists() and reg_path.exists()):
            return None, None, None
        _meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _clf = joblib.load(clf_path)
        _reg = joblib.load(reg_path)
    return _clf, _reg, _meta


def pipeline_status() -> dict:
    has_db = False
    if DB_PATH.exists():
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("SELECT 1 FROM clean_encounters LIMIT 1").fetchone()
                has_db = True
        except sqlite3.Error:
            has_db = False
    has_kpis = (TABLES_DIR / "03_kpi_summary.json").exists()
    has_models = (MODELS_DIR / "feature_metadata.json").exists() and (
        MODELS_DIR / "readmission_classifier.joblib"
    ).exists()
    has_figures = FIG_DIR.exists() and any(FIG_DIR.glob("*.png"))
    ready = has_db and has_kpis and has_models
    return {
        "ready": ready,
        "has_db": has_db,
        "has_kpis": has_kpis,
        "has_models": has_models,
        "has_figures": has_figures,
        "mode": "live" if ready else "setup_required",
    }


@app.route("/")
def home():
    return render_template("dashboard.html")


@app.route("/figures/<path:filename>")
def serve_figure(filename: str):
    return send_from_directory(FIG_DIR, filename)


@app.route("/api/status")
def api_status():
    return jsonify(pipeline_status())


@app.route("/api/figures")
def api_figures():
    if not FIG_DIR.exists():
        return jsonify([])
    items = []
    for p in sorted(FIG_DIR.glob("*.png")):
        meta = FIGURE_CATALOG.get(
            p.name,
            {
                "title": p.stem.replace("_", " ").title(),
                "category": "clinical",
                "takeaway": "Generated hospital analytics visualization.",
            },
        )
        items.append({"filename": p.name, "url": f"/figures/{p.name}", **meta})
    return jsonify(items)


@app.route("/api/kpis")
def api_kpis():
    path = TABLES_DIR / "03_kpi_summary.json"
    if not path.exists():
        return jsonify({"error": "KPI summary not found. Run src/03_eda_visualizer.py first."}), 404
    data = json.loads(path.read_text(encoding="utf-8"))

    # Add executive financial exposure context
    encounters = float(data.get("total_encounters", 0))
    rate = float(data.get("readmitted_30d_rate_pct", 0)) / 100.0
    readmits = round(encounters * rate)
    est_annual_cost = round(readmits * DEFAULT_COST_PER_READMIT)
    data["estimated_readmissions"] = int(readmits)
    data["default_cost_per_readmit"] = DEFAULT_COST_PER_READMIT
    data["estimated_readmission_exposure_usd"] = int(est_annual_cost)
    return jsonify(data)


@app.route("/api/metrics")
def api_metrics():
    path = REPORTS_DIR / "ml_metrics_summary.json"
    if not path.exists():
        return jsonify({"error": "ML metrics not found. Run src/04_ml_pipeline.py first."}), 404
    return jsonify(json.loads(path.read_text(encoding="utf-8")))


@app.route("/api/top-features")
def api_top_features():
    path = TABLES_DIR / "05_top_features.csv"
    if not path.exists():
        return jsonify([])
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return jsonify(rows)


@app.route("/api/subgroup-audit")
def api_subgroup_audit():
    path = TABLES_DIR / "05_subgroup_error_audit.csv"
    if not path.exists():
        return jsonify([])
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return jsonify(rows)


@app.route("/api/by-diagnosis")
def api_by_diagnosis():
    if not DB_PATH.exists():
        return jsonify([])
    cost = request.args.get("cost_per_readmit", default=DEFAULT_COST_PER_READMIT, type=float)
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT diag_1_group,
                       COUNT(*) AS encounters,
                       SUM(readmitted_30d) AS readmissions_30d,
                       ROUND(AVG(readmitted_30d) * 100.0, 2) AS readmission_rate_pct,
                       ROUND(AVG(time_in_hospital), 2) AS avg_los,
                       ROUND(AVG(num_medications), 1) AS avg_meds
                FROM clean_encounters
                GROUP BY diag_1_group
                ORDER BY readmissions_30d DESC
                """
            ).fetchall()
    except sqlite3.Error:
        return jsonify([])

    total_readmits = sum(int(r["readmissions_30d"]) for r in rows) or 1
    out = []
    for r in rows:
        item = dict(r)
        r_count = int(item["readmissions_30d"])
        item["share_of_readmissions_pct"] = round(r_count / total_readmits * 100, 1)
        item["est_cost_exposure_usd"] = round(r_count * cost)
        out.append(item)
    return jsonify(out)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    clf, reg, meta = load_artifacts()
    if not (clf and reg and meta):
        return jsonify({"error": "Models not trained yet. Run src/04_ml_pipeline.py first."}), 404

    payload = request.get_json(silent=True) or {}
    try:
        outpatient = float(payload.get("number_outpatient", 0))
        emergency = float(payload.get("number_emergency", 0))
        inpatient = float(payload.get("number_inpatient", 0))
        los = max(1.0, float(payload.get("time_in_hospital", 4)))
        labs = float(payload.get("num_lab_procedures", 40))
        med_changes = float(payload.get("med_changes_count", 0))
        active_meds = float(payload.get("active_meds_count", 1))

        row = {
            "age_midpoint": float(payload.get("age_midpoint", 65)),
            "time_in_hospital": los,
            "num_lab_procedures": labs,
            "num_procedures": float(payload.get("num_procedures", 1)),
            "num_medications": float(payload.get("num_medications", 14)),
            "number_outpatient": outpatient,
            "number_emergency": emergency,
            "number_inpatient": inpatient,
            "total_prior_visits": outpatient + emergency + inpatient,
            "number_diagnoses": float(payload.get("number_diagnoses", 7)),
            "med_changes_count": med_changes,
            "active_meds_count": active_meds,
            "labs_per_day": labs / los,
            "race": str(payload.get("race", "Caucasian")),
            "gender": str(payload.get("gender", "Female")),
            "admission_type_id": str(payload.get("admission_type_id", "1")),
            "discharge_disposition_id": str(payload.get("discharge_disposition_id", "1")),
            "admission_source_id": str(payload.get("admission_source_id", "7")),
            "payer_code": str(payload.get("payer_code", "Unknown")),
            "medical_specialty": str(payload.get("medical_specialty", "Unknown")),
            "diag_1_group": str(payload.get("diag_1_group", "Circulatory")),
            "max_glu_serum": str(payload.get("max_glu_serum", "Not Tested")),
            "A1Cresult": str(payload.get("A1Cresult", "Not Tested")),
            "insulin": str(payload.get("insulin", "Steady")),
            "change": str(payload.get("change", "No")),
            "diabetesMed": str(payload.get("diabetesMed", "Yes")),
        }
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid numeric input: {exc}"}), 400

    df_row = pd.DataFrame([row])
    clf_cols = meta["readmit_num_features"] + meta["readmit_cat_features"]
    reg_cols = meta["los_num_features"] + meta["los_cat_features"]

    prob = float(clf.predict_proba(df_row[clf_cols])[0, 1])
    thresh = float(meta["readmission_threshold"])
    pred_los = float(max(1.0, min(14.0, reg.predict(df_row[reg_cols])[0])))
    expected_cost = round(prob * DEFAULT_COST_PER_READMIT)

    if prob >= max(thresh, 0.55):
        tier = "High"
        actions = [
            "Assign transitional care nurse before discharge",
            "Schedule mandatory 7-day post-discharge clinic follow-up",
            "Complete pharmacist medication reconciliation",
            "Enroll in 48-hour automated check-in call",
        ]
        summary = "High-acuity discharge risk. Proactive intervention offers strong cost-avoidance upside."
    elif prob >= 0.35:
        tier = "Moderate"
        actions = [
            "Confirm outpatient follow-up within 14 days",
            "Provide tailored warning-sign & care-plan checklist",
            "Flag for 7-day nurse phone check-in if symptoms persist",
        ]
        summary = "Elevated readmission likelihood. Standard enhanced discharge pathway recommended."
    else:
        tier = "Low"
        actions = [
            "Proceed with standard discharge instructions",
            "Confirm routine primary-care appointment",
        ]
        summary = "Low immediate readmission risk. Focus resources on routine continuity of care."

    return jsonify(
        {
            "readmission_probability_pct": round(prob * 100, 1),
            "threshold": thresh,
            "flagged": bool(prob >= thresh),
            "risk_tier": tier,
            "predicted_los_days": round(pred_los, 1),
            "expected_readmission_cost_usd": expected_cost,
            "readmission_model": meta["best_readmission_model"],
            "los_model": meta["best_los_model"],
            "summary": summary,
            "recommended_actions": actions,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
