"""Step 3: Exploratory Data Analysis (EDA) & Target-Aware Visualizations.

Covers Task 3 of the project guidelines (univariate, bivariate, multivariate,
groupby, pivot tables, correlation analysis) AND supports ML feature selection.

Generates 8 distinct visualizations in outputs/figures/:
  01_target_pie_and_los_hist.png      (Subplots: Pie Chart + Histogram)
  02_readmission_by_age_bar.png       (Bar Plot)
  03_readmission_by_diagnosis_bar.png (Horizontal Bar Plot)
  04_prior_visits_line_trend.png      (Line Chart)
  05_los_by_admission_boxplot.png     (Box Plot)
  06_meds_vs_labs_scatter.png         (Scatter Plot)
  07_age_x_inpatient_heatmap.png      (Pivot Heatmap)
  08_numeric_correlation_heatmap.png  (Correlation Matrix Heatmap)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "hospital_ml_ready.csv"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.facecolor": "white", "axes.titlesize": 12, "axes.titleweight": "bold"})


def export_tables(df: pd.DataFrame) -> None:
    """Export groupby KPIs, pivot tables, and correlation matrix for report & ML."""
    # Groupby primary diagnosis
    diag_tbl = (
        df.groupby("diag_1_group")
        .agg(
            encounters=("encounter_id", "count"),
            readmitted_30d_rate_pct=("readmitted_30d", lambda s: round(s.mean() * 100, 2)),
            avg_los_days=("time_in_hospital", lambda s: round(s.mean(), 2)),
            avg_medications=("num_medications", lambda s: round(s.mean(), 2)),
            avg_lab_procedures=("num_lab_procedures", lambda s: round(s.mean(), 2)),
        )
        .sort_values("readmitted_30d_rate_pct", ascending=False)
    )
    diag_tbl.to_csv(TABLES_DIR / "03_diagnosis_summary.csv")

    # Pivot table: age bracket x admission type -> 30-day readmission %
    pivot = (
        df.pivot_table(
            index="age",
            columns="admission_type_label",
            values="readmitted_30d",
            aggfunc="mean",
        )
        * 100
    ).round(2)
    pivot.to_csv(TABLES_DIR / "03_pivot_age_x_admission_readmit.csv")

    # Statistical summary of key numeric features
    num_cols = [
        "age_midpoint", "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
        "total_prior_visits", "number_diagnoses", "med_changes_count", "readmitted_30d",
    ]
    df[num_cols].describe().round(3).to_csv(TABLES_DIR / "03_numeric_stats.csv")

    # Target correlation (guides ML feature selection)
    corr_with_target = (
        df[num_cols].corr()["readmitted_30d"].sort_values(ascending=False).round(4)
    )
    corr_with_target.to_csv(TABLES_DIR / "03_target_correlations.csv")

    kpis = {
        "total_encounters": int(len(df)),
        "unique_patients": int(df["patient_nbr"].nunique()),
        "readmitted_30d_rate_pct": round(float(df["readmitted_30d"].mean() * 100), 2),
        "avg_length_of_stay_days": round(float(df["time_in_hospital"].mean()), 2),
        "median_length_of_stay_days": round(float(df["time_in_hospital"].median()), 2),
        "avg_medications": round(float(df["num_medications"].mean()), 2),
        "avg_lab_procedures": round(float(df["num_lab_procedures"].mean()), 2),
        "top_risk_diagnosis": str(diag_tbl.index[0]),
        "top_risk_diagnosis_rate_pct": float(diag_tbl["readmitted_30d_rate_pct"].iloc[0]),
    }
    (TABLES_DIR / "03_kpi_summary.json").write_text(json.dumps(kpis, indent=2), encoding="utf-8")


def generate_eda_charts(df: pd.DataFrame) -> None:
    # 01. Subplots: Pie chart of 3-class readmitted + Histogram of Length of Stay
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    counts = df["readmitted"].value_counts()
    axes[0].pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=["#0D9488", "#D97706", "#E05A47"],
        wedgeprops={"edgecolor": "white", "linewidth": 1.4},
    )
    axes[0].set_title("Readmission Outcome Distribution (ML Target)")

    sns.histplot(df["time_in_hospital"], bins=14, kde=True, color="#1E3A5F", ax=axes[1])
    axes[1].axvline(df["time_in_hospital"].mean(), color="#E05A47", linestyle="--",
                    label=f"Mean: {df['time_in_hospital'].mean():.2f} days")
    axes[1].set_title("Length of Stay Distribution (Days)")
    axes[1].set_xlabel("Days in Hospital")
    axes[1].set_ylabel("Encounter Count")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_target_pie_and_los_hist.png", dpi=140)
    plt.close(fig)

    # 02. Bar Plot: 30-Day Readmission Rate by Age Bracket
    age_order = sorted(df["age"].unique())
    age_rate = df.groupby("age")["readmitted_30d"].mean().reindex(age_order) * 100
    plt.figure(figsize=(9.5, 4.8))
    bars = plt.bar(age_rate.index, age_rate.values, color="#1E3A5F")
    plt.axhline(df["readmitted_30d"].mean() * 100, color="#E05A47", linestyle="--",
                label=f"Overall Avg ({df['readmitted_30d'].mean()*100:.1f}%)")
    for b, v in zip(bars, age_rate.values):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}%", ha="center", fontsize=8.5)
    plt.title("30-Day Readmission Rate by Age Group")
    plt.xlabel("Age Bracket")
    plt.ylabel("Readmission Rate (%)")
    plt.xticks(rotation=25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_readmission_by_age_bar.png", dpi=140)
    plt.close()

    # 03. Horizontal Bar Plot: 30-Day Readmission Rate by Primary Diagnosis Group
    diag = (
        df.groupby("diag_1_group")
        .agg(n=("encounter_id", "count"), rate=("readmitted_30d", lambda s: s.mean() * 100))
        .sort_values("rate", ascending=True)
    )
    plt.figure(figsize=(9.5, 5.2))
    bars = plt.barh(diag.index, diag["rate"], color="#E05A47")
    for b, (_, row) in zip(bars, diag.iterrows()):
        plt.text(b.get_width() + 0.2, b.get_y() + b.get_height() / 2,
                 f"{row['rate']:.1f}% (n={int(row['n']):,})", va="center", fontsize=8.5)
    plt.xlim(0, diag["rate"].max() + 4.2)
    plt.title("30-Day Readmission Rate by Primary Diagnosis Group (ICD-9)")
    plt.xlabel("30-Day Readmission Rate (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_readmission_by_diagnosis_bar.png", dpi=140)
    plt.close()

    # 04. Line Chart: Readmission Rate vs Prior Inpatient Visits
    df_tmp = df.copy()
    df_tmp["inpatient_cap"] = df_tmp["number_inpatient"].clip(upper=6)
    line_stats = df_tmp.groupby("inpatient_cap")["readmitted_30d"].mean() * 100
    labels = [str(i) if i < 6 else "6+" for i in line_stats.index]
    plt.figure(figsize=(8.8, 4.8))
    plt.plot(labels, line_stats.values, marker="o", linewidth=2.5, markersize=8, color="#0D9488")
    for x, y in zip(labels, line_stats.values):
        plt.text(x, y + 0.9, f"{y:.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.title("30-Day Readmission Risk Escalates with Prior Inpatient Visits")
    plt.xlabel("Number of Prior Inpatient Visits (Past Year)")
    plt.ylabel("30-Day Readmission Rate (%)")
    plt.ylim(0, max(line_stats.values) + 6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_prior_visits_line_trend.png", dpi=140)
    plt.close()

    # 05. Box Plot: Length of Stay by Admission Type (top 4 types)
    top_types = ["Emergency", "Urgent", "Elective", "Trauma Center"]
    df_box = df[df["admission_type_label"].isin(top_types)]
    plt.figure(figsize=(9, 4.8))
    sns.boxplot(data=df_box, x="admission_type_label", y="time_in_hospital",
                hue="readmitted_30d", palette=["#0D9488", "#E05A47"], showfliers=False)
    plt.title("Length of Stay by Admission Type & 30-Day Readmission")
    plt.xlabel("Admission Type")
    plt.ylabel("Days in Hospital")
    plt.legend(title="Readmitted <30d", labels=["No (0)", "Yes (1)"])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_los_by_admission_boxplot.png", dpi=140)
    plt.close()

    # 06. Scatter Plot (sampled for readability): Medications vs Lab Procedures
    sample = df.sample(n=min(3000, len(df)), random_state=42)
    plt.figure(figsize=(9, 5.2))
    sns.scatterplot(
        data=sample,
        x="num_lab_procedures",
        y="num_medications",
        hue="readmitted_30d",
        palette={0: "#2563EB", 1: "#E05A47"},
        alpha=0.45,
        s=28,
    )
    plt.title("Medications vs Lab Procedures (Colored by 30-Day Readmission)")
    plt.xlabel("Number of Lab Procedures")
    plt.ylabel("Number of Medications")
    plt.legend(title="Readmitted <30d")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_meds_vs_labs_scatter.png", dpi=140)
    plt.close()

    # 07. Multivariate Heatmap: Age Group x Prior Inpatient Visits -> Readmission %
    df_tmp["inpatient_bin"] = df_tmp["number_inpatient"].apply(lambda x: str(x) if x < 4 else "4+")
    hm = (
        df_tmp.pivot_table(
            index="age", columns="inpatient_bin", values="readmitted_30d", aggfunc="mean"
        )
        * 100
    )
    col_order = [c for c in ["0", "1", "2", "3", "4+"] if c in hm.columns]
    hm = hm.reindex(index=age_order, columns=col_order)
    plt.figure(figsize=(8.8, 5.6))
    sns.heatmap(hm, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.4,
                cbar_kws={"label": "Readmission Rate (%)"})
    plt.title("Multivariate Risk Heatmap: Age Bracket × Prior Inpatient Visits (%)")
    plt.xlabel("Prior Inpatient Visits")
    plt.ylabel("Age Bracket")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_age_x_inpatient_heatmap.png", dpi=140)
    plt.close()

    # 08. Correlation Matrix Heatmap (guides ML feature selection & checks multicollinearity)
    corr_cols = [
        "age_midpoint", "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
        "total_prior_visits", "number_diagnoses", "med_changes_count", "readmitted_30d",
    ]
    corr = df[corr_cols].corr()
    plt.figure(figsize=(10.2, 8.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                linewidths=0.4, annot_kws={"size": 8})
    plt.title("Feature Correlation Matrix (Numeric Predictors & ML Target)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_numeric_correlation_heatmap.png", dpi=140)
    plt.close()


def main() -> None:
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {CLEAN_CSV}. Run `python src/02_preprocessing.py` first."
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV, low_memory=False)
    export_tables(df)
    generate_eda_charts(df)

    print(f"[DONE] Exported summary tables to: {TABLES_DIR}")
    print(f"[DONE] Generated 8 EDA charts in:  {FIG_DIR}")


if __name__ == "__main__":
    main()
