Hospital Data Analytics & ML Final Project (VS Code Ready)

Built to satisfy every requirement of the Data Analytics Final Project Guidelines (50/50 marks) while integrating Machine Learning in every stage using the real public UCI Diabetes 130-US Hospitals (1999–2008) dataset (101,766 real encounters, 50 columns).

VS Code Folder Structure
text
hospital-data-analytics-ml/
├── .vscode/
│ ├── settings.json # Points VS Code to .venv & sets notebook root
│ └── extensions.json # Recommended Python, Jupyter, CSV, SQLite extensions
├── data/
│ ├── raw/
│ │ └── diabetic_data.csv # Downloaded automatically by 01_data_loader.py (Submission Req #1)
│ ├── processed/
│ │ └── hospital_ml_ready.csv # Cleaned & feature-engineered ML dataset
│ └── hospital_ml.db # SQLite database (raw_encounters, clean_encounters)
├── src/
│ ├── **init**.py
│ ├── 01_data_loader.py # Fetches UCI data + schema/null/ML target audit
│ ├── 02_preprocessing.py # Cleaning, expired/hospice filter, ICD-9 grouping & ML features
│ ├── 03_eda_visualizer.py # Pivot tables, correlations & 8 EDA charts
│ ├── 04_ml_pipeline.py # Patient-split ML (LR, RF, XGBoost + LOS regressor)
│ ├── 05_model_explainability.py # 5 ML charts (ROC, PR, CM, Importance, LOS) + fairness audit
│ └── 06_predict_app.py # Flask dashboard + live /api/predict inference server
├── notebooks/
│ └── Hospital_Analytics_ML_Final.ipynb # Main submission notebook (Submission Req #2, 13 charts, 6 insights)
├── models/ # Generated after running 04_ml_pipeline.py
├── outputs/
│ ├── figures/ # 13 PNG charts (exceeds 10+ requirement)
│ ├── tables/ # Audit JSON, KPIs, pivot tables, subgroup audit CSV
│ └── reports/ # ml_metrics_summary.json
├── requirements.txt # Python EDA + ML dependencies
└── README.md
How to Run in VS Code
Open VS Code -> File -> Open Folder... -> select hospital-data-analytics-ml.
Open the integrated terminal (Ctrl + `) and set up the virtual environment:
powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Run the modular ML pipeline step by step:
powershell
python src/01_data_loader.py
python src/02_preprocessing.py
python src/03_eda_visualizer.py
python src/04_ml_pipeline.py
python src/05_model_explainability.py
python src/06_predict_app.py
Open http://127.0.0.1:5000 for the interactive ML dashboard & live predictor.
For your final submission, open notebooks/Hospital_Analytics_ML_Final.ipynb in VS Code, select the .venv kernel, click Run All, verify every output renders cleanly, and submit both:
data/raw/diabetic_data.csv
notebooks/Hospital_Analytics_ML_Final.ipynb

Manual CSV alternative: If you download diabetic_data.csv directly from Kaggle instead of letting ucimlrepo fetch it from UCI, place it at data/raw/diabetic_data.csv and skip straight to 01_data_loader.py (it auto-detects the existing file).
