# PredictiveAI | Industrial Machine Health Monitoring

A resume-oriented ML engineering demonstration using the supplied AI4I 2020 synthetic predictive-maintenance dataset. This is a working independent upgrade inspired by the uploaded predictive-maintenance-platform repository, not a copy of its original incomplete React application. No API key is required.

## Windows quick start

1. Extract the ZIP. Open the PredictiveAI folder (the folder containing this README) in VS Code.
2. Install Python 3.12 (64-bit), with Python added to PATH.
3. Double-click `start_windows.bat`, or open Command Prompt in VS Code and run:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

4. Open http://127.0.0.1:8000 in Chrome. API docs: http://127.0.0.1:8000/docs
5. Select **New assessment**, enter readings (or choose High-stress example), and click Analyze machine. Try **Batch prediction** using the downloadable sample CSV. View model results and save a PDF report.

The first dependency installation requires Internet access. The model is included; if a Python/scikit-learn version mismatch occurs, train again using the next instructions. Windows installation was not executed in the build environment.

## Retraining and evaluation

From the activated virtual environment, stop the server and run:

```cmd
python -m app.ml
```

This rewrites models/bundle.joblib and models/metrics.json. Start Uvicorn again to load the new bundle. The bundled model is trained with the requirements' scikit-learn and NumPy versions. The server automatically trains if the model file is absent. Only load model artifacts you trust.

- Data: 10,000 synthetic observations, 339 positive failures. 70/15/15 stratified train/validation/test split, random seed 42.
- Remove identifiers and five failure-mode labels from predictors to prevent target leakage.
- Engineer temperature difference, power, and torque per wear; scale numeric data and encode machine type inside each training pipeline.
- Compare logistic regression, random forest, histogram gradient boosting. Select by optimized validation F1; evaluate selected model on held-out test data. Optional XGBoost if installed.
- Exact local Shapley values in model-score space: all 64 coalitions of six raw inputs, using a single training median/mode baseline. Contributions sum to the score minus baseline. This is a baseline-specific additive attribution, not an estimate of causality, and does not require the SHAP package.
- The current dataset does not establish future time-to-failure or remaining useful life. This classifier flags failure conditions from a snapshot of readings. Scores are not calibrated real-world failure probabilities.

## Optional XGBoost and PostgreSQL

```cmd
python -m pip install -r requirements-optional.txt
python -m app.ml
```

The trainer adds XGBoost to the comparison if installed. The bundled version uses scikit-learn models because XGBoost was unavailable in the build runtime. XGBoost was not tested there.

SQLite works without any setup. For optional PostgreSQL, create a database, install psycopg, then set DATABASE_URL before launching Uvicorn:

```cmd
set DATABASE_URL=postgresql://username:password@localhost:5432/predictiveai
python -m uvicorn app.main:app --port 8000
```

The schema is initialized automatically. Existing SQLite records are not migrated. Never commit credentials. PostgreSQL connection path is implemented but not verified with a live PostgreSQL server.

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | Model and database status |
| GET | /api/metrics | Validation comparison and untouched test metrics |
| POST | /api/predict | One machine assessment, saved history, explanation |
| POST | /api/batch | CSV upload with up to 500 records |
| GET | /api/history | Last 100 records (limit up to 500) |
| GET | /api/sample.csv | CSV template |
| GET | /api/report/{id}.pdf | PDF record |
| GET | /docs | Interactive OpenAPI docs |

Sensor JSON and CSV columns: machine_type, air_temperature (K), process_temperature (K), rotational_speed (rpm), torque (Nm), tool_wear (min). Input ranges protect against clearly invalid values but are not industrial operating limits.

## Architecture

```
Browser UI (HTML/CSS/JavaScript)
          |
       FastAPI
       /     \
 ML inference  SQLite / optional PostgreSQL
     |
 scikit-learn pipeline + baseline Shapley
```

Static frontend is intentionally served by FastAPI to remove Node/npm installation and CORS requirements. The submitted original React frontend is not needed. Database persists under data/history.sqlite3 by default.

## Deployment

A Dockerfile is provided. Run `docker build -t predictiveai .` and `docker run --rm -p 8000:8000 -v predictiveai-data:/app/data predictiveai`. Container deployment has not been exercised here. For a public host, add authentication, authorization, rate limiting and secure secrets before exposing history or upload endpoints. Bind to localhost for a private demonstration. Use a persistent volume or PostgreSQL if deploying.

## Tests

```cmd
python -m pip install httpx
python -m unittest discover -s tests -v
```

Smoke suite covers root/static routes, health, metrics, successful prediction, Shapley additivity, validation, PDF, CSV upload, and SQLite history. Test requests add sample assessments to whichever database is configured; use the local demo database. Delete data/history.sqlite3 while stopped to clear demo records.

## Resume (after personal implementation and verification)

**PredictiveAI | Industrial Machine Health Monitoring** — Python, Scikit-learn, FastAPI, SQL, JS

- Designed a reproducible, leakage-aware pipeline for industrial fault classification using 10,000 synthetic AI4I observations; compared three ML models with stratified train/validation/test evaluation.
- Built a REST service and interactive dashboard for individual and batch assessments, exact baseline Shapley explanations, persistent prediction history and downloadable PDF reports.
- Selected histogram gradient boosting using validation F1 and measured 0.804 F1, 0.843 recall and 0.980 ROC-AUC on a held-out 1,500-record test split.

Only claim work you can explain and have personally reviewed, adapted and verified. Keep attribution and do not present synthetic data as real factory validation.

## Credits and limitations

- Dataset: S. Matzka, AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI 10.24432/C5HS5C, CC BY 4.0. https://archive.ics.uci.edu/dataset/601/ai4i
- Reference project: Muzammil Ahmed, predictive-maintenance-platform, https://github.com/muzammilahmed321/predictive-maintenance-platform. Original README describes an MIT license; this independent implementation does not bundle the original code.
- This demonstration is not validated for real industrial safety or maintenance decisions. Verify alerts through physical inspection and established engineering procedures.
