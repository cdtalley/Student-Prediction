# Student Prediction Analytics Platform

## In plain language

This is a student-retention and lead-scoring project. An earlier version of the lead model looked perfect because it used columns that exist only after enrollment. The write-up below is about removing that leak. The 0.81 test AUC on Drake Talley's CV is Collegis Education client work. It is not a score printed by this repository's synthetic run.

Who it is for: reviewers of the leakage fix and the API shape.

How it works:

1. Features are built from columns that would exist before the outcome.
2. A model scores risk.
3. A small API exposes a health check and the scoring route.

Quickstart:

```bash
python -m venv .venv && source .venv/bin/activate
pip install pytest fastapi httpx pandas numpy scikit-learn
pytest tests/test_api.py -q
```

Limits: demo tables are not Collegis records.


A comprehensive machine learning platform for predicting student retention and lead scoring, built with production-ready code and best practices.

## Project Overview

This project addresses two critical business problems in higher education:

1. **Student Retention Prediction**: Predicts which students are at risk of dropping out, with models for both early-semester (beginning of term) and mid-semester (midway through) predictions. This enables proactive intervention and resource allocation.

2. **Lead Scoring**: Predicts which prospective students (leads) are most likely to enroll, integrating web analytics (GA4) and CRM data despite incomplete join coverage. SIS records define the enrollment label and are not used as features.

## Architecture

```
Student Prediction/
├── api/
│   └── main.py                # FastAPI REST API (data pipeline, models, score bands)
├── src/
│   ├── data_generation.py     # Synthetic data generation with realistic patterns
│   ├── feature_engineering.py # Feature engineering pipelines
│   ├── models.py              # XGBoost, LightGBM, ensemble models
│   └── train.py               # Training script with validation
├── web/                       # Next.js 14 dashboard (primary UI)
│   ├── src/
│   │   ├── app/               # Pages and layout
│   │   ├── components/        # Stakeholder dashboard, data pipeline, model viz
│   │   └── lib/               # API helpers
│   └── package.json
├── scripts/
│   ├── superset_provision.py  # Apache Superset dashboard provisioning via API
│   └── load_data_for_superset.py # ETL for Superset SQLite
├── data/                      # Generated CSVs (created by train.py)
├── models/                    # Trained .pkl files (created by train.py)
├── config.yaml                # Configuration
├── run.ps1                    # One-click start (Windows)
└── requirements.txt
```

## Quick Start

### Installation

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### Generate Data and Train Models

```bash
# From project root, with PYTHONPATH set
# Windows PowerShell:
$env:PYTHONPATH = (Get-Location).Path
python src/train.py

# Or run.ps1 will auto-train if data is missing
.\run.ps1
```

This will:
- Generate synthetic datasets for retention and lead scoring
- Train early-semester retention model (15 features)
- Train mid-semester retention model (24 features)
- Train lead scoring ensemble model (XGB+LGB, 20 pre-enrollment features)
- Save models to `models/` directory

### Launch Full Stack

```bash
# Terminal 1: FastAPI backend
$env:PYTHONPATH = (Get-Location).Path
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Next.js dashboard
cd web && npm install && npm run dev
```

Open **http://localhost:3000** for the stakeholder dashboard. For Apache Superset BI dashboards, see Docker setup below.

## Features

### Student Retention Models

**Early Semester Model**
- Uses data available at the beginning of the semester
- 15 features including demographics, academic preparation, and early engagement
- Enables proactive intervention before problems escalate

**Mid-Semester Model**
- Enhanced predictions using mid-semester performance data
- 24 features including GPA trends, engagement changes, and support utilization
- More accurate predictions with additional context

**Key Features:**
- Handles missing exit dates (realistic data quality issue)
- Addresses class imbalance with SMOTE, applied to training data only (after the split)
- Cross-validation for robust performance estimates
- SHAP values for model interpretability

### Lead Scoring Model

**Multi-Source Integration**
- GA4 web analytics (100% coverage)
- CRM marketing data (70% coverage - realistic join issue)
- SIS academic data (15% coverage - only enrolled students; used to build the label, **never as a model input**, see [Leakage found and fixed](#-leakage-found-and-fixed))

**Ensemble Approach**
- XGBoost + LightGBM weighted ensemble
- Handles missing data from incomplete joins
- Feature engineering across all sources

**Key Features:**
- Engagement scoring from web behavior
- Marketing touchpoint analysis
- Marketing responsiveness and CRM engagement ratios
- Cross-source feature alignment

## Model Performance

Measured by running `python src/train.py` on the bundled synthetic data (seed 42, 80/20 stratified split, test set kept at the natural class balance; CV is 5-fold on the training portion with SMOTE applied inside each fold).

| Model | Features | Test AUC | CV AUC (mean ± sd) | Test AP | Precision / recall / F1 @ 0.5 |
|---|---|---|---|---|---|
| Retention, early semester | 15 | **0.735** | 0.730 ± 0.007 | 0.620 | 0.60 / 0.53 / 0.56 |
| Retention, mid semester | 24 | **0.746** | 0.738 ± 0.007 | 0.655 | 0.62 / 0.51 / 0.56 |
| Lead scoring (XGBoost + LightGBM) | 20 | **0.780** | 0.770 ± 0.012 | 0.418 | 0.52 / 0.22 / 0.31 |

Base rates: 37.6% of students withdraw; 15% of leads enroll (so a random model has AP of about 0.376 and 0.15). The data is synthetic. The retention signal comes from the generator's risk factors, and the lead signal is a deliberately designed relationship between pre-enrollment engagement and enrollment, so these numbers show the pipeline recovers a known pattern without cheating. They are not a claim about real admissions or retention performance.

## Leakage found and fixed

An earlier version of this repo reported a lead-scoring AUC of 1.000 and retention AUCs of 0.83 and 0.85. None of those numbers were real. The model wasn't broken; the features and the split were. (Same story as [The Model Wasn't Broken. The Features Were.](https://medium.com/@cdraket/the-model-wasnt-broken-the-features-were-ee15ec1ce485) ) Three problems:

1. **Post-outcome features in the lead model.** SIS records (GPA, test score, application days, recommendation letters, aid flags) exist only for leads who already enrolled. The model was fed those fields, plus a `has_sis_data` flag and four features derived from them. A missing SIS record meant "did not enroll", so the label was readable straight off the inputs: test AUC 1.000, cross-validation 1.000 with zero variance. That is a post-outcome and target-proxy leak, the same class as an `exit_date` that is only filled in after a customer leaves.
2. **Resampling before the split.** SMOTE was run on the full dataset and the train/test split and cross-validation happened afterward. Synthetic minority rows interpolated from test-set neighbors ended up in training, and the test set was artificially balanced. This inflated both retention models by roughly 0.1 AUC.
3. **Early stopping on the test set** (lead model), which tuned the model on the data it was scored on.

**The fix:** the lead model now uses only web-analytics and CRM features, which are available before a lead enrolls (20 features, down from 31). SIS data is kept only to build the label. Every model splits first, imputes with training medians, and applies SMOTE to training data only, including inside each cross-validation fold and the Optuna tuning loop. Early stopping against the test set is gone.

**What it showed.** With the leak removed, the lead model dropped from 1.000 to 0.483 AUC, which is chance. The old data generator had picked enrolled leads at random, so no pre-enrollment feature carried any signal and the 1.000 came entirely from the leak. The generator now draws enrollment from pre-enrollment engagement and CRM signals plus heavy noise (strength fixed up front, not tuned to a target metric), and the table above is the result.

| | Before | After |
|---|---|---|
| Lead scoring test AUC | 1.000 (CV 1.000 ± 0.000) | 0.780 (CV 0.770 ± 0.012) |
| Retention early test AUC | 0.832 (CV 0.821) | 0.735 (CV 0.730) |
| Retention mid test AUC | 0.847 (CV 0.841) | 0.746 (CV 0.738) |

Average precision before and after is not directly comparable: the old test set was artificially balanced to 50% positives, the new one keeps the real 37.6% and 15% base rates. Remaining caveats: Optuna tuning (`TUNE=1`) selects hyperparameters on data that includes the final test rows, and feature scalings such as `age_normalized` use full-dataset statistics. Neither touches labels, but a production version should fit them on training data only.

## Next.js Web Interface

A sleek, dark-themed Next.js dashboard with comprehensive data pipeline visualizations:

```bash
# Terminal 1: Start FastAPI backend
cd "Student Prediction"
$env:PYTHONPATH = (Get-Location).Path
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Start Next.js frontend
cd web
npm install
npm run dev
```

Open **http://localhost:3000** for the web interface.

### Web Dashboard Sections

1. **Retention Data Pipeline** — Stats, missing data rates, feature distributions, correlation matrix
2. **Lead Scoring Data Pipeline** — Join coverage (GA4→CRM→SIS), traffic sources, distributions
3. **Retention Feature Engineering** — Pipeline steps, transformations, early vs mid features
4. **Lead Feature Engineering** — Merge strategy, missing data handling
5. **Retention Models** — Early/mid AUC, feature importance, **A/B/C/D risk bands with interventions**
6. **Lead Scoring Model** — AUC, top features, **A/B/C/D lead bands with interventions**

### Score Bands & Interventions

Both retention and lead scoring use ABCD bands with specific actions:
- **Retention**: A=Critical → phone+meeting, B=High → phone+advisor, C=Medium → email, D=Low → monitor
- **Leads**: A=Hot → priority call, B=Warm → phone+email, C=Cool → nurture, D=Cold → low touch

## Apache Superset (BI Dashboards)

Optional Docker-based Superset for executive dashboards:

```bash
docker-compose -f docker-compose.superset.yml up -d
python scripts/superset_provision.py   # loads data + provisions (deletes old datasets)
```

Login: `admin` / `admin` → **Executive Dashboard**

## Cloud (Optional)

- **BigQuery**: Set `DATA_SOURCE=bigquery` and `GCP_PROJECT` to load from BigQuery instead of CSV.
- **Cloud Run**: `gcloud run deploy` with the included Dockerfile.
- See [CLOUD.md](CLOUD.md) for BigQuery setup and Cloud Functions/Run deploy.

## Streamlit Dashboard (Legacy)

The Streamlit dashboard (`streamlit run dashboard.py`) includes:

1. **Student Retention Section**
   - Early and mid-semester risk assessments
   - Risk score distributions
   - Feature importance visualizations
   - Individual student risk calculator
   - Actionable recommendations

2. **Lead Scoring Section**
   - Enrollment probability scores
   - Score distributions by enrollment status
   - Data source coverage analysis
   - Feature importance rankings

3. **Model Performance**
   - Cross-validation metrics
   - ROC curves
   - Classification reports

4. **Data Overview**
   - Dataset summaries
   - Missing data analysis
   - Statistical summaries

## Configuration

Edit `config.yaml` to adjust:
- Dataset sizes
- Missing data rates
- Model parameters
- File paths

## Data Quality Considerations

This project addresses real-world data challenges:

1. **Missing Exit Dates**: 35% of withdrawn students lack exit dates
2. **Incomplete Joins**: CRM data covers only 70% of leads
3. **Post-outcome SIS Data**: Only enrolled students have SIS records, so they are excluded from lead features
4. **Class Imbalance**: Low enrollment rates (15%) and withdrawal rates

All models handle these issues through:
- Missing value imputation
- Feature engineering for missing data indicators
- SMOTE for class imbalance, fit on training folds only
- Split-first validation (no resampling, early stopping or imputation fit on test data)

## Technical Stack

- **ML Frameworks**: XGBoost, LightGBM, scikit-learn
- **API**: FastAPI, REST endpoints
- **Frontend**: Next.js 14, React, TypeScript
- **BI Dashboards**: Apache Superset (Docker), API-provisioned charts
- **Visualization**: Plotly, Recharts
- **Interpretability**: SHAP values
- **Data Processing**: pandas, numpy
- **Validation**: Cross-validation, stratified splits

## Best Practices Implemented

- Proper train/validation/test splits
- Cross-validation for robust metrics
- Handling class imbalance
- Feature engineering pipelines
- Model interpretability (SHAP)
- Production-ready code structure
- Configuration management
- Comprehensive documentation
- Interactive visualization dashboard

## Use Cases

1. **Early Intervention**: Identify at-risk students at semester start
2. **Resource Allocation**: Prioritize coaching and support services
3. **Marketing Optimization**: Focus on high-quality leads
4. **Enrollment Planning**: Forecast enrollment from lead pipeline

## License

This is a portfolio project demonstrating data science and ML engineering capabilities.
