# Quick Start Guide

## Step 1: Setup Environment

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Generate Data and Train Models

```bash
python src/train.py
```

This will:
- Generate synthetic datasets (10,000 students for retention, 15,000 leads for scoring)
- Train early-semester retention model
- Train mid-semester retention model  
- Train lead scoring ensemble model
- Save all models to `models/` directory

**Expected runtime**: 2-5 minutes depending on your machine

**Expected output**:
```
TRAINING STUDENT RETENTION MODELS
============================================================
Generating retention data...
Data shape: (25000, 25)
Withdrawal rate: 45.23%

------------------------------------------------------------
EARLY SEMESTER MODEL
------------------------------------------------------------
Features: 15
Training samples: 10000

Cross-validation AUC: 0.7296 (±0.0067)
Test AUC: 0.7354
Test AP: 0.6202
Model saved to models/retention_early_model.pkl

------------------------------------------------------------
MID-SEMESTER MODEL
------------------------------------------------------------
Features: 24
Training samples: 10000

Cross-validation AUC: 0.7381 (±0.0069)
Test AUC: 0.7463
Test AP: 0.6547
Model saved to models/retention_mid_model.pkl
```

## Step 3: Launch Dashboard

```bash
# Terminal 1: Start FastAPI backend
$env:PYTHONPATH = (Get-Location).Path
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Start Next.js frontend
cd web
npm install
npm run dev
```

Open **http://localhost:3000** for the stakeholder dashboard.

## Troubleshooting

### Import Errors
If you get import errors, make sure:
1. Virtual environment is activated
2. All dependencies are installed: `pip install -r requirements.txt`
3. You're running commands from the project root directory

### Model Not Found Errors
If dashboard says models not found:
1. Make sure you ran `python src/train.py` first
2. Check that `models/` directory contains `.pkl` files

### Data Generation Issues
If data generation fails:
1. Ensure you have write permissions in the project directory
2. `train.py` creates `data/` and `models/` automatically

## Next Steps

1. **Explore the Dashboard**: Navigate through different sections
2. **Try Individual Predictions**: Use the "Individual Prediction" tab to test the models
3. **Review Code**: Check out `src/` directory to understand the implementation
4. **Customize**: Edit `config.yaml` to adjust dataset sizes or model parameters

## Project Structure

```
Student Prediction/
├── api/main.py            # FastAPI REST API
├── src/                   # ML pipeline
│   ├── data_generation.py
│   ├── feature_engineering.py
│   ├── models.py
│   └── train.py
├── web/                   # Next.js dashboard
├── scripts/               # Superset provisioning
├── config.yaml
├── requirements.txt
└── README.md
```

## For Portfolio/Resume

See `RESUME_GUIDE.md` for:
- Resume bullet points
- Interview talking points
- LinkedIn post template
- Portfolio presentation tips
