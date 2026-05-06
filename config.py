from __future__ import annotations

from pathlib import Path

DATA_PATH = Path("Loan_default.csv")
MODEL_PATH = Path("loan_model.pkl")
METADATA_PATH = Path("model_metadata.json")
REPORTS_DIR = Path("reports")
EDA_PLOTS_DIR = REPORTS_DIR / "eda"
MODEL_PLOTS_DIR = REPORTS_DIR / "model"
SAMPLE_PREDICTIONS_PATH = Path("data/test_sample_predictions.csv")
DEFAULT_DECISION_THRESHOLD = 0.5

TARGET_COL = "Default"

# Model uses a compact, high-signal subset requested by the user
NUMERIC_FEATURES = [
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "DTIRatio",
    "NumCreditLines",
]

DISPLAY_FEATURE_LABELS = {
    "Income": "Annual Income",
    "LoanAmount": "Loan Amount",
    "CreditScore": "Credit Score",
    "MonthsEmployed": "Months Employed",
    "DTIRatio": "Debt-to-Income Ratio",
    "NumCreditLines": "Number of Previous Loans",
}


