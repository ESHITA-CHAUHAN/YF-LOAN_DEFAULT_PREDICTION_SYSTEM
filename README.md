# Loan Default Prediction System

This project trains a Random Forest model on loan data, serves predictions through a Flask app, and includes visual analytics for reporting and demos.

## Features

- Machine learning pipeline using six high-signal borrower features.
- Flask backend with `/predict`, `/health`, and `/metadata` endpoints.
- Frontend for real-time scoring, confidence display, and feature-importance insights.
- EDA and evaluation plots saved under `reports/`.
- Sample holdout predictions saved under `data/test_sample_predictions.csv`.

## Project Structure

```text
YF-LOAN_DEFAULT_PREDICTION_SYSTEM/
|- app.py
|- train_model.py
|- eda_analysis.py
|- config.py
|- templates/
|- static/
|- reports/
|- data/
|- requirements.txt
`- README.md
```

## Setup

1. Create a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Add the dataset file at the project root as `Loan_default.csv`.

3. Train the model and generate evaluation outputs.

```bash
python train_model.py
```

This creates:

- `loan_model.pkl`
- `model_metadata.json`
- `reports/model/confusion_matrix.png`
- `reports/model/roc_curve.png`
- `data/test_sample_predictions.csv`

4. Generate the EDA charts.

```bash
python eda_analysis.py
```

5. Run the web app.

```bash
flask --app app run
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Notes

- The raw dataset file `Loan_default.csv` is intentionally excluded from git.
- Run `train_model.py` before starting the Flask app, or `app.py` will fail because `loan_model.pkl` is required.
- The repository includes generated reports and sample predictions for demonstration purposes.
