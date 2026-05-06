from __future__ import annotations

import json
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

from config import (
    DEFAULT_DECISION_THRESHOLD,
    DISPLAY_FEATURE_LABELS,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
)

NUMERIC_FIELDS = NUMERIC_FEATURES
REQUIRED_FIELDS = NUMERIC_FIELDS

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Please run train_model.py before starting the server."
        )
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def load_metadata():
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text())


pipeline = load_model()
metadata = load_metadata()
decision_threshold = metadata.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)


@app.route("/")
def home():
    return render_template(
        "index.html",
        feature_labels=[
            {"name": key, "label": DISPLAY_FEATURE_LABELS[key]}
            for key in NUMERIC_FIELDS
        ],
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/metadata")
def metadata_endpoint():
    if not metadata:
        return jsonify({"message": "Metadata unavailable. Train the model first."}), 404
    return jsonify(metadata)


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)

    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    formatted_row = {}
    try:
        for field in NUMERIC_FIELDS:
            formatted_row[field] = [float(payload[field])]
    except (ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input type: {exc}"}), 400

    input_df = pd.DataFrame(formatted_row)

    proba = pipeline.predict_proba(input_df)[0]
    default_prob = float(proba[1])
    prediction = int(default_prob >= decision_threshold)
    confidence = default_prob if prediction == 1 else float(proba[0])

    feature_importance = metadata.get("feature_importance", [])

    return jsonify(
        {
            "prediction": "Default" if prediction == 1 else "No Default",
            "confidence": round(confidence * 100, 2),
            "message": f"Threshold set at {decision_threshold:.2f} to improve minority-class recall.",
            "feature_importance": [
                {"feature": item["feature"], "value": round(item["importance"], 5)}
                for item in feature_importance[:15]
            ],
        }
    )


if __name__ == "__main__":
    app.run(debug=True)

