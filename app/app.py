
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request


# =====================================================
# 1. INITIALIZE FLASK APPLICATION
# =====================================================

app = Flask(__name__)


# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "logistic_regression_model.joblib"
)

model_artifact = joblib.load(MODEL_PATH)

loaded_pipeline = model_artifact["pipeline"]
loaded_threshold = model_artifact["threshold"]
feature_columns = model_artifact["feature_columns"]


# Find the position of the Delayed class
delayed_index = list(loaded_pipeline.classes_).index("Delayed")


# =====================================================
# 3. REUSABLE HELPER FUNCTIONS
# =====================================================

def validate_record(record):

    if not isinstance(record, dict):
        return ["Input must be a JSON object."]

    missing_features = [
        col for col in feature_columns
        if col not in record
    ]

    if missing_features:
        return missing_features

    return []


def get_prediction_details(probability):

    probability = float(probability)

    # Classification using selected threshold
    predicted_status = (
        "Delayed"
        if probability >= loaded_threshold
        else "On-time"
    )

    # Business risk categorization
    if probability < 0.10:
        risk_category = "Low"

    elif probability < 0.20:
        risk_category = "Moderate"

    else:
        risk_category = "High"

    return {
        "predicted_status": predicted_status,
        "delayed_probability": round(probability, 4),
        "risk_percentage": round(probability * 100, 2),
        "risk_category": risk_category
    }


# =====================================================
# 4. HOME ENDPOINT
# =====================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Government Tender Risk Prediction API",
        "status": "Running"
    }), 200


# =====================================================
# 5. HEALTH CHECK ENDPOINT
# =====================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "api_status": "healthy",
        "model_status": "loaded",
        "expected_features": len(feature_columns),
        "threshold": loaded_threshold
    }), 200


# =====================================================
# 6. SINGLE TENDER PREDICTION
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    # Validate JSON format
    if not isinstance(data, dict):
        return jsonify({
            "error": "Request body must be a valid JSON object."
        }), 400

    # Validate required features
    missing_features = validate_record(data)

    if missing_features:
        return jsonify({
            "error": "Missing required features.",
            "missing_features": missing_features
        }), 400

    try:

        # Convert input into DataFrame
        input_df = pd.DataFrame([data])

        # Keep only model-required features
        input_df = input_df[feature_columns]

        # Generate prediction probability
        probabilities = loaded_pipeline.predict_proba(input_df)

        delayed_probability = probabilities[0][delayed_index]

        # Generate prediction details
        prediction_details = get_prediction_details(
            delayed_probability
        )

        return jsonify({
            "success": True,
            **prediction_details,
            "decision_threshold": loaded_threshold
        }), 200

    except (ValueError, TypeError) as error:

        return jsonify({
            "error": "Invalid feature values.",
            "details": str(error)
        }), 400

    except Exception:

        app.logger.exception("Single prediction failed")

        return jsonify({
            "error": "Internal server error during prediction."
        }), 500


# =====================================================
# 7. BATCH TENDER PREDICTION
# =====================================================

@app.route("/predict/batch", methods=["POST"])
def predict_batch():

    data = request.get_json(silent=True)

    # Validate JSON array
    if not isinstance(data, list) or len(data) == 0:

        return jsonify({
            "error": "Request body must be a non-empty JSON array."
        }), 400

    # Maximum batch size validation
    if len(data) > 100:

        return jsonify({
            "error": "Maximum 100 tender records allowed per request."
        }), 400

    try:

        # Validate each record
        for index, record in enumerate(data):

            missing_features = validate_record(record)

            if missing_features:

                if not isinstance(record, dict):
                    return jsonify({
                        "error": f"Record at index {index} must be a JSON object."
                    }), 400

                return jsonify({
                    "error": f"Missing features in record at index {index}.",
                    "missing_features": missing_features
                }), 400

        # Convert records into DataFrame
        input_df = pd.DataFrame(data)

        # Select model features in correct order
        input_df = input_df[feature_columns]

        # Generate probabilities for all records
        probabilities = loaded_pipeline.predict_proba(input_df)[
            :, delayed_index
        ]

        results = []

        # Generate prediction details for each record
        for index, probability in enumerate(probabilities):

            prediction_details = get_prediction_details(
                probability
            )

            results.append({
                "record_index": index,
                **prediction_details
            })

        # Sort by highest delay probability
        results.sort(
            key=lambda item: item["delayed_probability"],
            reverse=True
        )

        return jsonify({
            "success": True,
            "total_records": len(results),
            "decision_threshold": loaded_threshold,
            "predictions": results
        }), 200

    except (ValueError, TypeError) as error:

        return jsonify({
            "error": "Invalid feature values.",
            "details": str(error)
        }), 400

    except Exception:

        app.logger.exception("Batch prediction failed")

        return jsonify({
            "error": "Internal server error during batch prediction."
        }), 500


# =====================================================
# 8. RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=debug_mode
    )
