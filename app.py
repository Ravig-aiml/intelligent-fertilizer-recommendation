"""
Flask API & Dashboard Server for:
Intelligent Fertilizer Recommendation Based on Soil and Crop Condition
Domain: Agriculture and Smart Farming
"""

from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

from agronomy_profiles import (
    CROP_PROFILES,
    CROP_TYPES,
    FERTILIZER_CLASSES,
    FERTILIZER_METADATA,
    SOIL_RETENTION,
    SOIL_TYPES,
)
from ml_engine import MODEL_KEYS, SmartFarmingMLEngine

BASE_DIR = Path(__file__).resolve().parent
DIST_DIR = BASE_DIR / "static" / "dist"

app = Flask(__name__, static_folder=str(DIST_DIR), static_url_path="")
engine = SmartFarmingMLEngine(BASE_DIR)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/api/overview", methods=["GET"])
def api_overview():
    return jsonify({
        "project": {
            "domain": "Agriculture and Smart Farming",
            "title": "Intelligent Fertilizer Recommendation Based on Soil and Crop Condition",
            "problem_statement": "Recommend Suitable Fertilizer Based on Soil Nutrient Levels and Crop Requirements",
            "inputs_conceptual": ["Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "pH", "Rainfall"],
            "input_features": [
                {"name": "N", "label": "Nitrogen (N)", "unit": "mg/kg", "min": 0, "max": 145, "step": 1},
                {"name": "P", "label": "Phosphorus (P)", "unit": "mg/kg", "min": 4, "max": 145, "step": 1},
                {"name": "K", "label": "Potassium (K)", "unit": "mg/kg", "min": 5, "max": 205, "step": 1},
                {"name": "Temperature", "label": "Temperature", "unit": "°C", "min": 10, "max": 44, "step": 0.5},
                {"name": "Humidity", "label": "Humidity", "unit": "%", "min": 15, "max": 98, "step": 0.5},
                {"name": "pH", "label": "pH", "unit": "pH", "min": 4.0, "max": 9.0, "step": 0.1},
                {"name": "Rainfall", "label": "Rainfall", "unit": "mm", "min": 20, "max": 300, "step": 1},
                {"name": "Soil Type", "label": "Soil Type", "unit": "category"},
                {"name": "Crop Type", "label": "Crop Type", "unit": "category"},
            ],
            "output_conceptual": "Fertilizer or Nutrients Recommendation",
            "output_target_name": "Fertilizer Name / Nutrient Class",
            "fertilizer_classes": FERTILIZER_CLASSES,
            "candidate_models": MODEL_KEYS,
            "research_directions": [
                "Compare recommendation accuracy across Decision Tree, Random Forest, KNN, and SVM",
                "Explain the contribution of each soil and climate parameter",
                "Scale N, P, K and continuous features before training KNN and SVM",
                "Compare feature importance across tree-based vs. distance-based models",
                "Leverage Crop Recommendation dataset for integrated Crop Selection",
            ],
        },
        "options": {
            "soil_types": SOIL_TYPES,
            "crop_types": CROP_TYPES,
            "models": MODEL_KEYS,
            "soil_retention": SOIL_RETENTION,
            "crop_profiles": CROP_PROFILES,
            "fertilizer_metadata": FERTILIZER_METADATA,
        },
        "analytics": engine.analytics,
    })


@app.route("/api/predict-fertilizer", methods=["POST", "OPTIONS"])
def api_predict_fertilizer():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    required = ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall", "Soil Type", "Crop Type"]
    missing = [k for k in required if k not in payload]
    if missing:
        return jsonify({"error": f"Missing required inputs: {', '.join(missing)}"}), 400
    try:
        result = engine.predict_fertilizer(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/recommend-crop", methods=["POST", "OPTIONS"])
def api_recommend_crop():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    required = ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall"]
    missing = [k for k in required if k not in payload]
    if missing:
        return jsonify({"error": f"Missing required inputs: {', '.join(missing)}"}), 400
    try:
        result = engine.recommend_crop(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/dataset-sample", methods=["GET"])
def api_dataset_sample():
    fert_rows = engine.fert_df.head(24).to_dict(orient="records")
    crop_rows = engine.crop_df.head(18).to_dict(orient="records")
    return jsonify({
        "fertilizer_sample": fert_rows,
        "crop_sample": crop_rows,
    })


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    engine.train_all()
    return jsonify({"status": "retrained", "analytics": engine.analytics})


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_spa(path: str):
    if DIST_DIR.exists():
        candidate = DIST_DIR / path
        if path and candidate.exists() and candidate.is_file():
            return send_from_directory(str(DIST_DIR), path)
        index_file = DIST_DIR / "index.html"
        if index_file.exists():
            return send_from_directory(str(DIST_DIR), "index.html")
    return (
        "<h2>Frontend bundle not built yet.</h2>"
        "<p>Run <code>npm install && npm run build</code> inside <code>SIP/frontend</code>.</p>",
        200,
    )


if __name__ == "__main__":
    print("Starting Intelligent Fertilizer Recommendation Dashboard on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
