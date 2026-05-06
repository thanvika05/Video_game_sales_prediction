"""
app.py - GameScope Flask Web Application
=========================================
This is the main Flask server file. It:
  1. Loads the pre-trained model (model.pkl)
  2. Serves the home page at "/"
  3. Accepts form POST at "/predict" and returns prediction
  4. Serves feature importance data as JSON at "/feature-importance"

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

# ─────────────────────────────────────────────
# Initialize Flask app
# ─────────────────────────────────────────────
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# ─────────────────────────────────────────────
# Load trained model payload
# ─────────────────────────────────────────────
def load_model():
    """Load the pickled model payload from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "model.pkl not found! Please run `python train.py` first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

print("[MODEL] Loading model...")
payload = load_model()
model               = payload["model"]
label_encoders      = payload["label_encoders"]
FEATURE_COLS        = payload["feature_cols"]
CATEGORICAL_COLS    = payload["categorical_cols"]
FEATURE_IMPORTANCE  = payload["feature_importances"]
MODEL_MAE           = payload["mae"]
MODEL_R2            = payload.get("r2", 0)
print(f"[OK] Model loaded  |  MAE = {MODEL_MAE} million copies | R² = {MODEL_R2}%")

# ─────────────────────────────────────────────
# Helper: encode a single input value
# ─────────────────────────────────────────────
def encode_value(col, value):
    """
    If the column is categorical, use the saved LabelEncoder.
    If the value is unseen, default to 0 (first class).
    """
    if col in label_encoders:
        le = label_encoders[col]
        if value in le.classes_:
            return int(le.transform([value])[0])
        else:
            # Unseen category — use 0 as fallback
            return 0
    return value  # numeric column — return as-is

# ─────────────────────────────────────────────
# Helper: determine game label from prediction
# ─────────────────────────────────────────────
def interpret(prediction):
    """Return a label and CSS class based on predicted sales."""
    if prediction >= 5:
        return "Hit Game 🚀", "hit", "#00ff88"
    elif prediction >= 1:
        return "Average Game 🎮", "average", "#ffd700"
    else:
        return "Flop Game 📉", "flop", "#ff4d6d"

# ─────────────────────────────────────────────
# Route: Home page
# ─────────────────────────────────────────────
@app.route("/")
def index():
    """Render the main prediction form."""
    # Pass encoder classes so dropdowns can be populated dynamically
    options = {col: list(le.classes_) for col, le in label_encoders.items()}
    return render_template("index.html", options=options, mae=MODEL_MAE, r2=MODEL_R2)

# ─────────────────────────────────────────────
# Route: Predict (POST)
# ─────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept form data, preprocess inputs, run model inference,
    and return prediction + interpretation.
    """
    try:
        form = request.form

        # Build feature vector in the same order as training
        input_data = []
        for col in FEATURE_COLS:
            raw_val = form.get(col, "")

            if col in CATEGORICAL_COLS:
                # Encode categorical string → integer
                encoded = encode_value(col, str(raw_val))
                input_data.append(encoded)
            else:
                # Parse numeric value
                try:
                    val = float(raw_val)
                except ValueError:
                    val = 0.0
                input_data.append(val)

        # Convert to numpy array and reshape for prediction
        X_input = np.array(input_data).reshape(1, -1)

        # Model inference
        prediction = float(model.predict(X_input)[0])
        prediction = round(max(prediction, 0), 2)  # no negative sales

        label, category, color = interpret(prediction)

        budget = float(form.get("Budget_Millions", 0))
        marketing = float(form.get("Marketing_Spend_Millions", 0))

        return render_template(
            "result.html",
            prediction=prediction,
            label=label,
            category=category,
            color=color,
            budget=budget,
            marketing=marketing,
            mae=MODEL_MAE
        )

    except Exception as e:
        return f"An error occurred: {str(e)}", 500

# ─────────────────────────────────────────────
# Route: Feature Importance (JSON for Chart.js)
# ─────────────────────────────────────────────
@app.route("/feature-importance")
def feature_importance():
    """Return top-10 feature importances as JSON for Chart.js."""
    top_n = dict(list(FEATURE_IMPORTANCE.items())[:10])
    return jsonify({
        "labels": list(top_n.keys()),
        "values": [round(v * 100, 2) for v in top_n.values()]
    })

# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[START] Starting GameScope — Video Game Sales Prediction System")
    print("   Visit http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
