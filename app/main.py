'''from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from joblib import load
from tensorflow.keras.models import load_model
import os

app = FastAPI(title="ICU Risk Predictor")

# --- Load all available models at startup ---
models = {}
feature_counts = {}

# Define paths
model_paths = {
    "logistic": "data/processed/logistic_model.joblib",
    "xgboost": "data/processed/xgboost_model.joblib",
    "lstm": "data/processed/lstm_model.keras"
}

# Try loading each model
for name, path in model_paths.items():
    if os.path.exists(path):
        if name == "lstm":
            print(f"🧠 Loading {name.upper()} model...")
            models[name] = load_model(path)
            feature_counts[name] = models[name].input_shape[-1]
        else:
            print(f"📦 Loading {name.upper()} model...")
            models[name] = load(path)
            feature_counts[name] = getattr(models[name], "n_features_in_", 12)

if not models:
    print("⚠️ No trained models found. Please run `python -m src.train` first.")

# --- Request body schema ---
class PatientInput(BaseModel):
    model_name: str
    features: list

# --- Prediction endpoint ---
@app.post("/predict")
def predict(input_data: PatientInput):
    model_name = input_data.model_name.lower()

    if model_name not in models:
        return {
            "error": f"Model '{model_name}' not found.",
            "available_models": list(models.keys())
        }

    model = models[model_name]
    expected_features = feature_counts[model_name]
    X = np.array(input_data.features, dtype=float).reshape(1, -1)
    feature_count = X.shape[1]

    # 🔧 Auto-adjust feature count (pad/truncate)
    if feature_count < expected_features:
        X = np.pad(X, ((0, 0), (0, expected_features - feature_count)), mode="constant", constant_values=0)
    elif feature_count > expected_features:
        X = X[:, :expected_features]

    # --- Make prediction ---
    if model_name == "lstm":
        X = np.repeat(X[:, None, :], 24, axis=1)  # Add time dimension
        prob = model.predict(X)[0, 0]
    else:
        prob = model.predict_proba(X)[0, 1]

    return {
        "model_used": model_name,
        "expected_features": expected_features,
        "input_features": feature_count,
        "risk_score": float(prob)
    }'''
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from joblib import load
from tensorflow.keras.models import load_model
import os

app = FastAPI(title="ICU Risk Predictor")

# --- Load available models ---
models = {}
feature_counts = {}

# Paths for all models
model_paths = {
    "logistic": "data/processed/logistic_model.joblib",
    "xgboost": "data/processed/xgboost_model.joblib",
    "lstm": "data/processed/lstm_model.keras"
}

# Try loading each model
for name, path in model_paths.items():
    if os.path.exists(path):
        if name == "lstm":
            print(f"🧠 Loading {name.upper()} model...")
            models[name] = load_model(path)
            feature_counts[name] = models[name].input_shape[-1]
        else:
            print(f"📦 Loading {name.upper()} model...")
            models[name] = load(path)
            feature_counts[name] = getattr(models[name], "n_features_in_", 12)

if not models:
    print("⚠️ No trained models found. Please run `python -m src.train` first.")

# --- Try to load the scaler ---
scaler_path = "data/processed/scaler.joblib"
scaler = load(scaler_path) if os.path.exists(scaler_path) else None
if scaler:
    print("📏 Loaded StandardScaler for normalization.")
else:
    print("⚠️ No scaler found — raw inputs will be used.")

# --- Input schema ---
class PatientInput(BaseModel):
    model_name: str
    features: list

# --- Prediction endpoint ---
@app.post("/predict")
def predict(input_data: PatientInput):
    model_name = input_data.model_name.lower()

    if model_name not in models:
        return {
            "error": f"Model '{model_name}' not found.",
            "available_models": list(models.keys())
        }

    model = models[model_name]
    expected_features = feature_counts[model_name]

    X = np.array(input_data.features, dtype=float).reshape(1, -1)
    feature_count = X.shape[1]

    # 🔧 Pad or trim features to match training shape
    if feature_count < expected_features:
        X = np.pad(X, ((0, 0), (0, expected_features - feature_count)), mode="constant", constant_values=0)
    elif feature_count > expected_features:
        X = X[:, :expected_features]

    # 🧮 Apply scaler if model was trained on scaled data
    if scaler is not None and model_name in ["logistic", "lstm"]:
        X = scaler.transform(X)

    # --- Predict based on model type ---
    if model_name == "lstm":
        # Create a mock temporal pattern (simulating 24-hour ICU record)
        X_seq = np.tile(X, (1, 24, 1)) + np.random.normal(0, 0.01, (1, 24, X.shape[-1]))
        prob = model.predict(X_seq)[0, 0]
    elif hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[0, 1]
    else:
        # Some models like XGBoost can use predict() directly
        prob = model.predict(X)[0]

    return {
        "model_used": model_name,
        "expected_features": expected_features,
        "input_features": feature_count,
        "scaled": bool(scaler is not None and model_name in ["logistic", "lstm"]),
        "risk_score": float(prob)
    }
