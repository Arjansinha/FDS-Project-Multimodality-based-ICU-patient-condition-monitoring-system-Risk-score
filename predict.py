import sys
import numpy as np
from joblib import load
from tensorflow.keras.models import load_model
import os

# --- Locate trained models ---
model = None
model_type = None
expected_features = 0

lstm_path = "data/processed/lstm_model.keras"
log_path = "data/processed/logistic_model.joblib"

if os.path.exists(lstm_path):
    print("🧠 Loading LSTM TensorFlow model...")
    model = load_model(lstm_path)
    model_type = "lstm"
    expected_features = model.input_shape[-1]
elif os.path.exists(log_path):
    print("📦 Loading Logistic Regression model...")
    model = load(log_path)
    model_type = "logistic"
    expected_features = getattr(model, "n_features_in_", 12)
else:
    print("⚠️ No trained model found. Please run `python -m src.train` first.")
    sys.exit(1)

# --- Parse CLI input ---
if len(sys.argv) > 1:
    # Convert all arguments to float
    features = np.array([float(x) for x in sys.argv[1:]])
else:
    # Default test case
    print("ℹ️ No input provided. Using default patient data.")
    features = np.array([75, 1, 210, 80, 20, 270, 9.5])

# --- Adjust to match training feature count ---
X = features.reshape(1, -1)
if X.shape[1] < expected_features:
    X = np.pad(X, ((0, 0), (0, expected_features - X.shape[1])), mode="constant", constant_values=0)
elif X.shape[1] > expected_features:
    X = X[:, :expected_features]

# --- Predict ---
if model_type == "logistic":
    prob = model.predict_proba(X)[0, 1]
elif model_type == "lstm":
    X = np.repeat(X[:, None, :], 24, axis=1)
    prob = model.predict(X)[0, 0]
else:
    prob = 0.0

print(f"\n🩺 Model Used: {model_type}")
print(f"📊 Expected Features: {expected_features}")
print(f"💉 Predicted ICU Risk Score: {prob:.3f}")
