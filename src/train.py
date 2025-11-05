import os
import numpy as np
from sklearn.model_selection import train_test_split
from joblib import dump
from src.data_loader import load_mimic_data, load_synthetic_data
from src.preprocess import preprocess_static, preprocess_timeseries
from src.models.logistic_regression import build_logistic_regression
from src.models.xgboost_model import build_xgboost
from src.models.lstm_model import build_lstm
from src.evaluate import evaluate_model

def check_real_data():
    base_path = "data/raw"
    required = ["patients.csv", "admissions.csv", "icustays.csv"]
    return all(os.path.exists(os.path.join(base_path, f)) for f in required)

def train_all_models():
    print("🚀 Starting training pipeline...")

    if check_real_data():
        print("📂 Found MIMIC-IV data, loading real dataset...")
        df = load_mimic_data()
        static_df = df.select_dtypes(include="number")
        y = static_df["outcome"].values
        X_static = static_df.drop(columns=["outcome"]).values
        X_time = np.repeat(X_static[:, :3][:, None, :], 24, axis=1)
    else:
        print("⚙️ No MIMIC data found. Generating synthetic dataset...")
        static_df, X_time, y = load_synthetic_data()
        X_static = static_df.drop(columns=["outcome"]).values

    print("🧹 Preprocessing data...")
    X_static, y, _ = preprocess_static(static_df)
    X_time = preprocess_timeseries(X_time)

    X_train_s, X_test_s, y_train, y_test = train_test_split(
        X_static, y, test_size=0.2, random_state=42
    )
    X_train_t, X_test_t = X_time[:len(X_train_s)], X_time[len(X_train_s):]

    # Logistic Regression
    print("🤖 Training Logistic Regression...")
    lr = build_logistic_regression()
    lr.fit(X_train_s, y_train)
    preds_lr = lr.predict_proba(X_test_s)[:, 1]
    evaluate_model(y_test, preds_lr, "Logistic Regression")
    dump(lr, "data/processed/logistic_model.joblib")

    # XGBoost
    print("🌲 Training XGBoost model...")
    xgb = build_xgboost()
    xgb.fit(X_train_s, y_train)
    preds_xgb = xgb.predict_proba(X_test_s)[:, 1]
    evaluate_model(y_test, preds_xgb, "XGBoost")
    dump(xgb, "data/processed/xgboost_model.joblib")

    # LSTM
    print("🔁 Training LSTM model (may take a minute)...")
    lstm = build_lstm(input_shape=(X_train_t.shape[1], X_train_t.shape[2]))
    lstm.fit(X_train_t, y_train, epochs=5, batch_size=32, verbose=0)
    preds_lstm = lstm.predict(X_test_t).flatten()
    evaluate_model(y_test, preds_lstm, "LSTM")
    lstm.save("data/processed/lstm_model.keras")

    print("✅ Training complete! Models saved in data/processed/")

if __name__ == "__main__":
    train_all_models()
