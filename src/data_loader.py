import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# ====================================================
# 1️⃣ Synthetic Dataset Generator
# ====================================================
def load_synthetic_data(n_samples=1000, timesteps=24, n_features=3):
    """
    Creates synthetic ICU-style static and time-series data.
    Used as fallback if MIMIC-IV is unavailable.
    """
    print("📊 Generating synthetic ICU dataset...")

    # Static data
    X_static, y = make_classification(
        n_samples=n_samples, n_features=5, n_informative=3, random_state=42
    )
    static_df = pd.DataFrame(X_static, columns=[f"lab{i+1}" for i in range(5)])
    static_df["age"] = np.random.randint(20, 90, size=n_samples)
    static_df["sex"] = np.random.choice([0, 1], size=n_samples)
    static_df["outcome"] = y

    # Time-series vitals
    X_time = np.zeros((n_samples, timesteps, n_features))
    for i in range(n_samples):
        base = np.random.normal(0, 1, n_features)
        trend = np.linspace(0, np.random.uniform(-1, 1), timesteps)
        X_time[i] = base + trend[:, None] + np.random.normal(0, 0.2, (timesteps, n_features))

    print(f"✅ Generated synthetic data: {static_df.shape[0]} samples, {timesteps} timesteps")
    return static_df, X_time, y


# ====================================================
# 2️⃣ MIMIC-IV Loader
# ====================================================
def load_mimic_data(base_path="data/raw"):
    """
    Loads and merges minimal MIMIC-IV demo data.
    Requires CSV files: patients.csv, admissions.csv, icustays.csv, labevents.csv
    """
    print("📂 Loading MIMIC-IV CSVs from:", base_path)

    patients = pd.read_csv(os.path.join(base_path, "patients.csv"))
    admissions = pd.read_csv(os.path.join(base_path, "admissions.csv"))
    icustays = pd.read_csv(os.path.join(base_path, "icustays.csv"))
    labevents = pd.read_csv(os.path.join(base_path, "labevents.csv"))

    # Merge core tables
    df = patients.merge(admissions, on="subject_id", how="inner")
    df = df.merge(icustays, on="subject_id", how="inner")

    # Summarize labs per patient
    lab_summary = (
        labevents.groupby("subject_id")["valuenum"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    df = df.merge(lab_summary, on="subject_id", how="left")

    # Cleanup
    df = df.dropna(subset=["mean"])
    if "anchor_age" in df.columns:
        df.rename(columns={"anchor_age": "age"}, inplace=True)
    df["outcome"] = np.where(df.get("deathtime").notnull(), 1, 0)

    print(f"✅ Loaded real MIMIC data: {df.shape}")
    return df
