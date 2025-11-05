from sklearn.preprocessing import StandardScaler

def preprocess_static(static_df):
    features = [col for col in static_df.columns if col not in ["outcome"]]
    scaler = StandardScaler()
    static_scaled = scaler.fit_transform(static_df[features])
    return static_scaled, static_df["outcome"].values, scaler

def preprocess_timeseries(X_time):
    X_norm = (X_time - X_time.mean(axis=(0, 1))) / X_time.std(axis=(0, 1))
    return X_norm
