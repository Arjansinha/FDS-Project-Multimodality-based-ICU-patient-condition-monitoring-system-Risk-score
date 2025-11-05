import xgboost as xgb

def build_xgboost():
    return xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss"
    )
