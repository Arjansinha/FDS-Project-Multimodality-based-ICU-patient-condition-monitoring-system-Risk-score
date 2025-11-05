from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

def evaluate_model(y_true, y_pred, name="Model"):
    auc = roc_auc_score(y_true, y_pred)
    acc = accuracy_score(y_true, (y_pred > 0.5))
    brier = brier_score_loss(y_true, y_pred)
    print(f"{name}: AUC={auc:.3f} | ACC={acc:.3f} | Brier={brier:.3f}")
    return {"AUC": auc, "Accuracy": acc, "Brier": brier}
