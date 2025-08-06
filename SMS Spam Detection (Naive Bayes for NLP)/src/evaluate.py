import os, json
import pandas as pd
from joblib import load
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score, RocCurveDisplay, PrecisionRecallDisplay
import matplotlib.pyplot as plt

def main():
    os.makedirs("reports/figures", exist_ok=True)
    test_df = pd.read_csv("data/processed/test.csv")
    X_test = test_df['text'].values
    y_test = test_df['label'].values

    model = load("models/best_model.joblib")
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
    else:
        # For safety, use decision_function if available
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            # min-max normalize to [0,1] for plotting
            import numpy as np
            scores = (scores - scores.min())/(scores.max()-scores.min()+1e-9)
            proba = scores
    preds = model.predict(X_test)

    report = classification_report(y_test, preds, target_names=['ham','spam'], digits=4, output_dict=True)
    cm = confusion_matrix(y_test, preds).tolist()

    metrics_path = "reports/metrics.json"
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

    metrics.update({
        "holdout_precision_spam": report['spam']['precision'],
        "holdout_recall_spam": report['spam']['recall'],
        "holdout_f1_spam": report['spam']['f1-score'],
        "holdout_accuracy": report['accuracy'],
        "confusion_matrix": cm
    })

    if proba is not None:
        roc = roc_auc_score(y_test, proba)
        pr = average_precision_score(y_test, proba)
        metrics.update({"holdout_roc_auc": float(roc), "holdout_pr_auc": float(pr)})

        RocCurveDisplay.from_predictions(y_test, proba)
        plt.title("ROC Curve (Holdout)")
        plt.savefig("reports/figures/roc_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

        PrecisionRecallDisplay.from_predictions(y_test, proba)
        plt.title("Precision-Recall Curve (Holdout)")
        plt.savefig("reports/figures/pr_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation complete. Metrics and figures saved in reports/.")

if __name__ == "__main__":
    main()
