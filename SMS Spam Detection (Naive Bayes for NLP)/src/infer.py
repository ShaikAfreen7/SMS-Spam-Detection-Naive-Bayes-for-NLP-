from joblib import load
import pandas as pd

_model = None

def load_model():
    global _model
    if _model is None:
        _model = load("models/best_model.joblib")
    return _model

def predict_texts(texts):
    model = load_model()
    preds = model.predict(texts)
    # probabilities if available
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(texts)[:, 1].tolist()
    return preds.tolist(), proba
