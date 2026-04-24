import numpy as np


def predict_from_model(model, X, is_ocsvm=False):
    if is_ocsvm:
        y_pred_raw = model.predict(X)
        y_pred = (y_pred_raw == -1).astype(int)
        return y_pred

    if hasattr(model, "predict"):
        return model.predict(X)

    raise ValueError("Model does not support predict()")


def predict_proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    raise ValueError("Model does not support predict_proba()")
