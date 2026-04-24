import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score
)


def train_random_forest(X_train, y_train, **kwargs):
    kwargs.setdefault("n_estimators", 200)
    kwargs.setdefault("max_depth", 20)
    kwargs.setdefault("min_samples_leaf", 4)
    kwargs.setdefault("class_weight", "balanced")
    kwargs.setdefault("n_jobs", -1)
    kwargs.setdefault("random_state", 42)

    clf = RandomForestClassifier(**kwargs)
    clf.fit(X_train, y_train)
    return clf


def train_ocsvm(X_train, nu=0.1, gamma="scale", max_train=15000, random_state=42):
    X_normal = X_train
    if len(X_normal) > max_train:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(X_normal), max_train, replace=False)
        X_normal = X_normal[idx]

    clf = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
    clf.fit(X_normal)
    return clf


def compute_metrics(y_true, y_pred, y_score=None, target_names=("No Drought", "Drought")):
    m = {
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    }

    if y_score is not None:
        m["roc_auc"] = roc_auc_score(y_true, y_score)
        m["avg_precision"] = average_precision_score(y_true, y_score)

    return m


def evaluate_classifier(model, X, y):
    y_pred = model.predict(X)
    y_score = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
    return compute_metrics(y, y_pred, y_score=y_score)


def evaluate_ocsvm(model, X, y):
    y_pred_raw = model.predict(X)
    y_pred = (y_pred_raw == -1).astype(int)
    y_score = -model.decision_function(X)
    return compute_metrics(y, y_pred, y_score=y_score)
