

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    ConfusionMatrixDisplay
)

df = pd.read_csv("drought_dataset_main.csv", on_bad_lines='skip')
FEATURE_COLS = [c for c in df.columns if c not in ("row_id", "label")]
TARGET_COL   = "label"

X_raw = df[FEATURE_COLS].copy()
y     = df[TARGET_COL].values

# 2a – Clip outliers to [1st, 99th] percentile
for col in FEATURE_COLS:
    lo = X_raw[col].quantile(0.01)
    hi = X_raw[col].quantile(0.99)
    X_raw[col] = X_raw[col].clip(lower=lo, upper=hi)

# 2b – Impute NaNs with median
imputer   = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X_raw)

# 2c – Standard scale
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

print(f"    NaNs after imputation : {np.isnan(X_scaled).sum()}")
print(f"    Feature matrix        : {X_scaled.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train : {len(X_train):,}  |  Test : {len(X_test):,}")

rfc = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=4,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)
rfc.fit(X_train, y_train)

y_pred_rfc = rfc.predict(X_test)
y_prob_rfc = rfc.predict_proba(X_test)[:, 1]
auc_rfc    = roc_auc_score(y_test, y_prob_rfc)
ap_rfc     = average_precision_score(y_test, y_prob_rfc)

print(f"\nRFC — ROC-AUC       : {auc_rfc:.4f}")
print(f"RFC — Avg Precision : {ap_rfc:.4f}")
print("\nClassification Report (RFC):")
print(classification_report(y_test, y_pred_rfc, target_names=["No Drought", "Drought"]))

feat_imp = pd.Series(rfc.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

X_train_normal = X_train[y_train == 0]
print(f"    Normal training samples : {len(X_train_normal):,}")

# Subsample for speed (OCSVM scales poorly with large n)
MAX_OCSVM = 15000
if len(X_train_normal) > MAX_OCSVM:
    idx = np.random.choice(len(X_train_normal), MAX_OCSVM, replace=False)
    X_ocsvm_train = X_train_normal[idx]
else:
    X_ocsvm_train = X_train_normal

ocsvm = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale")
ocsvm.fit(X_ocsvm_train)

y_pred_ocsvm_raw = ocsvm.predict(X_test)
y_pred_ocsvm     = (y_pred_ocsvm_raw == -1).astype(int)  # -1 → anomaly → drought
y_score_ocsvm    = -ocsvm.decision_function(X_test)       # higher = more anomalous

auc_ocsvm = roc_auc_score(y_test, y_score_ocsvm)
ap_ocsvm  = average_precision_score(y_test, y_score_ocsvm)

print(f"\n    OCSVM — ROC-AUC       : {auc_ocsvm:.4f}")
print(f"    OCSVM — Avg Precision : {ap_ocsvm:.4f}")
print("\n    Classification Report (OCSVM):")
print(classification_report(y_test, y_pred_ocsvm, target_names=["No Drought", "Drought"]))