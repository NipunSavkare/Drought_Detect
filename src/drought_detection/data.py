import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


from pathlib import Path

def resolve_csv_path(csv_path):
    p = Path(csv_path)
    if p.is_file():
        return p
    # check project root and parent directories
    possible = [
        Path.cwd() / csv_path,
        Path(__file__).resolve().parents[2] / csv_path,
        Path(__file__).resolve().parents[3] / csv_path,
        Path(__file__).resolve().parents[4] / csv_path,
    ]
    for pp in possible:
        if pp.is_file():
            return pp
    raise FileNotFoundError(f"Dataset not found: tried {csv_path} and {possible}")


def load_dataset(csv_path, target_col="label", drop_cols=("row_id",), on_bad_lines="skip"):
    csv = resolve_csv_path(csv_path)
    df = pd.read_csv(csv, on_bad_lines=on_bad_lines)
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    features = [c for c in df.columns if c != target_col]
    X = df[features].copy()
    y = df[target_col].values
    return X, y


def preprocess_data(X, clip_lo=0.01, clip_hi=0.99, imputer=None, scaler=None):
    X_proc = X.copy()

    for col in X_proc.columns:
        lo = X_proc[col].quantile(clip_lo)
        hi = X_proc[col].quantile(clip_hi)
        X_proc[col] = X_proc[col].clip(lower=lo, upper=hi)

    if imputer is None:
        imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_proc)

    if scaler is None:
        scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    assert np.isfinite(X_scaled).all(), "Non-finite values present after preprocessing"
    return X_scaled, imputer, scaler


def split_data(X, y, test_size=0.2, random_state=42, stratify=True):
    if stratify:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
