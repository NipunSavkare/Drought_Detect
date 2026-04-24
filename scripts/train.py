import argparse
import os
import sys
from pathlib import Path
import joblib

# Ensure local package import works from script entrypoint
SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from drought_detection.data import load_dataset, preprocess_data, split_data
from drought_detection.model import train_random_forest, train_ocsvm


def main():
    parser = argparse.ArgumentParser(description="Train drought detection models")
    parser.add_argument("--data-path", required=True, help="Path to drought_dataset_main.csv")
    parser.add_argument("--model-dir", default="artifacts", help="Output folder for models")
    parser.add_argument("--ocsvm", action="store_true", help="Train OneClassSVM on normal class")
    args = parser.parse_args()

    X, y = load_dataset(args.data_path)
    X_proc, imputer, scaler = preprocess_data(X)
    X_train, X_test, y_train, y_test = split_data(X_proc, y)

    os.makedirs(args.model_dir, exist_ok=True)

    rfc = train_random_forest(X_train, y_train)
    joblib.dump({"model": rfc, "imputer": imputer, "scaler": scaler}, Path(args.model_dir) / "rfc_pipeline.joblib")
    print("Saved RFC pipeline to artifacts/rfc_pipeline.joblib")

    if args.ocsvm:
        X_train_normal = X_train[y_train == 0]
        ocsvm = train_ocsvm(X_train_normal)
        joblib.dump({"model": ocsvm, "imputer": imputer, "scaler": scaler}, Path(args.model_dir) / "ocsvm_pipeline.joblib")
        print("Saved OCSVM pipeline to artifacts/ocsvm_pipeline.joblib")


if __name__ == "__main__":
    main()
