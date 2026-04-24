import argparse
import sys
from pathlib import Path
import joblib
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from drought_detection.predict import predict_from_model


def main():
    parser = argparse.ArgumentParser(description="Run single-row prediction")
    parser.add_argument("--model-path", required=True, help="Path to saved pipeline joblib")
    parser.add_argument("--row", required=True, help="Comma-separated feature values")
    parser.add_argument("--ocsvm", action="store_true", help="OCSVM prediction mode")
    args = parser.parse_args()

    pipeline = joblib.load(args.model_path)
    model = pipeline["model"]
    scaler = pipeline["scaler"]
    imputer = pipeline["imputer"]

    raw_values = [v.strip() for v in args.row.split(",") if v.strip()]
    if not raw_values:
        raise ValueError("Input row is empty. Provide comma-separated numeric values.")

    try:
        values = np.array([float(v) for v in raw_values], dtype=float)
    except ValueError:
        raise ValueError(
            "Input row contains invalid numbers. Ensure you provide a full numeric row like '0.1,0.2,0.3,...' (no ellipsis)."
        )

    expected_n = imputer.statistics_.shape[0] if hasattr(imputer, "statistics_") else None
    if expected_n is not None and values.size != expected_n:
        raise ValueError(
            f"Expected {expected_n} features but got {values.size}. "
            "Check dataset feature count and input row length."
        )

    values = values.reshape(1, -1)
    values = imputer.transform(values)
    values = scaler.transform(values)

    pred = predict_from_model(model, values, is_ocsvm=args.ocsvm)
    print(f"Predicted class: {int(pred[0])}")


if __name__ == "__main__":
    main()
