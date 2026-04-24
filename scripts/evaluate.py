import argparse
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

from drought_detection.data import load_dataset, preprocess_data


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\n===== Evaluation Metrics =====")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")

    print("\n===== Confusion Matrix =====")
    print(confusion_matrix(y_test, y_pred))

    print("\n===== Classification Report =====")
    print(classification_report(y_test, y_pred))


def plot_roc_auc(model, X_test, y_test, output_path="roc_curve.png"):
    if not hasattr(model, "predict_proba"):
        print("\nThis model does not support predict_proba(), so ROC-AUC cannot be plotted.")
        return

    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_score:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-AUC Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

    print(f"\nROC curve saved as: {output_path}")
    print(f"ROC-AUC Score: {auc_score:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Simple model evaluation")
    parser.add_argument("--data-path", required=True, help="Path to dataset")
    parser.add_argument("--model-path", required=True, help="Path to saved model (.joblib)")
    parser.add_argument("--roc-output", default="roc_curve.png", help="Output path for ROC curve")
    args = parser.parse_args()

    # Load dataset
    X, y = load_dataset(args.data_path)
    X_processed, _, _ = preprocess_data(X)

    # Train-test split
    _, X_test, _, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )

    # Load model
    model = joblib.load(args.model_path)

    # Evaluate
    evaluate_model(model, X_test, y_test)

    # ROC-AUC
    plot_roc_auc(model, X_test, y_test, args.roc_output)


if __name__ == "__main__":
    main()