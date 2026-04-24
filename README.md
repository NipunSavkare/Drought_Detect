# Drought Detection (End-to-End)

A full project scaffold around the provided `drought_detection (1).py` script.

## Structure

- `requirements.txt` - dependencies
- `README.md` - this file
- `src/drought_detection/` - package implementation
  - `data.py` - data loading + preprocessing
  - `model.py` - training + evaluation
  - `predict.py` - inference API
  - `__init__.py`
- `scripts/` - command line runner scripts
  - `train.py`
  - `evaluate.py`
  - `predict.py`

## Getting Started

1. Create environment and install:

```bash
python -m venv venv
venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

2. Place dataset at project root: `drought_dataset_main.csv`.

3. Train model:

```bash
python scripts\train.py --data-path drought_dataset_main.csv --model-path artifacts/rfc.joblib
```

4. Evaluate model:

```bash
python scripts\evaluate.py --data-path drought_dataset_main.csv --model-path artifacts/rfc.joblib
```

5. Predict on a single row (example):

```bash
python scripts\predict.py --model-path artifacts/rfc.joblib --row "0.1,0.2,..."
```

## Notes

- Uses `RandomForestClassifier` and `OneClassSVM` like original.
- Outputs: classification metrics, ROC AUC, feature importances.
