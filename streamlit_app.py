import sys
from pathlib import Path
import joblib
import numpy as np
import streamlit as st

# guarantee local package import works
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from drought_detection.predict import predict_from_model


def load_model(model_path: str):
    pipeline = joblib.load(model_path)
    return pipeline


def resolve_data_path(data_path: str):
    p = Path(data_path)
    if p.is_file():
        return p
    # try absolute path relative to project root
    p2 = PROJECT_ROOT / data_path
    if p2.is_file():
        return p2
    # try current working directory, if it differs
    p3 = Path.cwd() / data_path
    if p3.is_file():
        return p3
    # try parent folder
    p4 = PROJECT_ROOT.parent / data_path
    if p4.is_file():
        return p4
    raise FileNotFoundError(f"Dataset not found at: {data_path} (tried {p}, {p2}, {p3}, {p4})")


def get_feature_names(data_path: str, default_count: int = 14):
    import pandas as pd
    csv_path = resolve_data_path(data_path)
    df = pd.read_csv(csv_path, nrows=1, on_bad_lines='skip')
    names = [c for c in df.columns if c not in ("row_id", "label")]
    if len(names) == 0:
        raise ValueError(f"No feature columns found in {csv_path}. Expected columns like RH2M, T2M_MAX, ...")
    if len(names) != default_count:
        st.warning(f"Detected {len(names)} features in dataset; model expects {default_count}.", icon="⚠️")
    return names


def get_friendly_feature_names(technical_names):
    friendly_dict = {
        'RH2M': 'Relative Humidity',
        'T2M_MAX': 'Max Temperature',
        'T2M_MIN': 'Min Temperature',
        'WS2M': 'Wind Speed',
        'T2M': 'Average Temperature',
        'ALLSKY_SFC_SW_DWN': 'Solar Radiation',
        'PRECTOTCORR': 'Precipitation',
        'spei': 'Drought Index',
        'lat_sin': 'Latitude (Sine)',
        'lat_cos': 'Latitude (Cosine)',
        'lon_sin': 'Longitude (Sine)',
        'lon_cos': 'Longitude (Cosine)',
        'month_sin': 'Month (Sine)',
        'month_cos': 'Month (Cosine)'
    }
    return [friendly_dict.get(n, n) for n in technical_names]


def get_feature_ranges(data_path: str):
    import pandas as pd
    csv_path = resolve_data_path(data_path)
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    feature_names = [c for c in df.columns if c not in ("row_id", "label")]
    desc = df[feature_names].describe().T
    return desc[['min', 'max', 'mean', 'std']]


def main():
    st.title("Drought Detection Demo")
    st.markdown("### Enter feature values and run prediction")

    model_path = st.text_input("Model pipeline path", value="artifacts/rfc_pipeline.joblib")
    data_path = st.text_input("Dataset path (for feature names)", value="drought_dataset_main.csv")
    ocsvm_mode = st.checkbox("OCSVM mode", value=False)

    technical_names = get_feature_names(data_path)
    friendly_names = get_friendly_feature_names(technical_names)

    feature_ranges = get_feature_ranges(data_path)
    feature_ranges.index = friendly_names  # Rename index to friendly names
    st.markdown("#### Input features (realistic dataset bounds)")
    st.write("(Use values close to your dataset to avoid out-of-distribution behavior)")
    with st.expander("Show feature statistics"):
        st.write(feature_ranges)

    cols = st.columns(2)
    inputs = []
    for i, fname in enumerate(friendly_names):
        c = cols[i % 2]
        row = feature_ranges.loc[fname]
        v = c.number_input(
            f"{fname} (min={row['min']:.3f}, max={row['max']:.3f})",
            value=float(row['mean']),
            min_value=float(row['min']),
            max_value=float(row['max']),
            format="%.6f"
        )
        inputs.append(v)

    if st.button("Predict"):
        try:
            pipeline = load_model(model_path)
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return

        model = pipeline.get("model")
        imputer = pipeline.get("imputer")
        scaler = pipeline.get("scaler")

        X = np.array(inputs, dtype=float).reshape(1, -1)
        try:
            X = imputer.transform(X)
            X = scaler.transform(X)
        except Exception as e:
            st.error(f"Preprocessing failed: {e}")
            return

        pred = predict_from_model(model, X, is_ocsvm=ocsvm_mode)
        label_name = 'No Drought' if int(pred[0]) == 0 else 'Drought'
        st.success(f"Predicted class: {int(pred[0])} ({label_name})")

        prob = None
        if not ocsvm_mode and hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X)[0, 1])
            st.info(f"Drought probability: {prob:.4f}")

        if "predictions" not in st.session_state:
            st.session_state.predictions = []

        record = {"prediction": int(pred[0]), "label": label_name, "probability": prob}
        row_values = {fname: float(v) for fname, v in zip(feature_names, inputs)}
        row_values.update(record)

        st.session_state.predictions.append(row_values)

        st.markdown("---")
        st.subheader("Prediction history")
        import pandas as pd
        history_df = pd.DataFrame(st.session_state.predictions)
        st.dataframe(history_df)

        st.subheader("Analytics")

        pred_counts = history_df["prediction"].value_counts().rename({0: 'No Drought', 1: 'Drought'})
        st.write("Prediction counts")
        st.bar_chart(pred_counts)

        st.write("Prediction distribution")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.pie(pred_counts, labels=pred_counts.index, autopct='%1.1f%%', startangle=90)
        ax.axis('equal')
        st.pyplot(fig)

        if prob is not None:
            st.write("Probability trend")
            st.line_chart(history_df["probability"])
            st.metric("Max probability", f"{history_df['probability'].max():.4f}")
            st.metric("Min probability", f"{history_df['probability'].min():.4f}")
            st.metric("Average probability", f"{history_df['probability'].mean():.4f}")


if __name__ == "__main__":
    main()