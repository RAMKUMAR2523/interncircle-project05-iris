from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "iris_model.joblib"

st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="centered"
)

@st.cache_resource
def load_artifact():
    """Load the trained model once and cache it for later interactions."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "iris_model.joblib is missing. Run train_model.py first and add "
            "the generated file to this project folder/repository."
        )
    return joblib.load(MODEL_PATH)

st.title("🌸 Iris Flower Classification")
st.subheader("Interactive Machine Learning Web App")
st.write(
    "Enter the four flower measurements below. The trained model will estimate "
    "which Iris species best matches those measurements."
)

st.sidebar.header("Flower measurements")
sepal_length = st.sidebar.slider(
    "Sepal length (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1
)
sepal_width = st.sidebar.slider(
    "Sepal width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1
)
petal_length = st.sidebar.slider(
    "Petal length (cm)", min_value=1.0, max_value=7.0, value=4.0, step=0.1
)
petal_width = st.sidebar.slider(
    "Petal width (cm)", min_value=0.1, max_value=2.5, value=1.2, step=0.1
)

st.caption(
    "Input measurements are in centimetres. The model was trained on "
    "scikit-learn's built-in Iris dataset."
)

if st.button("Classify flower", type="primary", use_container_width=True):
    try:
        artifact = load_artifact()
        model = artifact["model"]
        feature_names = artifact["feature_names"]
        class_names = artifact["class_names"]

        input_data = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=feature_names
        )

        probabilities = model.predict_proba(input_data)[0]
        predicted_index = int(model.predict(input_data)[0])
        predicted_name = class_names[predicted_index]
        confidence = float(probabilities[predicted_index])

        st.success(f"Predicted Iris species: **{predicted_name.title()}**")
        st.metric("Model confidence for this prediction", f"{confidence:.1%}")
        st.progress(confidence)

        probability_table = pd.DataFrame({
            "Iris species": [name.title() for name in class_names],
            "Estimated probability": probabilities
        }).sort_values("Estimated probability", ascending=False)
        st.subheader("Class probabilities")
        st.dataframe(
            probability_table.style.format({"Estimated probability": "{:.1%}"}),
            use_container_width=True,
            hide_index=True
        )
    except FileNotFoundError as exc:
        st.error(str(exc))
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not process these measurements: {exc}")
    except Exception:
        st.error(
            "The prediction could not be completed. Check that the model file "
            "was created using the supplied training script."
        )

st.divider()
st.subheader("About this project")
st.write(
    "This educational application uses a Logistic Regression classifier inside "
    "a scikit-learn Pipeline with StandardScaler. It predicts one of three Iris "
    "species: setosa, versicolor or virginica."
)
st.caption(
    "The displayed probability is the model's estimated class probability, "
    "not a guarantee. The app is a learning demonstration and should not be "
    "used for consequential botanical or commercial decisions."
)
