import streamlit as st
import joblib
from pathlib import Path


MODEL_PATH = Path("models/baseline/baseline_model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict_news(text: str):
    model = load_model()

    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]

    label = "Fake" if prediction == 1 else "Real"
    confidence = probabilities[prediction]

    return label, confidence


st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detector")
st.write("Paste a news article below and the model will predict whether it is **Fake** or **Real**.")

text = st.text_area(
    "News text",
    height=250,
    placeholder="Paste your article here..."
)

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter a news text first.")
    else:
        label, confidence = predict_news(text)

        if label == "Fake":
            st.error(f"Prediction: {label}")
        else:
            st.success(f"Prediction: {label}")

        st.write(f"Confidence: **{confidence:.2%}**")