import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/predict"


st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detector")
st.write("Paste a news article below and the AI model will predict whether it is **Fake** or **Real**.")

text = st.text_area(
    "News text",
    height=250,
    placeholder="Paste your article here..."
)

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter a news text first.")
    else:
        try:
            response = requests.post(
                API_URL,
                json={"text": text},
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()

                label = result["label"]
                confidence = result["confidence"]

                if label == "Fake":
                    st.error(f"Prediction: {label}")
                else:
                    st.success(f"Prediction: {label}")

                st.write(f"Confidence: **{confidence:.2%}**")

            else:
                st.error(f"API error: {response.status_code}")
                st.write(response.text)

        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the API. Make sure FastAPI is running on port 8000.")