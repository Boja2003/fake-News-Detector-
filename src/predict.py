import joblib
from pathlib import Path


MODEL_PATH = Path("models/baseline/baseline_model.joblib")


def predict_news(text: str):
    model = joblib.load(MODEL_PATH)

    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]

    label = "Fake" if prediction == 1 else "Real"
    confidence = probabilities[prediction]

    return label, confidence


if __name__ == "__main__":
    text = input("Enter a news text: ")

    label, confidence = predict_news(text)

    print("\nPrediction result")
    print("-----------------")
    print(f"Label: {label}")
    print(f"Confidence: {confidence:.2%}")