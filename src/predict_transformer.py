from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_DIR = Path("../models/transformer")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


def predict_news(text: str):
    tokenizer, model, device = load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_class = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_class].item()

    label = "Fake" if predicted_class == 1 else "Real"

    return label, confidence


if __name__ == "__main__":
    text = input("Enter a news text: ")

    label, confidence = predict_news(text)

    print("\nPrediction result")
    print("-----------------")
    print(f"Label: {label}")
    print(f"Confidence: {confidence:.2%}")