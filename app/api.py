from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "transformer"

app = FastAPI(
    title="Fake News Detection API",
    description="API for detecting fake news using a fine-tuned DistilBERT model",
    version="1.0.0"
)


class NewsRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    label: str
    confidence: float


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


tokenizer, model, device = load_model()


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": "DistilBERT fake news detector"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_news(request: NewsRequest):
    inputs = tokenizer(
        request.text,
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

    return {
        "label": label,
        "confidence": confidence
    }