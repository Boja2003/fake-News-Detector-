import pandas as pd
import numpy as np
from pathlib import Path
import mlflow

import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_fake_news.csv"

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = Path("../models/transformer")

MAX_SAMPLES = 10000
MAX_LENGTH = 128
TEST_SIZE = 0.2
RANDOM_STATE = 42


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary"
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def tokenize_batch(batch):
    return tokenizer(
        batch["content"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    df = df[["content", "label"]].dropna()

    if len(df) > MAX_SAMPLES:
        df = df.sample(MAX_SAMPLES, random_state=RANDOM_STATE)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Tokenizing data...")
    train_dataset = train_dataset.map(tokenize_batch, batched=True)
    test_dataset = test_dataset.map(tokenize_batch, batched=True)

    train_dataset = train_dataset.remove_columns(["content"])
    test_dataset = test_dataset.remove_columns(["content"])

    train_dataset.set_format("torch")
    test_dataset.set_format("torch")

    print("Loading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        logging_dir="reports/logs",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )
    mlflow.set_experiment("fake-news-transformer")
    print("Training DistilBERT...")
    with mlflow.start_run(run_name="distilbert_run"):

        mlflow.log_param("model_name", MODEL_NAME)
        mlflow.log_param("max_length", MAX_LENGTH)
        mlflow.log_param("batch_size", 8)
        mlflow.log_param("epochs", 2)
        mlflow.log_param("learning_rate", 2e-5)

        trainer.train()

        results = trainer.evaluate()

        mlflow.log_metric("eval_loss", results["eval_loss"])
        mlflow.log_metric("eval_accuracy", results["eval_accuracy"])
        mlflow.log_metric("eval_precision", results["eval_precision"])
        mlflow.log_metric("eval_recall", results["eval_recall"])
        mlflow.log_metric("eval_f1", results["eval_f1"])

    print("Evaluating model...")
    results = trainer.evaluate()
    print(results)

    print("Saving model...")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"Transformer model saved to: {OUTPUT_DIR}")