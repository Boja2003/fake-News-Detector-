import pandas as pd
import joblib
from pathlib import Path
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


DATA_PATH = Path("data/processed/cleaned_fake_news.csv")
MODEL_DIR = Path("models/baseline")
MODEL_PATH = MODEL_DIR / "baseline_model.joblib"

import mlflow

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("fake-news-detection")
def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned dataset...")
    df = pd.read_csv(DATA_PATH)

    X = df["content"]
    y = df["label"]

    mlflow.set_experiment("fake-news-detection")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    with mlflow.start_run(run_name="baseline_tfidf_logistic_regression"):
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("vectorizer", "TfidfVectorizer")
        mlflow.log_param("max_features", 50000)
        mlflow.log_param("ngram_range", "(1,2)")

        print("Training baseline model...")
        pipeline.fit(X_train, y_train)

        print("Evaluating model...")
        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test,
            y_pred,
            target_names=["Real", "Fake"],
            output_dict=True
        )

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision_fake", report["Fake"]["precision"])
        mlflow.log_metric("recall_fake", report["Fake"]["recall"])
        mlflow.log_metric("f1_fake", report["Fake"]["f1-score"])
        mlflow.log_metric("precision_real", report["Real"]["precision"])
        mlflow.log_metric("recall_real", report["Real"]["recall"])
        mlflow.log_metric("f1_real", report["Real"]["f1-score"])

        print("\nAccuracy:")
        print(accuracy)

        print("\nClassification report:")
        print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

        print("\nConfusion matrix:")
        print(confusion_matrix(y_test, y_pred))

        joblib.dump(pipeline, MODEL_PATH)
        mlflow.sklearn.log_model(pipeline, "baseline_model")

        print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()