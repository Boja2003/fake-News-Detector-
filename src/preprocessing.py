import pandas as pd
import re
from pathlib import Path


RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")

FAKE_FILE = RAW_DATA_DIR / "Fake.csv"
TRUE_FILE = RAW_DATA_DIR / "True.csv"
OUTPUT_FILE = PROCESSED_DATA_DIR / "cleaned_fake_news.csv"


def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""

    text = str(text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


def load_data() -> pd.DataFrame:
    fake_df = pd.read_csv(FAKE_FILE)
    true_df = pd.read_csv(TRUE_FILE)

    fake_df["label"] = 1
    true_df["label"] = 0

    df = pd.concat([fake_df, true_df], ignore_index=True)

    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df["title"] = df["title"].fillna("").apply(clean_text)
    df["text"] = df["text"].fillna("").apply(clean_text)

    df["content"] = df["title"] + " " + df["text"]
    df["content"] = df["content"].apply(clean_text)

    df = df[["title", "text", "content", "label"]]

    df = df.drop_duplicates(subset=["content"])
    df = df[df["content"].str.len() > 50]

    return df.reset_index(drop=True)


def main():
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw data...")
    df = load_data()

    print("Preprocessing data...")
    cleaned_df = preprocess_data(df)

    cleaned_df.to_csv(OUTPUT_FILE, index=False)

    print(f"Cleaned dataset saved to: {OUTPUT_FILE}")
    print(f"Final shape: {cleaned_df.shape}")
    print("\nClass distribution:")
    print(cleaned_df["label"].value_counts())


if __name__ == "__main__":
    main()