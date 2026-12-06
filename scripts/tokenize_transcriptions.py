import re
import ast
from pathlib import Path

import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "transcriptions" / "transcriptions.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "transcriptions" / "tokenized_transcriptions.csv"


def normalize_text(text):
    """Convert text to lowercase and remove unnecessary punctuation."""
    if pd.isna(text):
        return ""

    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_text(text):
    """Split normalized text into individual words."""
    if not text:
        return []

    return text.split()


def main():
    if not INPUT_FILE.exists():
        print(f"ERROR: Input file not found:\n{INPUT_FILE}")
        return

    print("Reading the existing transcription CSV...")
    print("No audio files will be processed.")

    df = pd.read_csv(INPUT_FILE)

    if "text" not in df.columns:
        print("ERROR: The CSV does not contain a 'text' column.")
        print("Available columns:", list(df.columns))
        return

    # Normalize recognized text
    df["normalized_text"] = df["text"].apply(normalize_text)

    # Tokenize the normalized text
    df["tokens"] = df["normalized_text"].apply(tokenize_text)

    # Count words in each transcript
    df["token_count"] = df["tokens"].apply(len)

    # Save token lists as readable strings in the CSV
    df["tokens"] = df["tokens"].apply(repr)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nTOKENIZATION COMPLETED SUCCESSFULLY")
    print(f"Total transcription records: {len(df)}")
    print(f"Records with non-empty text: {df['normalized_text'].ne('').sum()}")
    print(f"Records with empty text: {df['normalized_text'].eq('').sum()}")
    print(f"Total tokens: {df['token_count'].sum()}")
    print(f"\nOutput saved to:\n{OUTPUT_FILE}")

    print("\nSample results:")
    print(
        df[["filename", "text", "normalized_text", "tokens", "token_count"]]
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
