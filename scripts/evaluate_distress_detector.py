import ast
from pathlib import Path

import pandas as pd

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from prediction.distress_text_detector import detect_distress

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "transcriptions"
    / "tokenized_transcriptions.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "transcriptions"
    / "distress_detection_results.csv"
)


def main():
    print("Loading existing tokenized transcriptions...")
    print("No audio files will be processed.")

    df = pd.read_csv(INPUT_FILE)

    results = df["text"].fillna("").apply(detect_distress)

    df["distress_detected"] = results.apply(
        lambda result: result["distress_detected"]
    )

    df["matched_phrases"] = results.apply(
        lambda result: ", ".join(result["matched_phrases"])
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    detected = int(df["distress_detected"].sum())
    not_detected = len(df) - detected

    print("\nDISTRESS DETECTION EVALUATION COMPLETED")
    print(f"Total records: {len(df)}")
    print(f"Records with matching phrases: {detected}")
    print(f"Records without matching phrases: {not_detected}")

    print(f"\nResults saved to:\n{OUTPUT_FILE}")

    print("\nSample detected records:")

    matches = df[df["distress_detected"]]

    if not matches.empty:
        print(
            matches[
                ["filename", "text", "matched_phrases"]
            ].head(10).to_string(index=False)
        )
    else:
        print("No configured distress phrases were found.")


if __name__ == "__main__":
    main()