
import re
from pathlib import Path

# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load distress vocabulary
VOCABULARY_FILE = (
    PROJECT_ROOT / "data" / "transcriptions" / "distress_words.txt"
)


def load_distress_vocabulary():
    """Load distress words and phrases from the text file."""

    if not VOCABULARY_FILE.exists():
        raise FileNotFoundError(
            f"Distress vocabulary not found: {VOCABULARY_FILE}"
        )

    with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
        terms = [
            line.strip().lower()
            for line in file
            if line.strip()
        ]

    return terms


def detect_distress(text):
    """Detect distress-related words and phrases in text."""

    if not isinstance(text, str):
        text = ""

    normalized_text = text.lower()
    normalized_text = re.sub(r"[^\w\s']", " ", normalized_text)
    normalized_text = re.sub(r"\s+", " ", normalized_text).strip()

    distress_terms = load_distress_vocabulary()

    matched_phrases = []

    for term in distress_terms:
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"

        if re.search(pattern, normalized_text):
            matched_phrases.append(term)

    return {
        "distress_detected": len(matched_phrases) > 0,
        "matched_phrases": matched_phrases,
        "normalized_text": normalized_text
    }


# Test the detector
if __name__ == "__main__":

    test_sentences = [
        "Please help me!",
        "I am scared and I need help.",
        "The weather is nice today.",
        "Call an ambulance immediately.",
        "I am happy to see you.",
        "Someone is following me.",
        "I am feeling pain.",
        "I want to save money."
    ]

    for sentence in test_sentences:

        result = detect_distress(sentence)

        print("\nInput:", sentence)
        print("Distress detected:", result["distress_detected"])
        print("Matched phrases:", result["matched_phrases"])
