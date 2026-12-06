
import pandas as pd
from collections import Counter
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

file_path = PROJECT_ROOT / "data" / "transcriptions" / "transcriptions.csv"

print("Loading existing transcription CSV...")
df = pd.read_csv(file_path)

print("\nTotal records:", len(df))

# Extract non-empty transcriptions
texts = df["text"].fillna("").astype(str)

# Convert to lowercase and extract words
all_words = []

for text in texts:
    words = re.findall(r"\b[a-zA-Z']+\b", text.lower())
    all_words.extend(words)

word_counts = Counter(all_words)

print("\nTotal words:", len(all_words))
print("\nTop 30 most frequent words:")

for word, count in word_counts.most_common(30):
    print(f"{word}: {count}")

# Check relevant distress-related words
keywords = [
    "help", "scared", "afraid", "fear", "danger",
    "hurt", "pain", "stop", "emergency", "police",
    "ambulance", "kill", "die", "threat", "attack",
    "sad", "angry", "cry", "scream", "alone"
]

print("\nDISTRESS-RELATED WORD FREQUENCIES")

for word in keywords:
    print(f"{word}: {word_counts.get(word, 0)}")

# Save vocabulary
output_path = PROJECT_ROOT / "data" / "transcriptions" / "transcription_vocabulary.csv"

vocab_df = pd.DataFrame(
    word_counts.most_common(),
    columns=["word", "frequency"]
)

vocab_df.to_csv(output_path, index=False)

print("\nVocabulary saved to:")
print(output_path)
