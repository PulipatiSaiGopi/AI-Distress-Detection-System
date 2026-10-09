# scripts/build_metadata.py
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "metadata")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Standardized emotion mappings
RAVDESS_EMOTIONS = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fear',
    '07': 'disgust',
    '08': 'surprised'
}

CREMA_EMOTIONS = {
    'SAD': 'sad',
    'ANG': 'angry',
    'DIS': 'disgust',
    'FEA': 'fear',
    'HAP': 'happy',
    'NEU': 'neutral'
}

records = []

# 1. Parse RAVDESS
ravdess_path = os.path.join(DATA_DIR, "ravdess")
if os.path.exists(ravdess_path):
    print("Processing RAVDESS dataset...")
    for root, _, files in os.walk(ravdess_path):
        for file in files:
            if file.lower().endswith(".wav"):
                parts = file.split("-")
                if len(parts) == 7:
                    emotion_code = parts[2]
                    speaker_id = f"ravdess_{parts[6].split('.')[0]}"
                    emotion = RAVDESS_EMOTIONS.get(emotion_code)
                    
                    if emotion:
                        records.append({
                            "filepath": os.path.join(root, file),
                            "dataset": "ravdess",
                            "speaker_id": speaker_id,
                            "emotion": emotion
                        })

# 2. Parse CREMA-D (Searches data/raw/ for CREMA-D / crema / AudioWAV)
crema_count = 0
for root, _, files in os.walk(DATA_DIR):
    # Check if we are inside CREMA-D path
    if "crema" in root.lower():
        for file in files:
            if file.lower().endswith(".wav"):
                parts = file.split("_")
                if len(parts) >= 3:
                    speaker_id = f"crema_{parts[0]}"
                    emotion_code = parts[2].upper()
                    emotion = CREMA_EMOTIONS.get(emotion_code)
                    
                    if emotion:
                        records.append({
                            "filepath": os.path.join(root, file),
                            "dataset": "crema",
                            "speaker_id": speaker_id,
                            "emotion": emotion
                        })
                        crema_count += 1

print(f"Cataloged {crema_count} CREMA-D audio files.")

df = pd.DataFrame(records)

if len(df) == 0:
    print("\n⚠️ WARNING: No audio files were found under data/raw/!")
else:
    output_file = os.path.join(OUTPUT_DIR, "all_metadata.csv")
    df.to_csv(output_file, index=False)
    print(f"\n✅ Successfully generated {output_file}")
    print(f"Total audio files cataloged: {len(df)}")
    print(f"Total unique speakers: {df['speaker_id'].nunique()}")
    print("\nEmotion breakdown across both datasets:")
    print(df['emotion'].value_counts())