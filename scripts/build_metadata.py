
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "metadata"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprised",
}

CREMA_EMOTIONS = {
    "SAD": "sad",
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
}


def find_dataset_directories():
    ravdess_dirs = []
    crema_dirs = []

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    for path in DATA_DIR.rglob("*"):
        if not path.is_dir():
            continue
        name = path.name.lower()

        if "ravdess" in name:
            ravdess_dirs.append(path)
        if "crema" in name:
            crema_dirs.append(path)

    return ravdess_dirs, crema_dirs


def main():
    records = []
    ravdess_dirs, crema_dirs = find_dataset_directories()

    # RAVDESS: filenames contain seven hyphen-separated fields.
    for folder in ravdess_dirs:
        for audio_path in folder.rglob("*.wav"):
            parts = audio_path.name.split("-")
            if len(parts) != 7:
                continue

            emotion = RAVDESS_EMOTIONS.get(parts[2])
            if emotion is None:
                continue

            records.append({
                "filepath": str(audio_path.resolve()),
                "dataset": "ravdess",
                "speaker_id": f"ravdess_{parts[6].split('.')[0]}",
                "emotion": emotion,
            })

    # CREMA-D: filenames look like 1001_DFA_ANG_XX.wav.
    for folder in crema_dirs:
        for audio_path in folder.rglob("*.wav"):
            parts = audio_path.name.split("_")
            if len(parts) < 4:
                continue

            emotion = CREMA_EMOTIONS.get(parts[2].upper())
            if emotion is None:
                continue

            records.append({
                "filepath": str(audio_path.resolve()),
                "dataset": "crema",
                "speaker_id": f"crema_{parts[0]}",
                "emotion": emotion,
            })

    df = pd.DataFrame(records).drop_duplicates(subset=["filepath"])

    if df.empty:
        raise RuntimeError(
            f"No valid WAV files found. Check dataset folders inside {DATA_DIR}"
        )

    output_path = OUTPUT_DIR / "all_metadata.csv"
    df.to_csv(output_path, index=False)

    print(f"\nMetadata saved: {output_path}")
    print(f"Total audio files: {len(df)}")
    print(f"Unique speakers: {df['speaker_id'].nunique()}")
    print("\nSamples by dataset:")
    print(df["dataset"].value_counts())
    print("\nSamples by emotion:")
    print(df["emotion"].value_counts())


if __name__ == "__main__":
    main()
