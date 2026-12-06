from pathlib import Path
import csv

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from faster_whisper import WhisperModel


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EMPTY_CSV = (
    PROJECT_ROOT
    / "data"
    / "transcriptions"
    / "empty_transcriptions.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "transcriptions"
    / "empty_transcription_retries.csv"
)

TARGET_SAMPLE_RATE = 16000


# --------------------------------------------------
# 2. LOAD AUDIO
# --------------------------------------------------

def load_audio(filepath):

    audio, sample_rate = sf.read(
        str(filepath),
        dtype="float32",
        always_2d=False
    )

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if audio.size == 0:
        raise ValueError("Audio file is empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    peak = float(np.max(np.abs(audio)))

    # Do not amplify a completely silent recording.
    if peak == 0:
        raise ValueError("Audio contains only digital silence.")

    # Normalize very quiet recordings without clipping.
    if peak < 0.1:
        audio = audio / peak * 0.5

    if sample_rate != TARGET_SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=TARGET_SAMPLE_RATE
        )

    return np.asarray(audio, dtype=np.float32)


# --------------------------------------------------
# 3. MAIN
# --------------------------------------------------

def main():

    if not EMPTY_CSV.exists():
        raise FileNotFoundError(
            f"Missing input file: {EMPTY_CSV}"
        )

    empty_df = pd.read_csv(EMPTY_CSV)

    print("Files to retry:", len(empty_df))

    print("\nLoading Faster-Whisper model...")

    model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

    print("Model loaded successfully.")

    columns = [
        "dataset",
        "filename",
        "filepath",
        "text",
        "language",
        "status",
        "error"
    ]

    results = []

    for index, row in empty_df.iterrows():

        filepath = Path(row["filepath"])

        print(
            f"\n[{index + 1}/{len(empty_df)}] "
            f"{filepath.name}"
        )

        result = {
            "dataset": row["dataset"],
            "filename": row["filename"],
            "filepath": str(filepath),
            "text": "",
            "language": "",
            "status": "",
            "error": ""
        }

        try:
            audio = load_audio(filepath)

            segments, info = model.transcribe(
                audio,
                language="en",
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False
            )

            text = " ".join(
                segment.text.strip()
                for segment in segments
                if segment.text.strip()
            ).strip()

            result["text"] = text
            result["language"] = info.language

            if text:
                result["status"] = "success"
                print("Transcript:", text)
            else:
                result["status"] = "empty"
                print("No speech recognized.")

        except Exception as error:
            result["status"] = "failed"
            result["error"] = str(error)
            print("Error:", error)

        results.append(result)

        # Save progress after every file.
        pd.DataFrame(
            results,
            columns=columns
        ).to_csv(
            OUTPUT_CSV,
            index=False,
            encoding="utf-8-sig"
        )

    result_df = pd.DataFrame(results)

    print("\n" + "=" * 50)
    print("RETRY COMPLETED")
    print("=" * 50)

    print(
        result_df["status"].value_counts(dropna=False)
    )

    print("\nRetry results saved to:")
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()