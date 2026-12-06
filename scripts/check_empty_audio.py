from pathlib import Path

import pandas as pd
import soundfile as sf
import numpy as np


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
    / "empty_audio_inspection.csv"
)


def inspect_audio(filepath):
    """Check whether an audio file can be read and contains signal."""

    try:
        audio, sample_rate = sf.read(
            filepath,
            dtype="float32",
            always_2d=False
        )

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        duration = len(audio) / sample_rate if sample_rate else 0
        peak_amplitude = float(np.max(np.abs(audio))) if len(audio) else 0
        rms_amplitude = (
            float(np.sqrt(np.mean(audio ** 2)))
            if len(audio)
            else 0
        )

        return {
            "audio_readable": True,
            "sample_rate": sample_rate,
            "duration_seconds": round(duration, 3),
            "peak_amplitude": round(peak_amplitude, 6),
            "rms_amplitude": round(rms_amplitude, 6),
            "inspection_error": ""
        }

    except Exception as error:
        return {
            "audio_readable": False,
            "sample_rate": None,
            "duration_seconds": None,
            "peak_amplitude": None,
            "rms_amplitude": None,
            "inspection_error": str(error)
        }


def main():

    if not EMPTY_CSV.exists():
        raise FileNotFoundError(
            f"Empty transcript report not found: {EMPTY_CSV}"
        )

    df = pd.read_csv(EMPTY_CSV)

    print("Empty recordings to inspect:", len(df))

    inspection_results = []

    for _, row in df.iterrows():

        filepath = Path(row["filepath"])

        result = inspect_audio(str(filepath))

        inspection_results.append({
            "dataset": row["dataset"],
            "filename": row["filename"],
            "filepath": str(filepath),
            **result
        })

        print(
            f"{row['filename']} | "
            f"Readable: {result['audio_readable']} | "
            f"Duration: {result['duration_seconds']} seconds | "
            f"RMS: {result['rms_amplitude']}"
        )

    result_df = pd.DataFrame(inspection_results)

    result_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nInspection completed.")
    print("Readable files:", result_df["audio_readable"].sum())
    print("Unreadable files:", (~result_df["audio_readable"]).sum())
    print("Report saved to:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
