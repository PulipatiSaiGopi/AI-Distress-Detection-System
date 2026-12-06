from pathlib import Path
import csv
import os
import time
from datetime import timedelta

import numpy as np
import soundfile as sf
import librosa
from faster_whisper import WhisperModel


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "transcriptions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "transcriptions.csv"

# Whisper model configuration
MODEL_NAME = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

# Audio configuration
TARGET_SAMPLE_RATE = 16000
AUDIO_LANGUAGE = "en"

# Save and print progress after this many files.
PROGRESS_INTERVAL = 10

# Set to None to process every WAV file.
# For testing, temporarily set to 10 or 100.
MAX_FILES = None

# Whisper decoding configuration
BEAM_SIZE = 5
USE_VAD = True

# CSV columns
CSV_COLUMNS = [
    "fileid",
    "dataset",
    "filename",
    "filepath",
    "text",
    "language",
    "status",
    "error",
]


# ============================================================
# 2. DISCOVER AUDIO FILES
# ============================================================

def discover_audio_files():
    """Find WAV files under data/raw."""

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )

    files = sorted(
        DATASET_ROOT.rglob("*"),
        key=lambda path: str(path).lower()
    )

    audio_files = [
        path for path in files
        if path.is_file() and path.suffix.lower() == ".wav"
    ]

    if MAX_FILES is not None:
        audio_files = audio_files[:MAX_FILES]

    return audio_files


# ============================================================
# 3. LOAD PREVIOUS RESULTS
# ============================================================

def load_previous_results():
    """
    Load previously saved CSV rows.

    Successful rows are preserved and skipped on subsequent runs.
    Failed rows can be retried.
    """

    previous_results = {}

    if not OUTPUT_CSV.exists():
        return previous_results

    try:
        with OUTPUT_CSV.open(
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            for row in reader:
                fileid = row.get("fileid", "").strip()

                if fileid:
                    previous_results[fileid] = row

    except (OSError, csv.Error, UnicodeError) as error:
        raise RuntimeError(
            f"Could not read existing CSV: {error}"
        ) from error

    return previous_results


# ============================================================
# 4. SAVE RESULTS SAFELY
# ============================================================

def save_results(results):
    """
    Write all saved results to a temporary CSV first,
    then replace the previous CSV.

    This reduces the chance of leaving a partially written
    output file if the program is interrupted during saving.
    """

    temporary_csv = OUTPUT_CSV.with_suffix(".tmp")

    with temporary_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS,
            extrasaction="ignore"
        )

        writer.writeheader()

        for row in results.values():
            writer.writerow(row)

        csv_file.flush()
        os.fsync(csv_file.fileno())

    os.replace(temporary_csv, OUTPUT_CSV)


# ============================================================
# 5. LOAD AND PREPARE AUDIO
# ============================================================

def load_audio(audio_path):
    """
    Read a WAV file with SoundFile, convert stereo to mono,
    resample to 16 kHz when necessary, and return float32 audio.

    Passing a NumPy array to Faster-Whisper avoids its normal
    file-decoding path.
    """

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=False
    )

    # Convert stereo or multichannel audio to mono.
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio is empty or has an invalid shape.")

    # Resample if the original sample rate differs from 16 kHz.
    if sample_rate != TARGET_SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=TARGET_SAMPLE_RATE
        )

    audio = np.asarray(audio, dtype=np.float32)

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite values.")

    return audio


# ============================================================
# 6. TRANSCRIBE ONE FILE
# ============================================================

def transcribe_file(model, audio_path):
    """Transcribe one WAV file and return its text and language."""

    audio = load_audio(audio_path)

    segments, info = model.transcribe(
        audio,
        language=AUDIO_LANGUAGE,
        beam_size=BEAM_SIZE,
        vad_filter=USE_VAD
    )

    # Faster-Whisper generates segments lazily.
    # Iterating through them completes the transcription.
    transcript = " ".join(
        segment.text.strip()
        for segment in segments
        if segment.text.strip()
    ).strip()

    return transcript, info.language


# ============================================================
# 7. MAIN PROCESSING FUNCTION
# ============================================================

def main():

    start_time = time.time()

    print("=" * 65)
    print("AI DISTRESS DETECTION - ASR TRANSCRIPTION")
    print("=" * 65)

    audio_files = discover_audio_files()

    if not audio_files:
        raise FileNotFoundError(
            f"No WAV files found under: {DATASET_ROOT}"
        )

    print(f"Dataset directory : {DATASET_ROOT}")
    print(f"Total files       : {len(audio_files)}")
    print(f"Output CSV        : {OUTPUT_CSV}")
    print(f"Model             : {MODEL_NAME}")
    print(f"Device            : {DEVICE}")
    print(f"Compute type      : {COMPUTE_TYPE}")

    # Restore previously saved results.
    results = load_previous_results()

    # Remove records for files no longer present in the
    # currently selected input list.
    current_fileids = {
        f"{path.relative_to(DATASET_ROOT).as_posix()}"
        for path in audio_files
    }

    results = {
        fileid: row
        for fileid, row in results.items()
        if fileid in current_fileids
    }

    # Successful rows are skipped.
    completed_ids = {
        fileid
        for fileid, row in results.items()
        if row.get("status", "").strip().lower() == "success"
    }

    remaining_files = [
        path for path in audio_files
        if path.relative_to(DATASET_ROOT).as_posix()
        not in completed_ids
    ]

    print(f"Already successful: {len(completed_ids)}")
    print(f"Remaining files   : {len(remaining_files)}")

    # Save the existing results before processing starts.
    save_results(results)

    if not remaining_files:
        print("\nAll selected audio files already have successful results.")
        print(f"CSV: {OUTPUT_CSV}")
        return

    print("\nLoading Faster-Whisper model...")

    model = WhisperModel(
        MODEL_NAME,
        device=DEVICE,
        compute_type=COMPUTE_TYPE
    )

    print("Model loaded successfully.")
    print("\nStarting transcription...\n")

    total_remaining = len(remaining_files)
    success_count = len(completed_ids)
    failed_count = 0

    for index, audio_path in enumerate(remaining_files, start=1):

        fileid = audio_path.relative_to(DATASET_ROOT).as_posix()
        relative_path = audio_path.relative_to(DATASET_ROOT)
        dataset_name = relative_path.parts[0]

        row = {
            "fileid": fileid,
            "dataset": dataset_name,
            "filename": audio_path.name,
            "filepath": str(audio_path.resolve()),
            "text": "",
            "language": "",
            "status": "",
            "error": "",
        }

        print(
            f"[{index}/{total_remaining}] "
            f"Transcribing: {audio_path.name}"
        )

        try:
            transcript, language = transcribe_file(
                model,
                audio_path
            )

            row["text"] = transcript
            row["language"] = language
            row["status"] = "success"
            row["error"] = ""

            success_count += 1

            print(f"Text: {transcript or '[No speech detected]'}")

        except Exception as error:
            row["status"] = "failed"
            row["error"] = str(error)[:1000]

            failed_count += 1

            print(f"ERROR: {error}")

        # Update the result dictionary.
        results[fileid] = row

        # Save after every file so that successful work is retained.
        # This is deliberately conservative for interruption recovery.
        save_results(results)

        # Show progress and estimated remaining time.
        if (
            index % PROGRESS_INTERVAL == 0
            or index == total_remaining
        ):

            elapsed = time.time() - start_time

            processed_this_run = index

            average_time = elapsed / processed_this_run

            estimated_remaining = (
                average_time
                * (total_remaining - processed_this_run)
            )

            print("\n" + "-" * 65)
            print(f"Processed this run : {processed_this_run}/{total_remaining}")
            print(f"Successful overall : {success_count}")
            print(f"Failed this run    : {failed_count}")
            print(
                "Elapsed time       : "
                f"{timedelta(seconds=int(elapsed))}"
            )
            print(
                "Estimated remaining: "
                f"{timedelta(seconds=int(estimated_remaining))}"
            )
            print(f"Saved CSV          : {OUTPUT_CSV}")
            print("-" * 65 + "\n")

    # Final save.
    save_results(results)

    total_elapsed = time.time() - start_time

    overall_success = sum(
        row.get("status", "").strip().lower() == "success"
        for row in results.values()
    )

    overall_failed = sum(
        row.get("status", "").strip().lower() == "failed"
        for row in results.values()
    )

    print("\n" + "=" * 65)
    print("TRANSCRIPTION FINISHED")
    print("=" * 65)
    print(f"Audio files selected : {len(audio_files)}")
    print(f"Successful records   : {overall_success}")
    print(f"Failed records       : {overall_failed}")
    print(f"Total elapsed time   : {timedelta(seconds=int(total_elapsed))}")
    print(f"CSV saved at         : {OUTPUT_CSV}")

    if overall_failed:
        print(
            "\nSome files failed. You can run the script again "
            "to retry failed files."
        )

    print("=" * 65)


# ============================================================
# 8. RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    main()

