
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40
EXPECTED_FRAMES = 130


def load_audio(audio_source, is_file=True):
    """Load audio from a file path or an audio array."""
    if is_file:
        audio, _ = librosa.load(
            str(audio_source),
            sr=SAMPLE_RATE,
            mono=True
        )
    else:
        audio = np.asarray(audio_source, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("The audio file is empty.")

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    target_length = SAMPLE_RATE * DURATION

    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]

    return audio.astype(np.float32)


def extract_features(audio_path_or_array, is_file=True):
    """
    Return MFCC + delta MFCC features with shape (80, 130).

    Training and inference must use this same function.
    """
    audio = load_audio(audio_path_or_array, is_file=is_file)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=2048,
        hop_length=512
    )

    delta = librosa.feature.delta(mfcc)

    features = np.concatenate([mfcc, delta], axis=0)

    # Protect against library/version differences in frame count.
    if features.shape[1] < EXPECTED_FRAMES:
        features = np.pad(
            features,
            ((0, 0), (0, EXPECTED_FRAMES - features.shape[1]))
        )
    elif features.shape[1] > EXPECTED_FRAMES:
        features = features[:, :EXPECTED_FRAMES]

    return features.astype(np.float32)
