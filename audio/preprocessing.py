# audio/preprocessing.py
import librosa
import numpy as np

SAMPLE_RATE = 22050
DURATION = 3  # 3 seconds fixed duration
MAX_PAD = SAMPLE_RATE * DURATION  # 66,150 audio samples

def extract_features(audio_path_or_array, is_file=True):
    """
    Extracts 40 MFCCs + 40 Delta MFCCs (80 features per time step).
    Returns 2D feature matrix of shape: (80, 130)
    """
    if is_file:
        audio, sr = librosa.load(audio_path_or_array, sr=SAMPLE_RATE)
    else:
        audio = audio_path_or_array
        sr = SAMPLE_RATE

    # Pad or trim to exactly 3 seconds
    if len(audio) < MAX_PAD:
        audio = np.pad(audio, (0, MAX_PAD - len(audio)), mode='constant')
    else:
        audio = audio[:MAX_PAD]

    # Extract MFCCs and Delta MFCCs
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    delta_mfcc = librosa.feature.delta(mfcc)

    # Stack along axis 0 -> shape (80, 130)
    features = np.concatenate((mfcc, delta_mfcc), axis=0)
    return features