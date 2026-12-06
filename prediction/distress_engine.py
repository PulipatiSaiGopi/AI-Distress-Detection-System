
from pathlib import Path

import numpy as np
import tensorflow as tf

from audio.preprocessing import extract_features

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "best_emotion_model.keras"
CLASSES_PATH = BASE_DIR / "model" / "classes.npy"

# These are emotion categories, not proof of an emergency.
DISTRESS_EMOTIONS = {"angry", "fear", "fearful", "sad"}


def model_available():
    return MODEL_PATH.is_file() and CLASSES_PATH.is_file()


def predict_emotion(audio_path):
    """
    Predict emotion using the trained Keras model.

    Returns (emotion, confidence, probabilities).
    """
    if not model_available():
        raise FileNotFoundError(
            "Trained model not found. Train the model first using "
            "python scripts/train_model.py."
        )

    features = extract_features(audio_path, is_file=True)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    classes = np.load(CLASSES_PATH, allow_pickle=False).astype(str)

    # Expected CNN input: (batch, 80, 130, 1)
    model_input = features[np.newaxis, ..., np.newaxis]

    probabilities = model.predict(model_input, verbose=0)[0]

    if len(probabilities) != len(classes):
        raise ValueError(
            "The number of model outputs does not match the saved class labels."
        )

    best_index = int(np.argmax(probabilities))
    emotion = str(classes[best_index])
    confidence = float(probabilities[best_index])

    probability_map = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }

    return emotion, confidence, probability_map


def evaluate_distress(emotion, confidence):
    """
    A simple experimental emotion-based risk indicator.

    This is NOT a clinically or operationally validated emergency score.
    """
    emotion = emotion.strip().lower()

    if emotion in DISTRESS_EMOTIONS:
        score = float(np.clip(confidence, 0.0, 1.0))
    else:
        score = 0.0

    # Conservative demo threshold; validate on an appropriate test set
    # before using for any real-world decisions.
    is_distress = emotion in DISTRESS_EMOTIONS and score >= 0.60

    return score, is_distress
