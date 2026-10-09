import numpy as np

# Defined emotion classes matching dataset labels
EMOTION_CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']
DISTRESS_EMOTIONS = ['angry', 'fear', 'sad']
DISTRESS_THRESHOLD = 0.60  # 60% threshold for alert trigger

def predict_emotion_mock(audio_path):
    """
    Placeholder/mock prediction function for UI testing.
    Replace with model.predict() once your Keras model is trained.
    """
    # Simulate prediction probabilities across classes
    probs = np.random.dirichlet(np.ones(len(EMOTION_CLASSES)), size=1)[0]
    pred_idx = np.argmax(probs)
    
    predicted_emotion = EMOTION_CLASSES[pred_idx]
    confidence = float(probs[pred_idx])
    
    return predicted_emotion, confidence

def evaluate_distress(predicted_emotion, confidence):
    """
    Calculates distress score based on high-risk emotion detection.
    """
    if predicted_emotion in DISTRESS_EMOTIONS:
        distress_score = confidence
    else:
        distress_score = 1.0 - confidence
        
    is_distress = distress_score >= DISTRESS_THRESHOLD
    return distress_score, is_distress