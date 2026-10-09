import datetime

def send_alert(user_name, emotion, distress_score):
    """
    Dispatches a distress notification log.
    Can be connected to Firebase Realtime Database or SMS gateways.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alert_payload = {
        "user": user_name,
        "timestamp": timestamp,
        "emotion": emotion,
        "distress_score": f"{distress_score * 100:.2f}%",
        "status": "DISPATCHED"
    }
    
    print(f"[ALERT LOGGED] {alert_payload}")
    return f"Emergency alert logged for {user_name} at {timestamp}"