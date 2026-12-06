
import json
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
ALERTS_FILE = BASE_DIR / "data" / "alert_history.jsonl"


def send_alert(user_name, emotion, distress_score):
    """Log an alert locally. No SMS or external notification is sent."""
    ALERTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

    payload = {
        "user": user_name.strip() or "Anonymous",
        "timestamp": timestamp,
        "emotion": str(emotion),
        "distress_score": round(float(distress_score) * 100, 2),
        "status": "LOGGED_LOCALLY"
    }

    with ALERTS_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return {
        **payload,
        "message": "Alert recorded locally. No external notification was sent."
    }


def get_alert_history(limit=50):
    """Return recent local alert records, newest first."""
    if not ALERTS_FILE.exists():
        return []

    records = []
    with ALERTS_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return list(reversed(records[-limit:]))
