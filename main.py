
from pathlib import Path
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent
APP_PATH = BASE_DIR / "app.py"

if __name__ == "__main__":
    if not APP_PATH.exists():
        raise FileNotFoundError(f"Dashboard file not found: {APP_PATH}")

    print("VoxGuard — AI Voice Emotion Analysis")
    print("Launching the Streamlit dashboard...")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(APP_PATH)],
        cwd=str(BASE_DIR),
        check=False,
    )
