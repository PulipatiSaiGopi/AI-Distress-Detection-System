
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from prediction.distress_engine import (
    model_available,
    predict_emotion,
    evaluate_distress,
)
from alerts.dispatcher import send_alert, get_alert_history


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="VoxGuard | Voice Intelligence",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root { color-scheme: dark; }
    .stApp {
        background: linear-gradient(135deg, #080d19 0%, #10182a 55%, #101324 100%);
        color: #eef2ff;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stSidebar"] {
        background: #0b1120;
        border-right: 1px solid #26324b;
    }
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.5px;
    }
    .hero {
        padding: 30px 32px;
        border: 1px solid #293957;
        border-radius: 24px;
        background: linear-gradient(115deg, #172541 0%, #172033 55%, #211c3b 100%);
        margin-bottom: 22px;
    }
    .eyebrow {
        color: #8ea9ff;
        font-size: 12px;
        letter-spacing: 2px;
        font-weight: 700;
        text-transform: uppercase;
    }
    .hero-title {
        color: #f7f8ff;
        font-size: 38px;
        font-weight: 700;
        margin: 8px 0;
    }
    .hero-copy {
        color: #aab8d3;
        font-size: 15px;
        max-width: 720px;
        line-height: 1.65;
    }
    .section-label {
        color: #91a5c9;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.7px;
        text-transform: uppercase;
        margin: 12px 0;
    }
    .panel {
        background: rgba(19, 29, 49, 0.92);
        border: 1px solid #293751;
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 16px;
    }
    .metric-label {
        color: #9baecc;
        font-size: 13px;
    }
    .metric-value {
        color: #f6f8ff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 28px;
        font-weight: 700;
        margin-top: 5px;
    }
    .muted { color: #9baecc; font-size: 13px; }
    .stButton > button {
        border-radius: 12px;
        min-height: 46px;
        font-weight: 700;
        border: 1px solid #526ce5;
        background: linear-gradient(90deg, #536dfe, #7959ed);
        color: white;
    }
    .stButton > button:hover {
        border-color: #a5b4fc;
        color: white;
        filter: brightness(1.08);
    }
    div[data-testid="stMetric"] {
        background: #131d31;
        border: 1px solid #293751;
        border-radius: 16px;
        padding: 15px;
    }
    div[data-testid="stAlert"] { border-radius: 12px; }
    hr { border-color: #293751; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🎙️ VoxGuard")
    st.caption("VOICE INTELLIGENCE PLATFORM")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Analyze Voice", "Alert History", "About Project"],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("**SYSTEM STATUS**")

    if model_available():
        st.success("Trained model files found")
    else:
        st.warning("Trained model not found")

    st.caption("Prototype • Local analysis only")
    st.caption("No emergency services are contacted by this app.")


# ---------------- HELPERS ----------------
def metric_card(label, value, detail=""):
    st.markdown(
        f"""
        <div class="panel">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="muted">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def save_audio(upload):
    suffix = Path(upload.name).suffix.lower() if hasattr(upload, "name") else ".wav"
    if suffix not in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}:
        suffix = ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(upload.getvalue())
        return temp.name


def show_history():
    records = get_alert_history()
    if not records:
        st.info("No alerts have been logged yet.")
        return

    df = pd.DataFrame(records)
    display_columns = [
        c for c in ["timestamp", "user", "emotion", "distress_score", "status"]
        if c in df.columns
    ]
    st.dataframe(
        df[display_columns],
        use_container_width=True,
        hide_index=True,
    )


# ---------------- HERO ----------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI • AUDIO ANALYTICS • PROTOTYPE</div>
        <div class="hero-title">VoxGuard Voice Intelligence</div>
        <div class="hero-copy">
            Analyze vocal emotion from recorded or uploaded audio.
            Explore model predictions and maintain a transparent local
            record of potential distress indicators.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------- OVERVIEW ----------------
if page == "Overview":
    st.markdown("### Your analysis workspace")
    st.markdown(
        '<div class="muted">A voice-based emotion recognition prototype '
        'for research and demonstration.</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    history = get_alert_history()
    recent = history[0] if history else None

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("LOCAL ALERT LOGS", str(len(history)), "Saved on this computer")
    with c2:
        metric_card(
            "MODEL STATUS",
            "Ready" if model_available() else "Not trained",
            "Keras model + class labels required",
        )
    with c3:
        metric_card(
            "LATEST LOG",
            recent["emotion"].title() if recent else "—",
            recent["timestamp"] if recent else "No local alert recorded",
        )

    st.markdown("### Quick actions")
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="panel"><h3>🎧 Analyze a voice sample</h3>'
            '<p class="muted">Record audio or upload an existing recording '
            'to run the emotion model.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open voice analysis →", use_container_width=True):
            st.session_state["navigate_to_analysis"] = True
            st.rerun()

    with right:
        st.markdown(
            '<div class="panel"><h3>📋 Review alert history</h3>'
            '<p class="muted">Review locally logged potential distress '
            'indicators and their timestamps.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("View alert history →", use_container_width=True):
            st.session_state["navigate_to_history"] = True
            st.rerun()

    if st.session_state.pop("navigate_to_analysis", False):
        st.info("Choose **Analyze Voice** in the sidebar to continue.")
    if st.session_state.pop("navigate_to_history", False):
        st.info("Choose **Alert History** in the sidebar to continue.")

    st.markdown("### Workflow")
    st.markdown(
        """
        **01 — Input:** Record a voice sample or upload an audio file.  
        **02 — Analyze:** Extract audio features and run the trained model.  
        **03 — Review:** Inspect the predicted emotion and its confidence.  
        **04 — Log:** Potential distress indicators can be recorded locally.
        """
    )


# ---------------- VOICE ANALYSIS ----------------
elif page == "Analyze Voice":
    st.markdown("### 🎧 Voice analysis lab")
    st.markdown(
        '<div class="muted">Use a short, clear recording. '
        'The model needs to be trained before predictions are available.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        user_name = st.text_input(
            "Session label (optional)",
            placeholder="e.g. Sample 01",
            max_chars=80,
        )

        input_method = st.radio(
            "Audio source",
            ["Record microphone", "Upload audio"],
            horizontal=True,
        )

        audio_file = None

        if input_method == "Record microphone":
            audio_file = st.audio_input(
                "Record a voice sample",
                help="Record a short sample in a quiet environment.",
            )
        else:
            audio_file = st.file_uploader(
                "Upload audio",
                type=["wav", "mp3", "m4a", "ogg", "flac"],
                help="Supported formats depend on the installed audio codecs.",
            )

        if audio_file is not None:
            st.audio(audio_file)

        analyze = st.button(
            "✦ Analyze voice sample",
            type="primary",
            use_container_width=True,
            disabled=audio_file is None,
        )

    if analyze and audio_file is not None:
        if not model_available():
            st.error(
                "The trained model is not available. No prediction was made. "
                "Complete the dataset preparation and model-training steps "
                "described in the project setup."
            )
        else:
            temp_path = None
            try:
                with st.spinner("Extracting features and running the model..."):
                    temp_path = save_audio(audio_file)
                    emotion, confidence, probabilities = predict_emotion(temp_path)
                    distress_score, is_distress = evaluate_distress(
                        emotion, confidence
                    )

                st.session_state["last_analysis"] = {
                    "emotion": emotion,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "distress_score": distress_score,
                    "is_distress": is_distress,
                    "label": user_name.strip() or "Anonymous",
                }

            except Exception as exc:
                st.error(
                    f"Analysis failed: {exc}\n\n"
                    "Check the audio format, model input shape, and saved class labels."
                )
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    result = st.session_state.get("last_analysis")

    if result:
        st.markdown("### Analysis results")
        st.caption(
            f"Session label: {result['label']} • "
            "Results are from the most recent successful analysis."
        )

        a, b, c = st.columns(3)
        a.metric("Predicted emotion", result["emotion"].title())
        b.metric("Model confidence", f"{result['confidence'] * 100:.1f}%")
        c.metric("Experimental indicator", f"{result['distress_score'] * 100:.1f}%")

        st.markdown("#### Emotion probability distribution")
        probability_df = pd.DataFrame(
            {
                "Emotion": list(result["probabilities"].keys()),
                "Probability (%)": [
                    round(value * 100, 2)
                    for value in result["probabilities"].values()
                ],
            }
        ).set_index("Emotion")
        st.bar_chart(probability_df, y="Probability (%)", horizontal=True)

        if result["is_distress"]:
            st.error(
                "Potential distress-related emotion detected. "
                "This experimental result is not confirmation of an emergency."
            )
            if st.button("Log potential distress indicator"):
                record = send_alert(
                    result["label"],
                    result["emotion"],
                    result["distress_score"],
                )
                st.warning(record["message"])
        else:
            st.info(
                "The current rule did not flag this sample. "
                "This does not prove the speaker is safe or that no emergency exists."
            )

        st.caption(
            "Model confidence measures the model's preference among its trained "
            "classes. It is not the probability that an emergency is occurring."
        )


# ---------------- ALERT HISTORY ----------------
elif page == "Alert History":
    st.markdown("### 📋 Local alert history")
    st.caption("Only potential distress indicators explicitly logged by the user appear here.")
    show_history()

    st.warning(
        "These entries are stored locally. This application does not send "
        "SMS messages, emails, or calls to emergency services."
    )


# ---------------- ABOUT ----------------
elif page == "About Project":
    st.markdown("### About the research prototype")
    st.markdown(
        """
        **Project:** AI-Based Distress Detection and Emergency Communication
        System Through Voice Analytics

        **Objective:** Explore whether speech features and a trained emotion
        classifier can identify vocal patterns associated with selected emotions.

        **Pipeline**
        1. Audio input
        2. Standardized audio preprocessing
        3. MFCC and delta-MFCC feature extraction
        4. CNN + BiLSTM emotion classification
        5. Experimental indicator and local logging

        **Important limitations**
        - Emotion classification is not the same as emergency detection.
        - RAVDESS and CREMA-D contain acted emotional speech, not verified
          emergency calls.
        - Performance must be measured on a held-out test set.
        - Alerts are stored locally; no external notification is configured.
        """
    )
