import os
import tempfile
import streamlit as st
from audio.preprocessing import extract_features
from prediction.distress_engine import predict_emotion_mock, evaluate_distress
from alerts.dispatcher import send_alert

# Page Setup
st.set_page_config(page_title="AI Distress Detection System", page_icon="🚨", layout="wide")

st.title("🚨 AI Distress Detection System")
st.write("Real-time audio distress monitoring and alerting dashboard.")

st.divider()

# Layout Columns
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("👤 User Profile")
    user_name = st.text_input("User Name", value="Gopi")

    st.subheader("🎙️ Voice Input")
    audio_value = st.audio_input("Record voice to test distress detection")

    if audio_value is not None:
        # Save audio temporarily for librosa feature extraction
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_value.read())
            tmp_path = tmp_file.name

        st.audio(audio_value, format="audio/wav")

        with col2:
            st.subheader("📊 Live Distress Diagnostics")
            
            with st.spinner("Extracting features & evaluating audio..."):
                # Extract features for model readiness
                features = extract_features(tmp_path)
                
                # Predict emotion & evaluate distress level
                emotion, confidence = predict_emotion_mock(tmp_path)
                distress_score, is_distress = evaluate_distress(emotion, confidence)

            # Display Analysis Metrics
            c1, c2 = st.columns(2)
            c1.metric("Predicted Emotion", emotion.upper())
            c2.metric("Confidence Score", f"{confidence * 100:.1f}%")

            st.write(f"**Distress Score:** `{distress_score * 100:.1f}%`")
            st.progress(min(float(distress_score), 1.0))

            # Trigger Alerts
            if is_distress:
                st.error("🚨 HIGH DISTRESS DETECTED!")
                status_msg = send_alert(user_name, emotion, distress_score)
                st.warning(status_msg)
            else:
                st.success("✅ Normal Condition — No distress signatures detected.")

            # Clean up temporary WAV file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)