import streamlit as st
import tempfile
from pathlib import Path
import joblib
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from emotion_model import extract_features

st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️", layout="centered")
st.title("🎙️ Speech Emotion Recognition")
st.write("Upload a short speech audio clip (WAV, MP3, or M4A). The trained model predicts one of the RAVDESS emotion classes.")

model_path = Path("models/emotion_model.joblib")
if not model_path.exists():
    st.warning("Model not found. Train it first by running `python train.py`.")
    st.stop()

model = joblib.load(model_path)
uploaded = st.file_uploader("Upload an audio file", type=["wav", "mp3", "m4a", "ogg"])

if uploaded:
    suffix = Path(uploaded.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        audio_path = tmp.name

    st.audio(uploaded)
    try:
        features = extract_features(audio_path).reshape(1, -1)
        prediction = model.predict(features)[0]
        st.subheader(f"Predicted emotion: {prediction.title()}")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            labels = model.classes_
            order = np.argsort(probabilities)[::-1]
            fig, ax = plt.subplots()
            ax.barh(labels[order][::-1], probabilities[order][::-1])
            ax.set_xlabel("Model probability")
            ax.set_xlim(0, 1)
            st.pyplot(fig)
            st.caption("Probabilities are model scores, not certainty about a person's actual feelings.")
    except Exception as exc:
        st.error(f"Could not process this audio file: {exc}")
    finally:
        try:
            Path(audio_path).unlink(missing_ok=True)
        except Exception:
            pass

st.info("This is an educational ML demo trained on acted RAVDESS recordings. It cannot reliably determine a real person's feelings or mental state.")
