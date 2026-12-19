"""Shared audio feature extraction for training and inference."""
from pathlib import Path
import numpy as np
import librosa

SAMPLE_RATE = 22050
DURATION = 3.0
SAMPLES = int(SAMPLE_RATE * DURATION)

def extract_features(audio_path):
    y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, duration=DURATION)
    if len(y) < SAMPLES:
        y = np.pad(y, (0, SAMPLES - len(y)))
    else:
        y = y[:SAMPLES]

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=32)
    features = np.concatenate([
        np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
        np.mean(chroma, axis=1), np.mean(mel, axis=1)
    ])
    return features.astype(np.float32)

EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

def emotion_from_filename(filename):
    # RAVDESS filename: modality-channel-emotion-intensity-statement-repetition-actor.wav
    parts = Path(filename).stem.split("-")
    if len(parts) != 7:
        return None
    return EMOTIONS.get(parts[2])
