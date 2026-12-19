"""Train a baseline speech-emotion classifier on RAVDESS."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from emotion_model import extract_features, emotion_from_filename

DATA_ROOT = Path("data/ravdess")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

audio_files = list(DATA_ROOT.rglob("*.wav"))
if not audio_files:
    raise SystemExit("No WAV files found. Run: python download_data.py")

X, y = [], []
print(f"Found {len(audio_files)} WAV files. Extracting features...")
for i, path in enumerate(audio_files, 1):
    label = emotion_from_filename(path.name)
    if label is None:
        continue
    try:
        X.append(extract_features(path))
        y.append(label)
    except Exception as exc:
        print(f"Skipping {path.name}: {exc}")
    if i % 100 == 0:
        print(f"Processed {i}/{len(audio_files)}")

if len(X) < 10:
    raise SystemExit("Not enough valid audio files were processed.")

X = np.asarray(X)
y = np.asarray(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, pred), 4))
print("\nClassification report:\n", classification_report(y_test, pred, zero_division=0))
print("\nConfusion matrix:\n", confusion_matrix(y_test, pred, labels=sorted(set(y))))

joblib.dump(model, MODEL_DIR / "emotion_model.joblib")
joblib.dump(sorted(set(y)), MODEL_DIR / "classes.joblib")
print("\nSaved model to models/emotion_model.joblib")
