# CodeAlpha Task 2: Emotion Recognition from Speech

A beginner-friendly machine-learning project that extracts audio features (MFCC, chroma and mel-spectrogram summaries) from RAVDESS speech recordings and trains a Random Forest classifier. A Streamlit app accepts an audio clip and displays the predicted dataset emotion class.

## Dataset
Use the RAVDESS **Audio_Speech_Actors_01-24.zip** speech-only archive from:
https://zenodo.org/records/1188976

The dataset is not bundled in this project ZIP because it is a large separate download. Run `python download_data.py` to download and extract it automatically. Check the dataset record for its license and citation requirements before redistribution.

## Run in Google Colab (recommended)
1. Open https://colab.research.google.com/ and create a new notebook.
2. Upload this project ZIP to Colab, then run:

```python
!unzip -q CodeAlpha_Task2_Emotion_Recognition.zip
%cd CodeAlpha_Task2_Emotion_Recognition
!pip install -r requirements.txt
!python download_data.py
!python train.py
```

3. Launch the app:

```python
!streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.enableCORS false --server.enableXsrfProtection false > /content/streamlit.log 2>&1 &
from google.colab import output
print(output.eval_js('google.colab.kernel.proxyPort(8501)'))
```

Open the printed URL. If the app does not load, inspect `!tail -80 /content/streamlit.log`.

## Run locally
Install Python 3.10 or 3.11, unzip the project, then:

```bash
python -m venv venv
# Windows:
venv\\Scripts\\activate
pip install -r requirements.txt
python download_data.py
python train.py
streamlit run app.py
```

## Project structure
- `download_data.py` downloads/extracts the RAVDESS speech archive.
- `emotion_model.py` contains shared feature extraction and filename-label mapping.
- `train.py` trains and evaluates the model, then saves it under `models/`.
- `app.py` is the Streamlit prediction interface.

## Emotion labels
RAVDESS codes: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised.

## Important limitation
The dataset contains acted recordings. The model learns patterns in this dataset and should be treated as an educational demonstration, not as a reliable detector of a person's real emotional state.
