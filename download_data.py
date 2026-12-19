"""Download and extract the RAVDESS speech audio dataset."""
from pathlib import Path
import urllib.request
import zipfile

DATA_DIR = Path("data")
ZIP_PATH = DATA_DIR / "Audio_Speech_Actors_01-24.zip"
URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"

DATA_DIR.mkdir(exist_ok=True)

if not ZIP_PATH.exists():
    print("Downloading RAVDESS speech dataset (large file; this may take a while)...")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(ZIP_PATH, "wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    print("Download complete.")

extract_dir = DATA_DIR / "ravdess"
if not extract_dir.exists():
    print("Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(extract_dir)
print(f"Dataset ready at: {extract_dir.resolve()}")
