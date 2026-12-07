from pathlib import Path
from urllib.request import urlretrieve

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

ASSETS = {
    "keras_model.h5": "https://raw.githubusercontent.com/jasimuddinrony/waste-classification/main/ml-core/Resources/Model/keras_model.h5",
    "labels.txt": "https://raw.githubusercontent.com/jasimuddinrony/waste-classification/main/ml-core/Resources/Model/labels.txt",
}

for filename, url in ASSETS.items():
    destination = MODEL_DIR / filename
    if destination.exists() and destination.stat().st_size > 100:
        print(f"Already present: {filename}")
        continue
    print(f"Downloading {filename} ...")
    urlretrieve(url, destination)
    print(f"Saved: {destination}")

print("Model assets downloaded. You can now run: python app.py")
