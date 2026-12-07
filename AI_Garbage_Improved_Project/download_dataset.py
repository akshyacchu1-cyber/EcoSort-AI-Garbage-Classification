from datasets import load_dataset
from pathlib import Path

OUTPUT = Path("dataset_downloaded")
OUTPUT.mkdir(exist_ok=True)

print("Downloading EcoSort AI dataset...")

ds = load_dataset("NeoAivara/Waste_Classification_data")

data = ds["train"]

labels = data.features["label"].names

print("Available classes:", labels)
print("Total images:", len(data))

for label in labels:
    (OUTPUT / label).mkdir(exist_ok=True)

for i, item in enumerate(data):

    label = labels[item["label"]]

    image = item["image"].convert("RGB")

    filename = OUTPUT / label / f"{i:06d}.jpg"

    image.save(filename, quality=95)

    if (i + 1) % 500 == 0:
        print(f"Downloaded {i + 1}/{len(data)} images")

print("\nDataset download completed!")
print("Dataset location:", OUTPUT.resolve())

for label in labels:
    count = len(list((OUTPUT / label).glob("*.jpg")))
    print(label, ":", count)

