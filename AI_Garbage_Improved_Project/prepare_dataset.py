from pathlib import Path
from io import BytesIO
import pyarrow.parquet as pq
from PIL import Image

SOURCE = Path("dataset_downloaded/waste_dataset.parquet")
OUTPUT = Path("dataset")

CLASSES = [
    "battery", "biological", "brown-glass",
    "cardboard", "clothes", "green-glass",
    "metal", "paper", "plastic", "shoes",
    "trash", "white-glass"
]

LIMIT = 100
counts = {name: 0 for name in CLASSES}

for split in ["train", "validation"]:
    for name in CLASSES:
        (OUTPUT / split / name).mkdir(parents=True, exist_ok=True)

parquet = pq.ParquetFile(SOURCE)

for batch in parquet.iter_batches(batch_size=128):
    images = batch.column("image")
    labels = batch.column("label")

    image_bytes = images.field("bytes")

    for i in range(len(batch)):
        label = labels[i].as_py()

        if label is None or not 0 <= label < len(CLASSES):
            continue

        category = CLASSES[label]

        if counts[category] >= LIMIT:
            continue

        raw = image_bytes[i].as_py()

        if not raw:
            continue

        try:
            img = Image.open(BytesIO(raw)).convert("RGB")
            number = counts[category]

            split = "train" if number < 80 else "validation"

            img.save(
                OUTPUT / split / category / f"{number:04d}.jpg",
                quality=90
            )

            counts[category] += 1

        except Exception:
            continue

    if all(value >= LIMIT for value in counts.values()):
        break

print("\nDATASET EXTRACTION RESULTS")
for name, count in counts.items():
    print(f"{name}: {count}")

print("\nTotal images:", sum(counts.values()))
print("Dataset location:", OUTPUT.resolve())
