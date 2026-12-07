from pathlib import Path
from PIL import Image
import random
import shutil

SOURCE = Path("dataset_downloaded")
DEST = Path("dataset_balanced")

CLASSES = [
    "battery",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "organic-waste",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SAMPLES_PER_CLASS = 100
TRAIN_COUNT = 80
random.seed(42)

if not SOURCE.exists():
    raise FileNotFoundError(f"Dataset folder not found: {SOURCE.resolve()}")

for category in CLASSES:
    source_folder = SOURCE / category

    if not source_folder.exists():
        raise FileNotFoundError(f"Missing category: {category}")

    images = [
        p for p in source_folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    valid_images = []
    for path in images:
        try:
            with Image.open(path) as img:
                img.verify()
            valid_images.append(path)
        except Exception:
            pass

    if len(valid_images) < SAMPLES_PER_CLASS:
        raise ValueError(
            f"{category} has only {len(valid_images)} valid images"
        )

    selected = random.sample(valid_images, SAMPLES_PER_CLASS)
    random.shuffle(selected)

    splits = {
        "train": selected[:TRAIN_COUNT],
        "validation": selected[TRAIN_COUNT:]
    }

    for split, files in splits.items():
        target = DEST / split / category
        target.mkdir(parents=True, exist_ok=True)

        for index, source_file in enumerate(files):
            extension = source_file.suffix.lower()
            destination = target / f"{category}_{index:04d}{extension}"
            shutil.copy2(source_file, destination)

    print(f"{category}: 80 train + 20 validation")

print("\nDATASET PREPARATION COMPLETED")
print("Total training images: 960")
print("Total validation images: 240")
print("Total images: 1200")
print("Location:", DEST.resolve())
