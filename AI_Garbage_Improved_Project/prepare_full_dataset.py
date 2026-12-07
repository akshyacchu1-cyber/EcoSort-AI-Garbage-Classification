from pathlib import Path
import random
import shutil

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SOURCE = Path("dataset_downloaded")
DESTINATION = Path("dataset_full")

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
random.seed(SEED)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# --------------------------------------------------
# CHECK SOURCE DATASET
# --------------------------------------------------

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {SOURCE.resolve()}"
    )

classes = sorted(
    folder.name for folder in SOURCE.iterdir()
    if folder.is_dir()
)

if not classes:
    raise ValueError("No category folders found!")

print("Detected categories:", classes)

# --------------------------------------------------
# CREATE OUTPUT FOLDERS
# --------------------------------------------------

for split in ["train", "validation", "test"]:
    for category in classes:
        (DESTINATION / split / category).mkdir(
            parents=True, exist_ok=True
        )

# --------------------------------------------------
# SPLIT ALL IMAGES
# --------------------------------------------------

total_images = 0

for category in classes:

    category_folder = SOURCE / category

    images = [
        file for file in category_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    random.shuffle(images)

    total = len(images)

    train_count = int(total * TRAIN_RATIO)
    validation_count = int(total * VALIDATION_RATIO)

    train_images = images[:train_count]

    validation_images = images[
        train_count:train_count + validation_count
    ]

    test_images = images[
        train_count + validation_count:
    ]

    splits = {
        "train": train_images,
        "validation": validation_images,
        "test": test_images
    }

    for split_name, split_images in splits.items():

        target = DESTINATION / split_name / category

        for image in split_images:
            shutil.copy2(image, target / image.name)

    total_images += total

    print(
        f"{category}: "
        f"Train={len(train_images)}, "
        f"Validation={len(validation_images)}, "
        f"Test={len(test_images)}"
    )

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n================================")
print("FULL DATASET PREPARATION COMPLETE")
print("================================")

print("Total images:", total_images)
print("Categories:", len(classes))
print("Dataset location:", DESTINATION.resolve())

for split in ["train", "validation", "test"]:

    count = sum(
        1 for file in (DESTINATION / split).rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"{split.upper()} IMAGES: {count}")

print("\nOriginal dataset has not been modified.")