from datasets import load_dataset
from collections import Counter

print("Loading dataset...")

ds = load_dataset("NeoAivara/Waste_Classification_data")

data = ds["train"]
labels = data.features["label"].names

counts = Counter(data["label"])

print("\nTOTAL IMAGES:", len(data))
print("\nCATEGORY COUNTS:")

for index, label in enumerate(labels):
    print(f"{label}: {counts[index]}")

print("\nDataset inspection completed.")