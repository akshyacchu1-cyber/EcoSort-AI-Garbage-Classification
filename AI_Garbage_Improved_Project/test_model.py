import tensorflow as tf
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = Path("dataset/validation")
MODEL_PATH = Path("models/mobilenetv2_garbage.keras")
LABELS_PATH = Path("models/mobilenetv2_labels.txt")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8

# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading MobileNetV2 model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")

# ==========================================
# LOAD 12 CLASS LABELS
# ==========================================

labels = [
    x.strip()
    for x in LABELS_PATH.read_text().splitlines()
    if x.strip()
]

print("\nAvailable Classes:")

for i, label in enumerate(labels):
    print(f"{i}: {label}")

assert len(labels) == 12, (
    f"Expected 12 classes, found {len(labels)}"
)

assert model.output_shape[-1] == len(labels), (
    "Model output count does not match labels!"
)

# ==========================================
# LOAD VALIDATION DATASET
# ==========================================

print("\nLoading validation dataset...")

dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int"
)

class_names = dataset.class_names

assert labels == class_names, (
    f"Label mismatch!\n"
    f"Model labels: {labels}\n"
    f"Dataset labels: {class_names}"
)

dataset = dataset.prefetch(
    tf.data.AUTOTUNE
)

# ==========================================
# ACTUAL LABELS
# ==========================================

y_true = np.concatenate([
    y.numpy() for _, y in dataset
])

# ==========================================
# MODEL PREDICTIONS
# ==========================================

print("\nPredicting validation images...")

predictions = model.predict(dataset)

y_pred = np.argmax(
    predictions,
    axis=1
)

confidence = np.max(
    predictions,
    axis=1
)

# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n================================")
print("       MODEL EVALUATION")
print("================================")

print(f"\nTotal Images: {len(y_true)}")

print(f"Number of Classes: {len(labels)}")

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")

print(
    f"Average Prediction Confidence: "
    f"{np.mean(confidence) * 100:.2f}%"
)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(labels))),
    target_names=labels,
    zero_division=0
))

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(labels)))
)

print("\nCONFUSION MATRIX")

print(cm)

# ==========================================
# INDIVIDUAL CLASS ACCURACY
# ==========================================

print("\nINDIVIDUAL CLASS ACCURACY")

for i, name in enumerate(labels):

    total = np.sum(cm[i])

    correct = cm[i][i]

    class_accuracy = (
        correct / total * 100
        if total > 0 else 0
    )

    print(
        f"{name}: {class_accuracy:.2f}% "
        f"({correct}/{total})"
    )

# ==========================================
# FINAL RESULT
# ==========================================

print("\n================================")
print("      EVALUATION COMPLETED")
print("================================")