# ==========================================================
# AI GARBAGE CLASSIFICATION AND SMART WASTE SEGREGATION
# TensorFlow 2.16.1 + Legacy Keras Compatibility
# CPU FRIENDLY - 8GB RAM
# ==========================================================

import os

# Enable Legacy Keras BEFORE importing TensorFlow
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from pathlib import Path
import numpy as np
from PIL import Image


# ==========================================================
# PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "keras_model.h5"
LABELS_PATH = BASE_DIR / "models" / "labels.txt"


# ==========================================================
# WASTE CLASSIFICATION CATEGORIES
# ==========================================================

BIODEGRADABLE_CLASSES = {
    "biological",
    "paper",
    "cardboard"
}

RECYCLABLE_CLASSES = {
    "battery",
    "brown-glass",
    "green-glass",
    "white-glass",
    "cardboard",
    "metal",
    "paper",
    "plastic"
}

UNKNOWN_CLASSES = {
    "recycle-icon",
    "non-recycle-icon"
}


# ==========================================================
# WASTE PREDICTOR
# ==========================================================

class WastePredictor:

    def __init__(
        self,
        model_path=MODEL_PATH,
        labels_path=LABELS_PATH
    ):

        # Check model files
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"AI model not found: {model_path}"
            )

        if not Path(labels_path).exists():
            raise FileNotFoundError(
                f"Labels file not found: {labels_path}"
            )

        # Import TensorFlow after setting environment variable
        import tensorflow as tf

        # CPU optimization
        try:
            tf.config.threading.set_intra_op_parallelism_threads(4)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except RuntimeError:
            pass

        # Load model using Legacy Keras
        print("Loading AI Waste Classification Model...")

        self.model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        # Load labels
        self.labels = [
            line.strip().lower()
            for line in Path(labels_path).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        # Validate labels
        if not self.labels:
            raise ValueError("No class labels found.")

        if int(self.model.output_shape[-1]) != len(self.labels):
            raise ValueError(
                "Model output count and labels.txt do not match."
            )

        print("AI Model Loaded Successfully!")
        print("Available Classes:", self.labels)

    # ======================================================
    # IMAGE PREDICTION
    # ======================================================

    def predict(self, image_path, threshold=0.60):

        # Read uploaded image
        with Image.open(image_path) as src:

            image = src.convert("RGB").resize(
                (224, 224),
                Image.Resampling.BILINEAR
            )

        # Convert image into numerical array
        arr = np.asarray(
            image,
            dtype=np.float32
        )

        # Teachable Machine normalization
        arr = arr / 127.5 - 1.0

        # Add batch dimension
        arr = np.expand_dims(arr, axis=0)

        # Run AI prediction
        scores = np.asarray(
            self.model.predict(
                arr,
                verbose=0
            )[0],
            dtype=float
        )

        # Validate predictions
        if not np.all(np.isfinite(scores)):
            raise ValueError(
                "Model returned invalid prediction values."
            )

        # Find highest prediction
        idx = int(np.argmax(scores))

        confidence = float(scores[idx])

        raw = self.labels[idx].strip().lower()

        # ==================================================
        # UNKNOWN PREDICTION
        # ==================================================

        if (
            raw in UNKNOWN_CLASSES
            or confidence < threshold
        ):

            return {
                "category": "Unknown / Not Match",

                "category_confidence": round(
                    confidence * 100, 2
                ),

                "biodegradability": "Cannot determine",

                "biodegradability_confidence": None,

                "recyclability": "Cannot determine",

                "recyclability_confidence": None,

                "note": (
                    "Low-confidence or non-waste result. "
                    "Please upload a clear image of one "
                    "waste item."
                )
            }

        # ==================================================
        # BIODEGRADABILITY CLASSIFICATION
        # ==================================================

        if raw in BIODEGRADABLE_CLASSES:

            biodegradability = "Biodegradable"

        else:

            biodegradability = "Non-biodegradable"

        # ==================================================
        # RECYCLABILITY CLASSIFICATION
        # ==================================================

        if raw in RECYCLABLE_CLASSES:

            recyclability = "Recyclable"

        else:

            recyclability = "Non-recyclable"

        # Special battery collection
        if raw == "battery":

            recyclability = (
                "Recyclable (Special Collection)"
            )

        # ==================================================
        # FINAL OUTPUT
        # ==================================================

        return {

            "category": raw.replace(
                "-", " "
            ).title(),

            "category_confidence": round(
                confidence * 100, 2
            ),

            "biodegradability": biodegradability,

            "biodegradability_confidence": None,

            "recyclability": recyclability,

            "recyclability_confidence": None,

            "note": (
                "Biodegradability and recyclability are "
                "rule-based classifications based on the "
                "predicted material. They are not separate "
                "AI confidence scores. Actual recyclability "
                "depends on local recycling facilities and "
                "the item's condition."
            )

        }