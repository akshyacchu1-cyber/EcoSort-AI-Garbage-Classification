# ============================================================
# ECOSORT AI - WASTE PREDICTOR
# MobileNetV2 | TensorFlow | Keras 3
# 12 Model Classes -> 6 Application Categories
# CPU Friendly | 224 x 224
# ============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" /
    "mobilenetv2_garbage_keras3_fixed.keras"
)

LABELS_PATH = (
    BASE_DIR / "models" /
    "mobilenetv2_labels.txt"
)

IMAGE_SIZE = (224, 224)

CONFIDENCE_THRESHOLD = 0.60


# ============================================================
# MODEL CLASS LABELS
# ============================================================

EXPECTED_LABELS = [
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


# ============================================================
# FINAL APPLICATION CATEGORIES
# ============================================================

SUPPORTED_CATEGORIES = [
    "Glass",
    "Plastic",
    "Paper",
    "Cardboard",
    "Metal",
    "Trash"
]


# ============================================================
# CATEGORY MAPPING
# ============================================================

CLASS_MAPPING = {
    "brown-glass": "Glass",
    "green-glass": "Glass",
    "white-glass": "Glass",

    "plastic": "Plastic",
    "paper": "Paper",
    "cardboard": "Cardboard",
    "metal": "Metal",
    "trash": "Trash"
}


# ============================================================
# RECYCLING INFORMATION
# ============================================================

RECYCLING_INFO = {
    "Glass": {
        "recyclability": "Recyclable",
        "biodegradability": "Non-Biodegradable",
        "recommendation": (
            "Clean the glass and place it in a "
            "designated glass recycling bin."
        )
    },

    "Plastic": {
        "recyclability": "Recyclable",
        "biodegradability": "Non-Biodegradable",
        "recommendation": (
            "Clean and separate plastic according "
            "to local recycling guidelines."
        )
    },

    "Paper": {
        "recyclability": "Recyclable",
        "biodegradability": "Biodegradable",
        "recommendation": (
            "Keep paper dry and send it for paper recycling."
        )
    },

    "Cardboard": {
        "recyclability": "Recyclable",
        "biodegradability": "Biodegradable",
        "recommendation": (
            "Flatten cardboard boxes and place them "
            "in the paper recycling collection."
        )
    },

    "Metal": {
        "recyclability": "Recyclable",
        "biodegradability": "Non-Biodegradable",
        "recommendation": (
            "Separate metal waste and send it "
            "to an authorized recycling facility."
        )
    },

    "Trash": {
        "recyclability": "Non-Recyclable",
        "biodegradability": "Non-Biodegradable",
        "recommendation": (
            "Dispose of residual waste according "
            "to local waste management guidelines."
        )
    }
}


# ============================================================
# WASTE PREDICTOR CLASS
# ============================================================

class WastePredictor:

    def __init__(
        self,
        model_path=MODEL_PATH,
        labels_path=LABELS_PATH
    ):

        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)

        self.model = None
        self.labels = []

        self.image_size = IMAGE_SIZE

        self._load_labels()
        self._load_model()


    # ========================================================
    # LOAD LABELS
    # ========================================================

    def _load_labels(self):

        if not self.labels_path.exists():
            raise FileNotFoundError(
                f"Labels file not found: {self.labels_path}"
            )

        with open(
            self.labels_path,
            "r",
            encoding="utf-8-sig"
        ) as file:

            self.labels = [
                line.strip().lower()
                for line in file
                if line.strip()
            ]

        if self.labels != EXPECTED_LABELS:

            raise ValueError(
                "Model labels do not match the expected "
                "12-class order.\n"
                f"Found: {self.labels}"
            )

        print(
            f"{len(self.labels)} model categories loaded successfully."
        )


    # ========================================================
    # LOAD MODEL
    # ========================================================

    def _load_model(self):

        if not self.model_path.exists():

            raise FileNotFoundError(
                f"MobileNetV2 model not found: {self.model_path}"
            )

        print("\nLoading EcoSort AI MobileNetV2 model...")

        self.model = tf.keras.models.load_model(
            str(self.model_path),
            compile=False
        )

        output_shape = self.model.output_shape

        if output_shape[-1] != len(self.labels):

            raise ValueError(
                f"Model outputs {output_shape[-1]} classes, "
                f"but labels contain {len(self.labels)}."
            )

        print("MobileNetV2 loaded successfully!")
        print("Model output:", output_shape)
        print("Input size:", self.image_size)


    # ========================================================
    # IMAGE PREPROCESSING
    # ========================================================

    def _preprocess_image(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(image)

            image = image.convert("RGB")

            image = image.resize(
                self.image_size,
                Image.Resampling.BILINEAR
            )

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

        # Model contains its own preprocessing/rescaling.
        # Keep pixel values in the 0-255 range.

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        return image_array


    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(
        self,
        image_path,
        threshold=CONFIDENCE_THRESHOLD
    ):

        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        image_array = self._preprocess_image(image_path)

        predictions = self.model.predict(
            image_array,
            verbose=0
        )

        probabilities = np.asarray(
            predictions[0],
            dtype=np.float64
        )

        # Convert logits to probabilities if necessary.

        if (
            np.any(probabilities < 0)
            or not np.isclose(
                probabilities.sum(),
                1.0,
                atol=0.01
            )
        ):

            probabilities = tf.nn.softmax(
                probabilities
            ).numpy()

        probabilities = np.clip(
            probabilities,
            0,
            1
        )

        # ----------------------------------------------------
        # MAP 12 MODEL OUTPUTS TO 6 CATEGORIES
        # ----------------------------------------------------

        category_scores = {
            category: 0.0
            for category in SUPPORTED_CATEGORIES
        }

        unsupported_score = 0.0

        for index, label in enumerate(self.labels):

            score = float(probabilities[index])

            category = CLASS_MAPPING.get(label)

            if category:

                category_scores[category] += score

            else:

                unsupported_score += score

        # ----------------------------------------------------
        # FIND BEST SUPPORTED CATEGORY
        # ----------------------------------------------------

        best_category = max(
            category_scores,
            key=category_scores.get
        )

        best_score = category_scores[best_category]

        confidence = best_score * 100

        # ----------------------------------------------------
        # TOP MODEL PREDICTIONS
        # ----------------------------------------------------

        sorted_indices = np.argsort(
            probabilities
        )[::-1][:5]

        top_predictions = []

        for index in sorted_indices:

            label = self.labels[index]

            top_predictions.append({
                "category": label,
                "confidence": round(
                    float(probabilities[index]) * 100,
                    2
                )
            })

        # ----------------------------------------------------
        # UNKNOWN / UNSUPPORTED CLASS HANDLING
        # ----------------------------------------------------

        if (
            best_score < threshold
            or unsupported_score >= best_score
        ):

            return {
                "category": "Unknown / Not Match",
                "category_confidence": round(
                    confidence, 2
                ),

                "biodegradability": "Cannot determine",
                "biodegradability_confidence": 0,

                "recyclability": "Cannot determine",
                "recyclability_confidence": 0,

                "top_predictions": top_predictions,

                "note": (
                    "The image does not confidently match "
                    "one of the six supported waste categories. "
                    "Please upload a clearer image."
                )
            }

        # ----------------------------------------------------
        # RECYCLING INFORMATION
        # ----------------------------------------------------

        information = RECYCLING_INFO[best_category]

        return {

            "category": best_category,

            "category_confidence": round(
                confidence, 2
            ),

            "biodegradability": (
                information["biodegradability"]
            ),

            "biodegradability_confidence": round(
                confidence, 2
            ),

            "recyclability": (
                information["recyclability"]
            ),

            "recyclability_confidence": round(
                confidence, 2
            ),

            "top_predictions": top_predictions,

            "note": information["recommendation"]
        }


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    predictor = WastePredictor()

    print("\nEcoSort AI Predictor initialized successfully.")

    print("\nSupported categories:")

    for category in SUPPORTED_CATEGORIES:
        print("-", category)