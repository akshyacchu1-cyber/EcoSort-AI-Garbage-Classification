# ==========================================================
# ECOSORT AI - FULL DATASET MOBILENETV2 TRAINING
# TensorFlow 2.16.1 | CPU | 8GB RAM
# 12 CLASSES | TWO-PHASE TRAINING
# 70% TRAIN | 15% VALIDATION | 15% TEST
# ==========================================================

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
from datetime import datetime
import shutil
import json
import tensorflow as tf

# ==========================================================
# RANDOM SEED
# ==========================================================

tf.keras.utils.set_random_seed(42)

# ==========================================================
# CPU CONFIGURATION
# ==========================================================

try:
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
except RuntimeError:
    pass

# ==========================================================
# PATH CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA = BASE_DIR / "dataset_full"

TRAIN_DIR = DATA / "train"
VAL_DIR = DATA / "validation"
TEST_DIR = DATA / "test"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "mobilenetv2_garbage.keras"
LABEL_PATH = MODEL_DIR / "mobilenetv2_labels.txt"

PHASE1_PATH = MODEL_DIR / "phase1_best.keras"
PHASE2_PATH = MODEL_DIR / "phase2_best.keras"

# ==========================================================
# TRAINING CONFIGURATION
# ==========================================================

SIZE = (224, 224)

BATCH = 8

INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 8

NUM_CLASSES = 12

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# ==========================================================
# VERIFY DATASET
# ==========================================================

for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {folder}"
        )

# ==========================================================
# BACKUP EXISTING MODEL
# ==========================================================

if MODEL_PATH.exists():

    backup_name = (
        "mobilenetv2_backup_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".keras"
    )

    shutil.copy2(
        MODEL_PATH,
        MODEL_DIR / backup_name
    )

    print("Previous model backed up:", backup_name)

for checkpoint in [PHASE1_PATH, PHASE2_PATH]:

    if checkpoint.exists():
        checkpoint.unlink()

# ==========================================================
# LOAD DATASETS
# ==========================================================

print("\nLOADING FULL DATASET...")

train = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=SIZE,
    batch_size=BATCH,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

val = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=SIZE,
    batch_size=BATCH,
    label_mode="categorical",
    shuffle=False
)

test = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=SIZE,
    batch_size=BATCH,
    label_mode="categorical",
    shuffle=False
)

# ==========================================================
# VERIFY CLASSES
# ==========================================================

classes = train.class_names

print("\nAVAILABLE CLASSES:")

for i, name in enumerate(classes):
    print(f"{i + 1}. {name}")

assert len(classes) == NUM_CLASSES, (
    f"Expected {NUM_CLASSES} classes, found {len(classes)}"
)

assert classes == val.class_names
assert classes == test.class_names

print("\nALL 12 CLASSES VERIFIED!")

# ==========================================================
# COUNT TRAINING IMAGES
# ==========================================================

class_counts = {}

for index, category in enumerate(classes):

    folder = TRAIN_DIR / category

    count = sum(
    1 for file in folder.rglob("*")
    if file.is_file()
    and file.suffix.lower() in IMAGE_EXTENSIONS
)

    if count == 0:
        raise ValueError(f"No training images found for {category}")

    class_counts[index] = count

total_images = sum(class_counts.values())

# ==========================================================
# CALCULATE CLASS WEIGHTS
# ==========================================================

class_weights = {
    index: total_images / (NUM_CLASSES * count)
    for index, count in class_counts.items()
}

print("\nCLASS WEIGHTS:")

for index, category in enumerate(classes):
    print(
        category,
        ":",
        round(class_weights[index], 3)
    )

# ==========================================================
# SAVE LABELS
# ==========================================================

LABEL_PATH.write_text(
    "\n".join(classes),
    encoding="utf-8"
)

# ==========================================================
# DATA PIPELINE
# ==========================================================

options = tf.data.Options()
options.threading.private_threadpool_size = 4

train = train.with_options(options).prefetch(1)
val = val.with_options(options).prefetch(1)
test = test.with_options(options).prefetch(1)

# ==========================================================
# DATA AUGMENTATION
# ==========================================================

augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)

], name="data_augmentation")

# ==========================================================
# LOAD MOBILENETV2
# ==========================================================

print("\nLOADING MOBILENETV2...")

base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base.trainable = False

# ==========================================================
# BUILD MODEL
# ==========================================================

inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

x = tf.keras.layers.Rescaling(
    1.0 / 127.5,
    offset=-1
)(x)

x = base(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.35)(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.25)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.summary()

# ==========================================================
# CALLBACKS
# ==========================================================

def get_callbacks(checkpoint_path):

    return [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )

    ]

# ==========================================================
# PHASE 1: FEATURE EXTRACTION
# ==========================================================

print("\n================================")
print("PHASE 1: FEATURE EXTRACTION")
print("================================")

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train,
    validation_data=val,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=get_callbacks(PHASE1_PATH)
)

# ==========================================================
# PHASE 2: FINE TUNING
# ==========================================================

print("\n================================")
print("PHASE 2: FINE TUNING")
print("================================")

base.trainable = True

for layer in base.layers[:-30]:
    layer.trainable = False

for layer in base.layers:

    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.00001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train,
    validation_data=val,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=get_callbacks(PHASE2_PATH)
)

# ==========================================================
# LOAD AND COMPARE CHECKPOINTS
# ==========================================================

print("\nCOMPARING TRAINED MODELS...")

if not PHASE1_PATH.exists() or not PHASE2_PATH.exists():
    raise FileNotFoundError(
        "A training checkpoint is missing. Check the training logs."
    )

phase1_model = tf.keras.models.load_model(
    PHASE1_PATH,
    compile=False
)

phase2_model = tf.keras.models.load_model(
    PHASE2_PATH,
    compile=False
)

phase1_model.compile(
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

phase2_model.compile(
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

phase1_result = phase1_model.evaluate(val, verbose=1)
phase2_result = phase2_model.evaluate(val, verbose=1)

print("\nPHASE 1 VALIDATION LOSS:", phase1_result[0])
print("PHASE 1 VALIDATION ACCURACY:", phase1_result[1])

print("\nPHASE 2 VALIDATION LOSS:", phase2_result[0])
print("PHASE 2 VALIDATION ACCURACY:", phase2_result[1])

if phase2_result[0] < phase1_result[0]:

    best_model = phase2_model
    print("\nPHASE 2 MODEL SELECTED!")

else:

    best_model = phase1_model
    print("\nPHASE 1 MODEL SELECTED!")

# ==========================================================
# SAVE FINAL MODEL
# ==========================================================

best_model.save(MODEL_PATH)

print("\nFINAL MODEL SAVED:", MODEL_PATH)

# ==========================================================
# FINAL TEST EVALUATION
# ==========================================================

print("\n================================")
print("FINAL TEST DATASET EVALUATION")
print("================================")

loaded_model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

loaded_model.compile(
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

test_loss, test_accuracy = loaded_model.evaluate(
    test,
    verbose=1
)

print("\nTEST LOSS:", round(test_loss, 4))
print("TEST ACCURACY:", round(test_accuracy * 100, 2), "%")

# ==========================================================
# VERIFY MODEL AND LABELS
# ==========================================================

assert loaded_model.output_shape[-1] == NUM_CLASSES
assert len(classes) == NUM_CLASSES

print("\nMODEL OUTPUT CLASSES:", loaded_model.output_shape[-1])
print("LABEL COUNT:", len(classes))

print("\n================================")
print("FULL DATASET TRAINING COMPLETED")
print("================================")

print("MODEL:", MODEL_PATH)
print("LABELS:", LABEL_PATH)
print("TEST ACCURACY:", round(test_accuracy * 100, 2), "%")
print("\nMODEL READY FOR FLASK!")