import json
import zipfile
from pathlib import Path

MODELS_DIR = Path("models")

MODEL_FILES = [
    MODELS_DIR / "mobilenetv2_garbage.keras",
    MODELS_DIR / "mobilenetv2_garbage_keras3_fixed.keras"
]


def check_model(path):

    print("\n" + "=" * 60)
    print("CHECKING:", path)
    print("=" * 60)

    if not path.exists():
        print("FILE NOT FOUND")
        return

    try:
        with zipfile.ZipFile(path, "r") as archive:

            config = json.loads(
                archive.read("config.json")
            )

        def inspect(obj):

            if isinstance(obj, dict):

                if obj.get("class_name") == "RandomRotation":

                    layer_config = obj.get("config", {})

                    print("\nRandomRotation configuration:")
                    print(layer_config)

                    if "value_range" in layer_config:
                        print("PROBLEM: value_range still exists")
                    else:
                        print("SUCCESS: value_range removed")

                for value in obj.values():
                    inspect(value)

            elif isinstance(obj, list):

                for item in obj:
                    inspect(item)

        inspect(config)

    except Exception as error:

        print("ERROR:", error)


for model_file in MODEL_FILES:
    check_model(model_file)

print("\nDIAGNOSTIC COMPLETED")