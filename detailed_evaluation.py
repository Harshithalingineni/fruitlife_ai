
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

MODEL_PATH = "ml_models/fruitlife_model.keras"
LABELS_PATH = "ml_models/labels.json"
TEST_DIR = Path("dataset/test")

FRUIT_MAP = {
    "Apple": "apple",
    "Banana": "banana",
    "Custard_Apple": "custered apple",
    "Grapes": "Grape",
    "mango": "mango",
    "Orange": "Orange",
    "Pineapple": "pine apple",
    "Strawberry": "Strawberry",
}

STAGES = [
    "unripe",
    "turning",
    "ripe",
    "overripe",
    "spoiled"
]

STAGE_GROUPS = {
    "unripe": ["Unripe", "unripe"],
    "turning": ["Turning", "turning", "Transform", "transform"],
    "ripe": ["Ripe", "ripe"],
    "overripe": ["Overripe", "overripe"],
    "spoiled": ["Spoiled", "spoiled"],
}

def normalize_stage(stage):
    stage = stage.strip().lower()

    if stage == "transform":
        return "turning"

    return stage


print("\nLoading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

with open(LABELS_PATH, "r", encoding="utf-8") as file:
    labels = json.load(file)

fruit_labels = labels["fruit_names"]
stage_labels = labels["stage_names"]

stage_indices = {
    stage: [
        stage_labels.index(label)
        for label in names
        if label in stage_labels
    ]
    for stage, names in STAGE_GROUPS.items()
}

actual_stages = []
predicted_stages = []

fruit_correct = 0
total = 0
failed = 0

print("\nEvaluating test images...")

for fruit_dir in sorted(TEST_DIR.iterdir()):

    if not fruit_dir.is_dir():
        continue

    actual_fruit = FRUIT_MAP.get(fruit_dir.name)

    if actual_fruit not in fruit_labels:
        continue

    for stage_dir in sorted(fruit_dir.iterdir()):

        if not stage_dir.is_dir():
            continue

        actual_stage = normalize_stage(stage_dir.name)

        if actual_stage not in STAGES:
            continue

        for image_path in stage_dir.rglob("*"):

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png"
            }:
                continue

            try:
                image = Image.open(image_path).convert("RGB")
                image = image.resize((224, 224))

                image_array = np.array(
                    image,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                fruit_prediction, stage_prediction = model.predict(
                    image_array,
                    verbose=0
                )

                predicted_fruit = fruit_labels[
                    int(np.argmax(fruit_prediction[0]))
                ]

                grouped_scores = {
                    stage: float(
                        np.sum(stage_prediction[0][indices])
                    )
                    for stage, indices in stage_indices.items()
                }

                predicted_stage = max(
                    grouped_scores,
                    key=grouped_scores.get
                )

                total += 1

                if predicted_fruit == actual_fruit:
                    fruit_correct += 1

                actual_stages.append(actual_stage)
                predicted_stages.append(predicted_stage)

            except Exception as error:
                failed += 1
                print("Error:", image_path, error)


print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        actual_stages,
        predicted_stages,
        labels=STAGES,
        zero_division=0
    )
)

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    actual_stages,
    predicted_stages,
    labels=STAGES
)

print("Stage order:", STAGES)
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=STAGES
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("FruitLife AI - Ripeness Confusion Matrix")
plt.tight_layout()

output_path = Path("ml_models/confusion_matrix.png")
plt.savefig(output_path, dpi=300)

print("\nConfusion matrix saved:", output_path)
print("Images evaluated:", total)
print("Fruit accuracy:", round(fruit_correct / total * 100, 2), "%")
print("Failed images:", failed)

plt.show()
