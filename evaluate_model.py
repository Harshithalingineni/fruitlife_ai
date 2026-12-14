
import json
from pathlib import Path
from collections import Counter

import numpy as np
import tensorflow as tf
from PIL import Image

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

def normalize_stage(stage):
    stage = stage.strip().lower()

    if stage == "transform":
        return "turning"

    return stage

print("\nLoading FruitLife AI model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

with open(LABELS_PATH, "r", encoding="utf-8") as file:
    labels = json.load(file)

fruit_labels = labels["fruit_names"]
stage_labels = labels["stage_names"]

# Group duplicate stage labels into five meaningful categories.
stage_groups = {
    "unripe": ["Unripe", "unripe"],
    "turning": ["Turning", "turning", "Transform", "transform"],
    "ripe": ["Ripe", "ripe"],
    "overripe": ["Overripe", "overripe"],
    "spoiled": ["Spoiled", "spoiled"],
}

# Find the model output indices belonging to each stage.
stage_indices = {
    stage: [
        stage_labels.index(label)
        for label in names
        if label in stage_labels
    ]
    for stage, names in stage_groups.items()
}

fruit_correct = 0
stage_correct = 0
both_correct = 0
total = 0
failed = 0

stage_predictions = Counter()
stage_actuals = Counter()

fruit_results = {}

print("\n===== SEMANTIC RIPENESS EVALUATION =====")

for fruit_dir in sorted(TEST_DIR.iterdir()):

    if not fruit_dir.is_dir():
        continue

    actual_fruit = FRUIT_MAP.get(fruit_dir.name)

    if actual_fruit not in fruit_labels:
        continue

    fruit_results[fruit_dir.name] = {
        "total": 0,
        "fruit_correct": 0,
        "stage_correct": 0
    }

    for stage_dir in sorted(fruit_dir.iterdir()):

        if not stage_dir.is_dir():
            continue

        actual_stage = normalize_stage(stage_dir.name)

        if actual_stage not in stage_groups:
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

                # Add probabilities of equivalent stage labels.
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
                fruit_results[fruit_dir.name]["total"] += 1

                fruit_match = predicted_fruit == actual_fruit
                stage_match = predicted_stage == actual_stage

                stage_predictions[predicted_stage] += 1
                stage_actuals[actual_stage] += 1

                if fruit_match:
                    fruit_correct += 1
                    fruit_results[fruit_dir.name]["fruit_correct"] += 1

                if stage_match:
                    stage_correct += 1
                    fruit_results[fruit_dir.name]["stage_correct"] += 1

                if fruit_match and stage_match:
                    both_correct += 1

            except Exception as error:
                failed += 1
                print("Error:", image_path, error)

print("\n========== OVERALL RESULTS ==========")
print("Images evaluated:", total)
print("Failed images:", failed)

if total:
    print("Fruit accuracy:",
          round(fruit_correct / total * 100, 2), "%")

    print("Semantic ripeness accuracy:",
          round(stage_correct / total * 100, 2), "%")

    print("Combined accuracy:",
          round(both_correct / total * 100, 2), "%")

print("\n========== FRUIT-WISE RESULTS ==========")

for fruit, result in fruit_results.items():
    count = result["total"]

    if count:
        print(f"\n{fruit}: {count} images")
        print("Fruit accuracy:",
              round(result["fruit_correct"] / count * 100, 2), "%")
        print("Stage accuracy:",
              round(result["stage_correct"] / count * 100, 2), "%")

print("\n========== STAGE DISTRIBUTION ==========")
print("Actual stages:", dict(stage_actuals))
print("Predicted stages:", dict(stage_predictions))

print("\n========================================")
