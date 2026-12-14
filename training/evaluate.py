
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "ml_models" / "fruitlife_model.keras"
LABELS_PATH = BASE_DIR / "ml_models" / "labels.json"
TEST_PATH = BASE_DIR / "results" / "test_manifest.csv"
RESULT_DIR = BASE_DIR / "results"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Check required files
for file_path in [MODEL_PATH, LABELS_PATH, TEST_PATH]:
    if not file_path.exists():
        raise FileNotFoundError(f"Required file not found: {file_path}")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Load labels
with open(LABELS_PATH, "r") as f:
    labels = json.load(f)

fruit_names = labels["fruit_names"]
stage_names = labels["stage_names"]

print("Fruits:", fruit_names)
print("Stages:", stage_names)

# Load test data
df = pd.read_csv(TEST_PATH)

required_columns = ["path", "fruit", "stage"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column in test manifest: {column}")

print("\nTest images:", len(df))

if df.empty:
    raise ValueError("Test manifest contains no images.")

# Check image paths
missing_images = [
    path for path in df["path"].astype(str)
    if not Path(path).is_file()
]

if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} test images are missing. "
        f"First missing image: {missing_images[0]}"
    )

# Load model
print("\nLoading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Image preprocessing
def process_image(path):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    return image

# Create test dataset
dataset = tf.data.Dataset.from_tensor_slices(
    df["path"].astype(str).values
)

dataset = dataset.map(
    process_image,
    num_parallel_calls=1
)

dataset = dataset.batch(BATCH_SIZE)

# Predictions
print("\nPredicting images...")

predictions = model.predict(dataset, verbose=1)

# Extract model outputs
if isinstance(predictions, dict):
    fruit_predictions = predictions["fruit_output"]
    stage_predictions = predictions["stage_output"]

else:
    output_map = dict(zip(model.output_names, predictions))

    fruit_predictions = output_map["fruit_output"]
    stage_predictions = output_map["stage_output"]

# Actual label mappings
fruit_map = {
    name: index
    for index, name in enumerate(fruit_names)
}

stage_map = {
    name: index
    for index, name in enumerate(stage_names)
}

# Convert actual labels
y_true_fruit = df["fruit"].map(fruit_map)
y_true_stage = df["stage"].map(stage_map)

# Check unknown labels
if y_true_fruit.isna().any():
    raise ValueError("Unknown fruit labels found in test manifest.")

if y_true_stage.isna().any():
    raise ValueError("Unknown stage labels found in test manifest.")

y_true_fruit = y_true_fruit.to_numpy(dtype=int)
y_true_stage = y_true_stage.to_numpy(dtype=int)

# Predicted labels
y_pred_fruit = np.argmax(fruit_predictions, axis=1)
y_pred_stage = np.argmax(stage_predictions, axis=1)

# Accuracy
fruit_accuracy = accuracy_score(
    y_true_fruit,
    y_pred_fruit
)

stage_accuracy = accuracy_score(
    y_true_stage,
    y_pred_stage
)

print("\n========== ACCURACY ==========")

print(f"Fruit Accuracy: {fruit_accuracy * 100:.2f}%")
print(f"Ripeness Accuracy: {stage_accuracy * 100:.2f}%")

# Fruit classification report
print("\n========== FRUIT REPORT ==========")

print(classification_report(
    y_true_fruit,
    y_pred_fruit,
    labels=range(len(fruit_names)),
    target_names=fruit_names,
    zero_division=0
))

# Ripeness classification report
print("\n========== RIPENESS REPORT ==========")

print(classification_report(
    y_true_stage,
    y_pred_stage,
    labels=range(len(stage_names)),
    target_names=stage_names,
    zero_division=0
))

# Ripeness confusion matrix
# Use the original stage names and their correct indices.
stage_order = stage_names.copy()

stage_indices = list(range(len(stage_names)))

cm = confusion_matrix(
    y_true_stage,
    y_pred_stage,
    labels=stage_indices
)

print("\n========== CONFUSION MATRIX ==========")

print("Stage order:", stage_order)
print(cm)

# Save confusion matrix image
plt.figure(figsize=(9, 7))

plt.imshow(cm, cmap="Blues")

plt.title("FruitLife AI - Ripeness Confusion Matrix")
plt.xlabel("Predicted Stage")
plt.ylabel("Actual Stage")

plt.xticks(
    range(len(stage_order)),
    stage_order,
    rotation=30
)

plt.yticks(
    range(len(stage_order)),
    stage_order
)

for i in range(len(stage_order)):
    for j in range(len(stage_order)):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "stage_confusion_matrix.png",
    dpi=300
)

plt.close()

# Save evaluation metrics
metrics = {
    "fruit_accuracy": float(fruit_accuracy),
    "stage_accuracy": float(stage_accuracy),
    "total_test_images": int(len(df)),
    "fruit_classes": fruit_names,
    "stage_classes": stage_names
}

with open(
    RESULT_DIR / "evaluation_metrics.json",
    "w"
) as f:
    json.dump(metrics, f, indent=4)

print("\nEVALUATION COMPLETED!")

print("Results saved in:", RESULT_DIR)
print("Confusion matrix:", RESULT_DIR / "stage_confusion_matrix.png")
print("Metrics:", RESULT_DIR / "evaluation_metrics.json")

tf.keras.backend.clear_session()
