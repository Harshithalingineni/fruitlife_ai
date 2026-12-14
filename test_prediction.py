
import json
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "ml_models/fruitlife_model.keras"
LABELS_PATH = "ml_models/labels.json"

IMAGE_PATH = r"dataset\raw_images\apple\overripe\apple_overripe_01.jpg"

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Load class labels
with open(LABELS_PATH, "r", encoding="utf-8") as file:
    labels = json.load(file)

# Prepare image
image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((224, 224))

image_array = np.array(image, dtype=np.float32)
image_array = np.expand_dims(image_array, axis=0)

# Generate predictions
fruit_prediction, stage_prediction = model.predict(
    image_array, verbose=0
)

fruit_index = int(np.argmax(fruit_prediction[0]))
stage_index = int(np.argmax(stage_prediction[0]))

fruit_name = labels["fruit_names"][fruit_index]
stage_name = labels["stage_names"][stage_index]

fruit_confidence = float(fruit_prediction[0][fruit_index]) * 100
stage_confidence = float(stage_prediction[0][stage_index]) * 100

print("\n===== FRUITLIFE AI PREDICTION =====")
print("Actual image: Apple - Overripe")
print("Predicted fruit:", fruit_name)
print("Fruit confidence:", round(fruit_confidence, 2), "%")
print("Predicted stage:", stage_name)
print("Stage confidence:", round(stage_confidence, 2), "%")
print("==================================")
