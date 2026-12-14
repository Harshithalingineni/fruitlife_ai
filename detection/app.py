
import streamlit as st
import tensorflow as tf
import numpy as np
import json

from PIL import Image
from pathlib import Path

# --------------------------------
# PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "ml_models" / "fruitlife_model.keras"
LABEL_PATH = BASE_DIR / "ml_models" / "labels.json"

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="FruitLifeAI",
    page_icon="ðŸŽ",
    layout="wide"
)

st.title("ðŸŽ FruitLifeAI")
st.subheader(
    "Visual Ripeness Progression and Freshness Forecasting"
)

st.markdown("---")

# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABEL_PATH, "r") as file:
        labels = json.load(file)

    return model, labels


if not MODEL_PATH.exists() or not LABEL_PATH.exists():

    st.error("Trained model not found!")

    st.warning(
        "First execute training/train.py "
        "to generate your model and labels."
    )

    st.stop()


model, labels = load_model()

fruit_names = labels["fruit_names"]
stage_names = labels["stage_names"]

# --------------------------------
# FRESHNESS CLASSIFICATION
# --------------------------------

def get_freshness(stage):

    stage = stage.lower()

    if stage == "unripe":
        return "Not Yet Ripe"

    elif stage == "turning":
        return "Ripening"

    elif stage == "ripe":
        return "Fresh - Ready to Eat"

    elif stage == "overripe":
        return "Past Optimal Ripeness"

    elif stage == "spoiled":
        return "Visibly Spoiled"

    return "Unknown"

# --------------------------------
# IMAGE PREDICTION
# --------------------------------

def predict_fruit(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Note: fruitlife_model.keras already embeds mobilenet_v2.preprocess_input internally.
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )

    fruit_prediction = predictions[0][0]

    stage_prediction = predictions[1][0]

    fruit_index = np.argmax(fruit_prediction)

    stage_index = np.argmax(stage_prediction)

    fruit = fruit_names[fruit_index]

    stage = stage_names[stage_index]

    fruit_confidence = float(
        fruit_prediction[fruit_index]
    )

    stage_confidence = float(
        stage_prediction[stage_index]
    )

    return (
        fruit,
        stage,
        fruit_confidence,
        stage_confidence
    )

# --------------------------------
# DETECTION INTERFACE
# --------------------------------

st.sidebar.title("Navigation")

option = st.sidebar.radio(
    "Select Detection Method",
    [
        "Image Upload",
        "Live Camera",
        "About"
    ]
)

# --------------------------------
# IMAGE UPLOAD
# --------------------------------

if option == "Image Upload":

    st.header("Fruit Image Detection")

    uploaded_file = st.file_uploader(
        "Upload a fruit image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Fruit",
            width=350
        )

        if st.button("Analyze Fruit"):

            fruit, stage, fc, sc = predict_fruit(image)

            st.markdown("---")

            st.subheader("Detection Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Detected Fruit",
                fruit,
                f"{fc * 100:.2f}% confidence"
            )

            col2.metric(
                "Ripeness Stage",
                stage,
                f"{sc * 100:.2f}% confidence"
            )

            freshness = get_freshness(stage)

            st.success(
                f"Freshness Category: {freshness}"
            )

            if min(fc, sc) < 0.60:

                st.warning(
                    "Low prediction confidence. "
                    "Try a clearer image."
                )

# --------------------------------
# LIVE CAMERA
# --------------------------------

elif option == "Live Camera":

    st.header("Live Fruit Detection")

    st.write(
        "Capture a fruit image using your laptop camera."
    )

    camera_image = st.camera_input(
        "Open Camera"
    )

    if camera_image:

        image = Image.open(camera_image)

        if st.button("Detect Captured Fruit"):

            fruit, stage, fc, sc = predict_fruit(image)

            col1, col2 = st.columns(2)

            col1.metric(
                "Fruit",
                fruit,
                f"{fc * 100:.2f}%"
            )

            col2.metric(
                "Ripeness",
                stage,
                f"{sc * 100:.2f}%"
            )

            st.success(
                "Freshness: " + get_freshness(stage)
            )

            if min(fc, sc) < 0.60:

                st.warning(
                    "Prediction confidence is low."
                )

# --------------------------------
# ABOUT
# --------------------------------

elif option == "About":

    st.header("About FruitLifeAI")

    st.write(
        """
        FruitLifeAI is an AI-powered fruit analysis system.

        Features:

        - 10 Fruit Categories
        - 5 Ripeness Stages
        - Deep Learning Classification
        - Image Upload Detection
        - Live Camera Detection
        - IoT Environmental Monitoring
        - Future Freshness Forecasting
        """
    )



