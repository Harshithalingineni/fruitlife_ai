
import os
import json
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset" / "raw_images"
MODEL_DIR = BASE_DIR / "ml_models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# Read dataset
data = []

for fruit in os.listdir(DATASET_DIR):

    fruit_path = DATASET_DIR / fruit

    if not fruit_path.is_dir():
        continue

    for stage in os.listdir(fruit_path):

        stage_path = fruit_path / stage

        if not stage_path.is_dir():
            continue

        for image in os.listdir(stage_path):

            if image.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                data.append({
                    "path": str(stage_path / image),
                    "fruit": fruit,
                    "stage": stage
                })

df = pd.DataFrame(data)

if df.empty:
    raise ValueError("No images found in raw_images!")

print("\nTotal images:", len(df))

# Labels
fruit_names = sorted(df["fruit"].unique())

stage_names = [
    "Unripe",
    "Turning",
    "Ripe",
    "Overripe",
    "Spoiled"
]

# Validate dataset stages
actual_stages = sorted(df["stage"].unique())

if set(actual_stages) != set(stage_names):
    raise ValueError(
        f"Dataset stages are incorrect!\n"
        f"Expected: {stage_names}\n"
        f"Found: {actual_stages}"
    )

print("\nFruit classes:", fruit_names)
print("Ripeness classes:", stage_names)

fruit_map = {v: i for i, v in enumerate(fruit_names)}
stage_map = {v: i for i, v in enumerate(stage_names)}

df["fruit_id"] = df["fruit"].map(fruit_map)
df["stage_id"] = df["stage"].map(stage_map)

# Split each fruit-stage combination independently
train_list = []
val_list = []
test_list = []

for (fruit, stage), group in df.groupby(["fruit", "stage"]):

    group = group.sample(frac=1, random_state=SEED)

    if len(group) < 3:
        raise ValueError(
            f"Not enough images in {fruit} - {stage}: {len(group)}"
        )

    # 70% training, 30% temporary
    train, temp = train_test_split(
        group,
        test_size=0.30,
        random_state=SEED
    )

    # Split temporary data equally into validation and testing
    val, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=SEED
    )

    train_list.append(train)
    val_list.append(val)
    test_list.append(test)

train_df = pd.concat(train_list).reset_index(drop=True)
val_df = pd.concat(val_list).reset_index(drop=True)
test_df = pd.concat(test_list).reset_index(drop=True)

print("\nDataset Split")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

# Save split manifests
for name, frame in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df)
]:
    frame.to_csv(
        RESULT_DIR / f"{name}_manifest.csv",
        index=False
    )

# Dataset loader
def create_dataset(frame, training=False):

    paths = frame["path"].values
    fruit_labels = frame["fruit_id"].values
    stage_labels = frame["stage_id"].values

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, fruit_labels, stage_labels)
    )

    if training:
        ds = ds.shuffle(
            len(frame),
            seed=SEED
        )

    def process(path, fruit, stage):

        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)

        return image, {
            "fruit_output": fruit,
            "stage_output": stage
        }

    return (
        ds.map(
            process,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

train_data = create_dataset(train_df, training=True)
val_data = create_dataset(val_df)
test_data = create_dataset(test_df)

# Data augmentation
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10)
])

# MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# Model architecture
inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

fruit_output = tf.keras.layers.Dense(
    len(fruit_names),
    activation="softmax",
    name="fruit_output"
)(x)

stage_output = tf.keras.layers.Dense(
    len(stage_names),
    activation="softmax",
    name="stage_output"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=[fruit_output, stage_output]
)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),

    loss={
        "fruit_output": "sparse_categorical_crossentropy",
        "stage_output": "sparse_categorical_crossentropy"
    },

    metrics={
        "fruit_output": ["accuracy"],
        "stage_output": ["accuracy"]
    }
)

# Training callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(MODEL_DIR / "best_model.keras"),
        save_best_only=True,
        monitor="val_loss"
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

# Train model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Load best model
model = tf.keras.models.load_model(
    MODEL_DIR / "best_model.keras"
)

# Save final model
model.save(
    MODEL_DIR / "fruitlife_model.keras"
)

# Test evaluation
metrics = model.evaluate(
    test_data,
    return_dict=True
)

# Save labels
with open(MODEL_DIR / "labels.json", "w") as f:

    json.dump({
        "fruit_names": fruit_names,
        "stage_names": stage_names
    }, f, indent=4)

# Save test metrics
with open(MODEL_DIR / "test_metrics.json", "w") as f:

    json.dump(
        {k: float(v) for k, v in metrics.items()},
        f,
        indent=4
    )

print("\nTRAINING COMPLETED!")
print("Model saved successfully!")
print("Location:", MODEL_DIR / "fruitlife_model.keras")

print("\nTest Results:")
print(metrics)
