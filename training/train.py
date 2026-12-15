
import os
import json
import hashlib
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
STAGE1_EPOCHS = 12
STAGE2_EPOCHS = 15
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# Read dataset and deduplicate exact image files by MD5 hash to prevent split leakage
data = []
seen_hashes = set()
duplicate_count = 0

for fruit in sorted(os.listdir(DATASET_DIR)):

    fruit_path = DATASET_DIR / fruit

    if not fruit_path.is_dir():
        continue

    for stage in sorted(os.listdir(fruit_path)):

        stage_path = fruit_path / stage

        if not stage_path.is_dir():
            continue

        for image in sorted(os.listdir(stage_path)):

            if image.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                img_path = stage_path / image
                file_hash = hashlib.md5(img_path.read_bytes()).hexdigest()
                if file_hash in seen_hashes:
                    duplicate_count += 1
                    continue
                seen_hashes.add(file_hash)
                data.append({
                    "path": str(img_path),
                    "fruit": fruit,
                    "stage": stage
                })

df = pd.DataFrame(data)

if df.empty:
    raise ValueError("No images found in raw_images!")

print(f"\nTotal unique images: {len(df)} (skipped {duplicate_count} exact duplicates)")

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

# Phone-camera realistic augmentation layers (kept inside graph; disabled at inference)
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.12),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomTranslation(0.08, 0.08),
    tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.15, value_range=(0, 255)),
], name="phone_camera_augmentation")

# MobileNetV2 (try ImageNet / local cache; fall back to backed-up ImageNet backbone inside workspace when sandboxed/offline)
local_mnet_h5 = (
    Path.home()
    / ".keras"
    / "models"
    / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
)
backup_keras = BASE_DIR / "backups" / "before_9fruit_retrain" / "ml_models" / "fruitlife_model.keras"

base_model = None
try:
    if local_mnet_h5.exists():
        candidate = tf.keras.applications.MobileNetV2(
            weights=None,
            include_top=False,
            input_shape=(224, 224, 3)
        )
        candidate.load_weights(str(local_mnet_h5))
        base_model = candidate
except Exception:
    base_model = None

if base_model is None:
    try:
        base_model = tf.keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
    except Exception:
        if not backup_keras.exists():
            raise
        base_model = tf.keras.applications.MobileNetV2(
            weights=None,
            include_top=False,
            input_shape=(224, 224, 3)
        )
        old_model = tf.keras.models.load_model(backup_keras)
        old_base = next(l for l in old_model.layers if "mobilenetv2" in l.name.lower())
        base_model.set_weights(old_base.get_weights())
        print("Loaded ImageNet MobileNetV2 backbone from local workspace backup.")

base_model.trainable = False

# Build two-head model with dedicated branches so fruit ID and ripeness features don't compete
inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

gap = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)

fruit_branch = tf.keras.layers.Dropout(0.3)(gap)
fruit_branch = tf.keras.layers.Dense(192, activation="relu")(fruit_branch)
fruit_branch = tf.keras.layers.Dropout(0.2)(fruit_branch)
fruit_output = tf.keras.layers.Dense(
    len(fruit_names),
    activation="softmax",
    name="fruit_output"
)(fruit_branch)

stage_branch = tf.keras.layers.Dropout(0.35)(gap)
stage_branch = tf.keras.layers.Dense(256, activation="relu")(stage_branch)
stage_branch = tf.keras.layers.Dropout(0.25)(stage_branch)
stage_output = tf.keras.layers.Dense(
    len(stage_names),
    activation="softmax",
    name="stage_output"
)(stage_branch)

model = tf.keras.Model(
    inputs=inputs,
    outputs=[fruit_output, stage_output]
)

LOSSES = {
    "fruit_output": "sparse_categorical_crossentropy",
    "stage_output": "sparse_categorical_crossentropy"
}
LOSS_WEIGHTS = {
    "fruit_output": 1.0,
    "stage_output": 1.5
}
METRICS = {
    "fruit_output": ["accuracy"],
    "stage_output": ["accuracy"]
}

# Stage 1: Train classification heads with frozen MobileNetV2 backbone
print("\n--- Stage 1: Training classification heads (frozen backbone) ---")
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=LOSSES,
    loss_weights=LOSS_WEIGHTS,
    metrics=METRICS
)

stage1_ckpt_path = MODEL_DIR / "best_stage1.keras"
stage1_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(stage1_ckpt_path),
        save_best_only=True,
        monitor="val_loss"
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-5
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

model.fit(
    train_data,
    validation_data=val_data,
    epochs=STAGE1_EPOCHS,
    callbacks=stage1_callbacks
)

stage1_model = tf.keras.models.load_model(stage1_ckpt_path)
stage1_val = stage1_model.evaluate(val_data, return_dict=True, verbose=0)
print("Stage 1 Best Val Metrics:", stage1_val)

# Stage 2: Fine-tune top 35 layers of MobileNetV2 (keeping BatchNormalization frozen)
print("\n--- Stage 2: Fine-tuning top MobileNetV2 layers ---")
backbone = next(l for l in stage1_model.layers if "mobilenetv2" in l.name.lower())
backbone.trainable = True
for layer in backbone.layers[:-35]:
    layer.trainable = False
for layer in backbone.layers[-35:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

stage1_model.compile(
    optimizer=tf.keras.optimizers.Adam(5e-5),
    loss=LOSSES,
    loss_weights=LOSS_WEIGHTS,
    metrics=METRICS
)

stage2_ckpt_path = MODEL_DIR / "best_model.keras"
stage2_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(stage2_ckpt_path),
        save_best_only=True,
        monitor="val_loss"
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
]

stage1_model.fit(
    train_data,
    validation_data=val_data,
    epochs=STAGE2_EPOCHS,
    callbacks=stage2_callbacks
)

stage2_model = tf.keras.models.load_model(stage2_ckpt_path)
stage2_val = stage2_model.evaluate(val_data, return_dict=True, verbose=0)
print("Stage 2 Best Val Metrics:", stage2_val)

if stage2_val.get("loss", float("inf")) <= stage1_val.get("loss", float("inf")):
    model = stage2_model
    print("Selected Stage 2 fine-tuned model.")
else:
    model = tf.keras.models.load_model(stage1_ckpt_path)
    model.save(stage2_ckpt_path)
    print("Kept Stage 1 model (lower validation loss).")

if stage1_ckpt_path.exists():
    stage1_ckpt_path.unlink()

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
