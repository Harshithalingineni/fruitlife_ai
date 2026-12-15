
import os
import json
import hashlib
import numpy as np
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

# Split each fruit-stage combination independently: 60% train / 20% validation / 20% test
train_list = []
val_list = []
test_list = []

for (fruit, stage), group in df.groupby(["fruit", "stage"]):

    group = group.sample(frac=1, random_state=SEED)

    if len(group) < 5:
        raise ValueError(
            f"Not enough images in {fruit} - {stage}: {len(group)}"
        )

    # 60% training, 40% temporary
    train, temp = train_test_split(
        group,
        test_size=0.40,
        random_state=SEED
    )

    # Split temporary data equally into 20% validation and 20% testing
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

print("\nDataset Split (60% train / 20% val / 20% test)")
print("Training (unique):", len(train_df))
print("Validation (unique):", len(val_df))
print("Testing (unique):", len(test_df))

# Save clean original split manifests (used by evaluate.py and train_unknown_detector.py)
for name, frame in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df)
]:
    frame.to_csv(
        RESULT_DIR / f"{name}_manifest.csv",
        index=False
    )


def _synthesize_natural_background(rng, size=224):
    """Create a varied realistic tabletop/indoor/outdoor background (224x224 uint8 RGB)."""
    palettes = [
        ((145, 105, 72), (105, 72, 46)),   # warm wood table
        ((205, 198, 186), (170, 162, 150)), # kitchen counter / stone
        ((65, 72, 78), (40, 44, 48)),       # dark matte slate
        ((88, 128, 72), (55, 92, 46)),      # leafy outdoor green
        ((215, 200, 175), (185, 168, 142)), # warm linen/cream
        ((120, 136, 152), (82, 96, 112)),   # cool indoor shadow
    ]
    c1, c2 = palettes[int(rng.integers(0, len(palettes)))]
    c1 = np.array(c1, dtype=np.float32) + rng.uniform(-18, 18, size=3)
    c2 = np.array(c2, dtype=np.float32) + rng.uniform(-18, 18, size=3)

    if rng.random() < 0.5:
        grad = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    else:
        grad = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :, None]
    bg = c1 * (1.0 - grad) + c2 * grad

    # Add subtle coarse surface texture + fine camera sensor grain
    low = rng.normal(0.0, 12.0, size=(size // 16, size // 16, 3)).astype(np.float32)
    import cv2
    low_up = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0.0, 4.5, size=(size, size, 3)).astype(np.float32)
    bg = np.clip(bg + low_up + grain, 0, 255).astype(np.uint8)
    return bg


def _extract_white_bg_mask(rgb):
    """Segment connected near-white studio background from the 4 corners using OpenCV floodFill."""
    import cv2

    h, w = rgb.shape[:2]
    corners = np.concatenate([
        rgb[:4, :4].reshape(-1, 3),
        rgb[:4, -4:].reshape(-1, 3),
        rgb[-4:, :4].reshape(-1, 3),
        rgb[-4:, -4:].reshape(-1, 3),
    ], axis=0)
    mean_rgb = corners.mean(axis=0)
    # Only segment when corners are genuinely bright neutral studio white
    if mean_rgb.min() < 222 or (mean_rgb.max() - mean_rgb.min()) > 32:
        return None

    padded = cv2.copyMakeBorder(rgb, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    mask = np.zeros((h + 6, w + 6), np.uint8)
    bgr = cv2.cvtColor(padded, cv2.COLOR_RGB2BGR)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    for seed_pt in [(0, 0), (w + 3, 0), (0, h + 3), (w + 3, h + 3)]:
        cv2.floodFill(bgr, mask, seed_pt, (0, 0, 0), (24, 24, 24), (24, 24, 24), flags)

    bg_mask = mask[3:-3, 3:-3]
    fg_mask = (bg_mask == 0).astype(np.float32)
    if fg_mask.mean() < 0.08 or fg_mask.mean() > 0.95:
        return None
    fg_mask = cv2.GaussianBlur(fg_mask, (5, 5), 1.0)
    return np.clip(fg_mask, 0.0, 1.0)[..., None]


def build_train_views(train_frame):
    """Generate train-only background-randomized views so studio cutouts generalize to real & AI photos."""
    import shutil
    import cv2
    from PIL import Image, ImageOps

    cache_dir = BASE_DIR / "dataset" / ".train_bg_cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    rows = []

    for idx, row in train_frame.iterrows():
        src_path = Path(row["path"])
        rows.append({
            "path": str(src_path),
            "fruit_id": int(row["fruit_id"]),
            "stage_id": int(row["stage_id"]),
        })

        with Image.open(src_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            rgb = np.asarray(im, dtype=np.uint8)

        fg_alpha = _extract_white_bg_mask(rgb)
        if fg_alpha is not None:
            # 2 randomized natural backgrounds with random scale/shift for studio cutouts
            for v in range(2):
                bg = _synthesize_natural_background(rng, IMAGE_SIZE[0]).astype(np.float32)
                scale = float(rng.uniform(0.66, 0.96))
                new_sz = max(96, int(IMAGE_SIZE[0] * scale))
                fg_scaled = cv2.resize(rgb, (new_sz, new_sz), interpolation=cv2.INTER_AREA).astype(np.float32)
                al_scaled = cv2.resize(fg_alpha[:, :, 0], (new_sz, new_sz), interpolation=cv2.INTER_AREA)[..., None]

                canvas_fg = np.zeros_like(bg)
                canvas_al = np.zeros((IMAGE_SIZE[0], IMAGE_SIZE[0], 1), dtype=np.float32)
                max_off = IMAGE_SIZE[0] - new_sz
                ox = int(rng.integers(0, max_off + 1))
                oy = int(rng.integers(0, max_off + 1))
                canvas_fg[oy:oy + new_sz, ox:ox + new_sz] = fg_scaled
                canvas_al[oy:oy + new_sz, ox:ox + new_sz] = al_scaled

                comp = np.clip(canvas_fg * canvas_al + bg * (1.0 - canvas_al), 0, 255).astype(np.uint8)
                out_p = cache_dir / f"tr_{idx}_bg{v}.jpg"
                Image.fromarray(comp).save(out_p, quality=92)
                rows.append({"path": str(out_p), "fruit_id": int(row["fruit_id"]), "stage_id": int(row["stage_id"])})
        else:
            # Natural-background classes (e.g. Banana/Mango/Dragon Fruit): add 1 zoomed crop + 1 light-bordered card view
            h, w = rgb.shape[:2]
            crop_frac = float(rng.uniform(0.68, 0.86))
            cw, ch = int(w * crop_frac), int(h * crop_frac)
            cx = int(rng.integers(0, max(1, w - cw + 1)))
            cy = int(rng.integers(0, max(1, h - ch + 1)))
            cropped = cv2.resize(rgb[cy:cy + ch, cx:cx + cw], IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
            out_crop = cache_dir / f"tr_{idx}_crop.jpg"
            Image.fromarray(cropped).save(out_crop, quality=92)
            rows.append({"path": str(out_crop), "fruit_id": int(row["fruit_id"]), "stage_id": int(row["stage_id"])})

            card = np.full((IMAGE_SIZE[0], IMAGE_SIZE[0], 3), int(rng.integers(236, 253)), dtype=np.uint8)
            pad_sz = int(IMAGE_SIZE[0] * float(rng.uniform(0.74, 0.88)))
            ox = (IMAGE_SIZE[0] - pad_sz) // 2
            oy = (IMAGE_SIZE[0] - pad_sz) // 2
            card[oy:oy + pad_sz, ox:ox + pad_sz] = cv2.resize(rgb, (pad_sz, pad_sz), interpolation=cv2.INTER_AREA)
            out_card = cache_dir / f"tr_{idx}_card.jpg"
            Image.fromarray(card).save(out_card, quality=92)
            rows.append({"path": str(out_card), "fruit_id": int(row["fruit_id"]), "stage_id": int(row["stage_id"])})

    aug_df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"Expanded training views (train-only, zero val/test leakage): {len(aug_df)}")
    return aug_df


aug_train_df = build_train_views(train_df)


# Dataset loader (matches PIL RGB preprocessing used in classifier.py & evaluate.py)
def create_dataset(frame, training=False):
    from PIL import Image, ImageOps

    paths = frame["path"].tolist()
    fruit_labels = frame["fruit_id"].values.astype(np.int32)
    stage_labels = frame["stage_id"].values.astype(np.int32)

    images = np.empty((len(paths), IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize(IMAGE_SIZE)
            images[i] = np.asarray(im, dtype=np.float32)

    ds = tf.data.Dataset.from_tensor_slices(
        (images, {"fruit_output": fruit_labels, "stage_output": stage_labels})
    )
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_data = create_dataset(aug_train_df, training=True)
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

# Save final inference model without optimizer state (smaller & faster on Render)
model.save(
    MODEL_DIR / "fruitlife_model.keras",
    include_optimizer=False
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
