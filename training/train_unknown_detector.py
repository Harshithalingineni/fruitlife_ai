"""Calibrate unknown-image thresholds and train the small Supported-Fruit vs Unknown classifier.

Keep `ml_models/fruitlife_model.keras` weights unchanged.
Uses the frozen `mobilenetv2_1.00_224` backbone inside `fruitlife_model.keras` to:
1. Compute per-(fruit, stage) normalized 1280-D sub-centroids from `results/train_manifest.csv`
   and empirically calibrate per-fruit similarity + confidence thresholds on
   `results/validation_manifest.csv` -> saved to `ml_models/unknown_calibration.json`.
2. When unknown images exist under `dataset/unknown/` (coconut green/brown/cut,
   untrained fruits, and everyday non-fruit objects), train a small separate binary
   classifier (`ml_models/fruit_vs_unknown.keras`).

Usage:
    python -m training.train_unknown_detector --calibrate-only
    python -m training.train_unknown_detector
    python -m training.train_unknown_detector --eval-dir C:\\path\\to\\test_images
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
import django  # noqa: E402
django.setup()

from core.services.classifier import _load_model_and_labels, preprocess_for_mobilenet  # noqa: E402
from core.utils.image_utils import ALLOWED_IMAGE_EXTENSIONS  # noqa: E402

CALIBRATION_PATH = BASE_DIR / 'ml_models' / 'unknown_calibration.json'
BINARY_MODEL_PATH = BASE_DIR / 'ml_models' / 'fruit_vs_unknown.keras'
UNKNOWN_DIR = BASE_DIR / 'dataset' / 'unknown'


def _extract_features_and_probs(model, feat_model, paths: list[str]):
    batches = np.concatenate([preprocess_for_mobilenet(p) for p in paths], axis=0)
    feats = feat_model.predict(batches, verbose=0, batch_size=32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    feats_norm = feats / norms
    fp, _ = model.predict(batches, verbose=0, batch_size=32)
    return feats, feats_norm, fp


def calibrate_thresholds() -> dict:
    """Compute per-(fruit, stage) sub-centroids from train split and thresholds from validation split."""
    import tensorflow as tf

    model, labels = _load_model_and_labels()
    gap_layer = model.get_layer('global_average_pooling2d')
    feat_model = tf.keras.Model(inputs=model.input, outputs=gap_layer.output)

    train_df = pd.read_csv(BASE_DIR / 'results' / 'train_manifest.csv')
    val_df = pd.read_csv(BASE_DIR / 'results' / 'validation_manifest.csv')

    _, tr_norm, _ = _extract_features_and_probs(model, feat_model, train_df['path'].tolist())

    # 1. Per-fruit overall centroids
    centroids = {}
    for fruit in sorted(train_df['fruit'].unique()):
        mask = (train_df['fruit'] == fruit).values
        c = tr_norm[mask].mean(axis=0)
        centroids[fruit] = (c / (np.linalg.norm(c) + 1e-8)).tolist()

    # 2. Per-(fruit, stage) sub-centroids (handles ripeness color shifts like green vs yellow banana)
    sub_centroids = {}
    for (fruit, stage), grp in train_df.groupby(['fruit', 'stage']):
        c = tr_norm[grp.index.values].mean(axis=0)
        sub_centroids.setdefault(fruit, {})[stage] = (c / (np.linalg.norm(c) + 1e-8)).tolist()

    centroid_mat = np.asarray(list(centroids.values()), dtype=np.float32)
    _, val_norm, val_fp = _extract_features_and_probs(model, feat_model, val_df['path'].tolist())

    val_max_conf = val_fp.max(axis=1)
    val_max_sim = (val_norm @ centroid_mat.T).max(axis=1)

    # Calibrate per-fruit sub-centroid similarity thresholds on the validation set
    per_fruit_sub_thresholds = {}
    all_val_sub_sims = []
    for fruit in sorted(val_df['fruit'].unique()):
        mask = (val_df['fruit'] == fruit).values
        fruit_subs = np.asarray(list(sub_centroids[fruit].values()), dtype=np.float32)
        sims = (val_norm[mask] @ fruit_subs.T).max(axis=1)
        all_val_sub_sims.extend(sims.tolist())
        p05 = float(np.percentile(sims, 5))
        smin = float(sims.min())
        # Keep balanced threshold calibrated from validation distribution (cap at 0.66 so real/AI photos on varied backgrounds pass)
        per_fruit_sub_thresholds[fruit] = round(max(0.56, min(0.66, (smin + p05) / 2.0)), 4)

    conf_p01 = float(np.percentile(val_max_conf, 1))
    sim_p01 = float(np.percentile(val_max_sim, 1))
    sub_p01 = float(np.percentile(all_val_sub_sims, 1))

    payload = {
        'validation_count': int(len(val_df)),
        'validation_stats': {
            'fruit_conf_min': round(float(val_max_conf.min()), 4),
            'fruit_conf_p01': round(conf_p01, 4),
            'fruit_conf_p05': round(float(np.percentile(val_max_conf, 5)), 4),
            'fruit_conf_median': round(float(np.median(val_max_conf)), 4),
            'centroid_sim_min': round(float(val_max_sim.min()), 4),
            'centroid_sim_p01': round(sim_p01, 4),
            'sub_centroid_sim_p01': round(sub_p01, 4),
            'sub_centroid_sim_median': round(float(np.median(all_val_sub_sims)), 4),
        },
        'thresholds': {
            'min_fruit_confidence': round(max(0.65, min(0.78, conf_p01)), 4),
            'min_centroid_similarity': round(max(0.48, min(0.54, float(val_max_sim.min()))), 4),
            'min_sub_centroid_similarity': round(max(0.56, min(0.62, sub_p01)), 4),
            'min_binary_supported_prob': 0.55,
        },
        'per_fruit_sub_thresholds': per_fruit_sub_thresholds,
        'fruit_names': labels['fruit_names'],
        'centroids': centroids,
        'sub_centroids': sub_centroids,
    }
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return payload


def inspect_unknown_dataset(unknown_dir: Path = UNKNOWN_DIR) -> dict:
    """Count unknown images across coconut, untrained_fruits, and non_fruit folders."""
    counts = {'coconut': 0, 'untrained_fruits': 0, 'non_fruit': 0, 'other': 0}
    paths = []
    if unknown_dir.is_dir():
        for p in sorted(unknown_dir.rglob('*')):
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                paths.append(str(p))
                rel_top = p.relative_to(unknown_dir).parts[0].lower()
                if rel_top in counts:
                    counts[rel_top] += 1
                else:
                    counts['other'] += 1
    return {'total': len(paths), 'counts': counts, 'paths': paths}


def train_binary_classifier(unknown_dir: Path = UNKNOWN_DIR, epochs: int = 12) -> dict:
    """Train a separate small Keras binary classifier (supported fruit vs unknown)."""
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    summary = inspect_unknown_dataset(unknown_dir)
    unknown_paths = summary['paths']
    if summary['total'] < 20:
        raise ValueError(
            f'Found only {summary["total"]} unknown image(s) in {unknown_dir} '
            f'(breakdown: {summary["counts"]}). '
            'Collect coconut (green/brown/cut), untrained fruits, and everyday non-fruit photos first '
            'before training the binary classifier.'
        )

    model, _ = _load_model_and_labels()
    gap_layer = model.get_layer('global_average_pooling2d')
    feat_model = tf.keras.Model(inputs=model.input, outputs=gap_layer.output)

    train_df = pd.read_csv(BASE_DIR / 'results' / 'train_manifest.csv')
    val_df = pd.read_csv(BASE_DIR / 'results' / 'validation_manifest.csv')

    pos_train = train_df['path'].tolist()
    pos_val = val_df['path'].tolist()

    neg_train, neg_val = train_test_split(unknown_paths, test_size=0.20, random_state=42)

    x_tr_pos, _, _ = _extract_features_and_probs(model, feat_model, pos_train)
    x_tr_neg, _, _ = _extract_features_and_probs(model, feat_model, neg_train)
    x_va_pos, _, _ = _extract_features_and_probs(model, feat_model, pos_val)
    x_va_neg, _, _ = _extract_features_and_probs(model, feat_model, neg_val)

    x_train = np.concatenate([x_tr_pos, x_tr_neg], axis=0)
    y_train = np.concatenate([np.ones(len(x_tr_pos)), np.zeros(len(x_tr_neg))])

    x_val = np.concatenate([x_va_pos, x_va_neg], axis=0)
    y_val = np.concatenate([np.ones(len(x_va_pos)), np.zeros(len(x_va_neg))])

    tf.keras.utils.set_random_seed(42)
    inp = tf.keras.Input(shape=(x_train.shape[1],))
    x = tf.keras.layers.Dropout(0.3)(inp)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    out = tf.keras.layers.Dense(1, activation='sigmoid', name='supported_prob')(x)

    bin_model = tf.keras.Model(inputs=inp, outputs=out)
    bin_model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )

    weight_neg = max(1.0, len(x_tr_pos) / max(1, len(x_tr_neg)))
    bin_model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=32,
        class_weight={0: weight_neg, 1: 1.0},
        verbose=1,
    )

    val_probs = bin_model.predict(x_val, verbose=0).ravel()
    best_th, best_bal_acc = 0.55, 0.0
    for th in np.linspace(0.40, 0.85, 19):
        preds = (val_probs >= th).astype(int)
        tpr = float(((preds == 1) & (y_val == 1)).sum() / max(1, (y_val == 1).sum()))
        tnr = float(((preds == 0) & (y_val == 0)).sum() / max(1, (y_val == 0).sum()))
        bal = (tpr + tnr) / 2.0
        if bal > best_bal_acc:
            best_bal_acc = bal
            best_th = float(th)

    bin_model.save(BINARY_MODEL_PATH)

    cal = json.loads(CALIBRATION_PATH.read_text(encoding='utf-8')) if CALIBRATION_PATH.is_file() else calibrate_thresholds()
    cal['thresholds']['min_binary_supported_prob'] = round(best_th, 4)
    cal['binary_validation_balanced_accuracy'] = round(best_bal_acc, 4)
    cal['unknown_training_counts'] = summary['counts']
    cal['unknown_training_total'] = summary['total']
    CALIBRATION_PATH.write_text(json.dumps(cal, indent=2), encoding='utf-8')
    return cal


def evaluate_unknown_folder(eval_dir: Path, expected_label: str = 'unknown') -> dict:
    """Evaluate `check_supported_fruit` on a folder of held-out images (e.g., coconut or banana)."""
    from core.services.unknown_detector import check_supported_fruit, reload_unknown_gate

    reload_unknown_gate()
    if not eval_dir.is_dir():
        raise FileNotFoundError(f'Evaluation directory not found: {eval_dir}')

    imgs = [p for p in sorted(eval_dir.rglob('*')) if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS]
    if not imgs:
        raise ValueError(f'No images found under {eval_dir}')

    unknown_count = 0
    supported_count = 0
    details = []
    for p in imgs:
        res = check_supported_fruit(p)
        if res['is_unknown']:
            unknown_count += 1
        else:
            supported_count += 1
        details.append({
            'file': str(p.relative_to(eval_dir)),
            'is_unknown': res['is_unknown'],
            'predicted_raw': res.get('predicted_fruit_raw'),
            'fruit_conf': res.get('fruit_confidence'),
            'sub_sim': res.get('sub_centroid_similarity'),
            'binary_prob': res.get('binary_supported_prob'),
        })

    expected_unknown = expected_label == 'unknown'
    correct = unknown_count if expected_unknown else supported_count
    return {
        'eval_dir': str(eval_dir),
        'expected': expected_label,
        'total': len(imgs),
        'classified_unknown': unknown_count,
        'classified_supported': supported_count,
        'accuracy': round(correct / len(imgs), 4),
        'details': details,
    }


def main():
    parser = argparse.ArgumentParser(description='Calibrate, train, and evaluate Supported-Fruit vs Unknown detector.')
    parser.add_argument('--calibrate-only', action='store_true', help='Only compute validation calibration JSON.')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--eval-unknown', type=Path, help='Evaluate a held-out folder expected to be Unknown (e.g., coconuts).')
    parser.add_argument('--eval-supported', type=Path, help='Evaluate a folder expected to be Supported (e.g., dataset/test/Banana).')
    args = parser.parse_args()

    if args.eval_unknown:
        print(json.dumps(evaluate_unknown_folder(args.eval_unknown, 'unknown'), indent=2))
        return
    if args.eval_supported:
        print(json.dumps(evaluate_unknown_folder(args.eval_supported, 'supported'), indent=2))
        return

    cal = calibrate_thresholds()
    print('Saved validation calibration to:', CALIBRATION_PATH)
    print('Global thresholds:', json.dumps(cal['thresholds'], indent=2))
    print('Per-fruit sub-centroid thresholds:', json.dumps(cal['per_fruit_sub_thresholds'], indent=2))

    if not args.calibrate_only:
        try:
            updated = train_binary_classifier(epochs=args.epochs)
            print('Trained binary classifier saved to:', BINARY_MODEL_PATH)
            print('Updated metrics:', json.dumps({
                'thresholds': updated['thresholds'],
                'binary_validation_balanced_accuracy': updated.get('binary_validation_balanced_accuracy'),
                'unknown_training_counts': updated.get('unknown_training_counts'),
            }, indent=2))
        except ValueError as exc:
            print('Binary classifier training skipped:', exc)


if __name__ == '__main__':
    main()
