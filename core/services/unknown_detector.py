"""Supported-fruit vs Unknown image gate running prior to ripeness/nutrition reporting.

Combines:
1. Optional separate binary classifier (`ml_models/fruit_vs_unknown.keras`) when trained
   on user-collected `dataset/unknown/` images (coconut, untrained fruits, everyday objects).
2. Validation-calibrated per-(fruit, stage) MobileNetV2 sub-centroid similarity,
   global centroid similarity, and softmax confidence thresholds saved in
   `ml_models/unknown_calibration.json`.
"""

import json
import threading
from pathlib import Path

import numpy as np
from django.conf import settings

from core.services.classifier import (
    ClassifierError,
    _load_model_and_labels,
    preprocess_for_mobilenet,
)
from core.utils.image_utils import DISPLAY_FRUIT_CHOICES

CALIBRATION_PATH = Path(settings.ML_MODELS_DIR) / 'unknown_calibration.json'
BINARY_MODEL_PATH = Path(settings.ML_MODELS_DIR) / 'fruit_vs_unknown.keras'

UNKNOWN_USER_MESSAGE = 'Unknown image. Please upload a clear photo of a supported fruit.'

_GATE_LOCK = threading.Lock()
_CACHED_FEAT_MODEL = None
_CACHED_BINARY_MODEL = None
_CACHED_CALIBRATION = None


def reload_unknown_gate():
    """Clear cached calibration and binary gate model (useful after retraining)."""
    global _CACHED_BINARY_MODEL, _CACHED_CALIBRATION
    with _GATE_LOCK:
        _CACHED_BINARY_MODEL = None
        _CACHED_CALIBRATION = None


def _load_gate_artifacts():
    """Load and cache the feature extractor, calibration data, and optional binary classifier."""
    global _CACHED_FEAT_MODEL, _CACHED_BINARY_MODEL, _CACHED_CALIBRATION

    model, labels = _load_model_and_labels()

    if _CACHED_FEAT_MODEL is None or _CACHED_CALIBRATION is None:
        with _GATE_LOCK:
            if _CACHED_FEAT_MODEL is None:
                import tensorflow as tf
                gap_layer = model.get_layer('global_average_pooling2d')
                _CACHED_FEAT_MODEL = tf.keras.Model(inputs=model.input, outputs=gap_layer.output)

            if _CACHED_CALIBRATION is None:
                if CALIBRATION_PATH.is_file():
                    _CACHED_CALIBRATION = json.loads(CALIBRATION_PATH.read_text(encoding='utf-8'))
                else:
                    _CACHED_CALIBRATION = {
                        'thresholds': {
                            'min_fruit_confidence': 0.75,
                            'min_centroid_similarity': 0.575,
                            'min_sub_centroid_similarity': 0.57,
                            'min_binary_supported_prob': 0.55,
                        },
                        'per_fruit_sub_thresholds': {},
                        'centroids': {},
                        'sub_centroids': {},
                    }

            if _CACHED_BINARY_MODEL is None and BINARY_MODEL_PATH.is_file():
                import tensorflow as tf
                _CACHED_BINARY_MODEL = tf.keras.models.load_model(BINARY_MODEL_PATH, compile=False)

    return model, labels, _CACHED_FEAT_MODEL, _CACHED_BINARY_MODEL, _CACHED_CALIBRATION


def check_supported_fruit(image_source) -> dict:
    """Evaluate whether an image belongs to the 10 supported fruits or is Unknown."""
    model, labels, feat_model, bin_model, cal = _load_gate_artifacts()

    try:
        batch = preprocess_for_mobilenet(image_source)
    except Exception as exc:
        raise ClassifierError(f'Failed to preprocess image for validation gate: {exc}') from exc

    feats = feat_model.predict(batch, verbose=0)
    feats_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)

    preds = model.predict(batch, verbose=0)
    fruit_probs = preds['fruit_output'][0] if isinstance(preds, dict) else preds[0][0]
    pred_idx = int(np.argmax(fruit_probs))
    pred_fruit_raw = labels['fruit_names'][pred_idx]
    max_fruit_conf = float(fruit_probs[pred_idx])

    thresholds = cal.get('thresholds', {})
    min_conf = float(thresholds.get('min_fruit_confidence', 0.75))
    min_sim = float(thresholds.get('min_centroid_similarity', 0.575))
    min_sub_default = float(thresholds.get('min_sub_centroid_similarity', 0.57))
    min_bin_prob = float(thresholds.get('min_binary_supported_prob', 0.55))

    centroids = cal.get('centroids') or {}
    centroid_sim = None
    if centroids:
        centroid_mat = np.asarray(list(centroids.values()), dtype=np.float32)
        centroid_sim = float(np.max(feats_norm @ centroid_mat.T))

    # Compare against the predicted fruit's (fruit, stage) sub-centroids
    sub_centroids_map = cal.get('sub_centroids') or {}
    per_fruit_sub_th = cal.get('per_fruit_sub_thresholds') or {}
    sub_sim = None
    sub_th_used = min_sub_default
    if pred_fruit_raw in sub_centroids_map and sub_centroids_map[pred_fruit_raw]:
        sub_mat = np.asarray(list(sub_centroids_map[pred_fruit_raw].values()), dtype=np.float32)
        sub_sim = float(np.max(feats_norm @ sub_mat.T))
        sub_th_used = float(per_fruit_sub_th.get(pred_fruit_raw, min_sub_default))

    binary_prob = None
    if bin_model is not None:
        binary_prob = float(bin_model.predict(feats, verbose=0)[0][0])

    reasons = []
    if binary_prob is not None and binary_prob < min_bin_prob:
        reasons.append(f'binary classifier probability {binary_prob:.2f} < {min_bin_prob:.2f}')
    if sub_sim is not None and sub_sim < sub_th_used:
        reasons.append(f'per-stage feature similarity {sub_sim:.2f} < {sub_th_used:.2f}')
    if centroid_sim is not None and centroid_sim < min_sim:
        reasons.append(f'feature similarity {centroid_sim:.2f} < {min_sim:.2f}')
    if max_fruit_conf < min_conf:
        reasons.append(f'fruit confidence {max_fruit_conf:.2f} < {min_conf:.2f}')

    is_unknown = len(reasons) > 0

    return {
        'is_unknown': is_unknown,
        'status_label': 'Unknown image' if is_unknown else 'Supported fruit',
        'message': UNKNOWN_USER_MESSAGE if is_unknown else '',
        'supported_fruits': DISPLAY_FRUIT_CHOICES,
        'predicted_fruit_raw': pred_fruit_raw,
        'fruit_confidence': round(max_fruit_conf, 4),
        'centroid_similarity': round(centroid_sim, 4) if centroid_sim is not None else None,
        'sub_centroid_similarity': round(sub_sim, 4) if sub_sim is not None else None,
        'binary_supported_prob': round(binary_prob, 4) if binary_prob is not None else None,
        'binary_model_active': bin_model is not None,
        'reasons': reasons,
    }
