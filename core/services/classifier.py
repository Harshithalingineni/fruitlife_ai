"""Reusable TensorFlow/Keras MobileNetV2 inference service.

Important preprocessing note:
Inspection of `ml_models/fruitlife_model.keras` and `training/train.py` shows that
`tf.keras.applications.mobilenet_v2.preprocess_input` is serialized INSIDE the Keras
model graph (`true_divide` and `subtract` layers before `mobilenetv2_1.00_224`).
Therefore, inference MUST pass float32 RGB pixel values in [0, 255] resized to 224x224,
matching `training/evaluate.py` and `test_prediction.py`. Calling `preprocess_input`
again externally would double-normalize the image and corrupt predictions.
"""

import json
import os
import threading
from pathlib import Path
import numpy as np
from django.conf import settings

from core.utils.image_utils import (
    get_freshness_label,
    load_rgb_pil_image,
    normalize_fruit_name,
)

IMAGE_SIZE = (224, 224)
LOW_CONFIDENCE_THRESHOLD = 0.60
MODEL_VERSION_TAG = 'MobileNetV2-DualHead-v1'

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL = None
_CACHED_LABELS = None
_LOAD_ERROR = None


class ClassifierError(RuntimeError):
    """Raised when the classification model cannot be loaded or run."""


def _ensure_writable_keras_home():
    """Ensure KERAS_HOME points to an accessible directory before importing TensorFlow."""
    if os.environ.get('KERAS_HOME'):
        return
    default_keras = Path.home() / '.keras'
    probe_file = default_keras / 'keras.json'
    try:
        if probe_file.exists():
            with open(probe_file, 'r', encoding='utf-8'):
                pass
            return
        if default_keras.exists() and os.access(default_keras, os.W_OK):
            return
    except OSError:
        pass
    fallback = Path(settings.BASE_DIR) / '.keras_cache'
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ['KERAS_HOME'] = str(fallback)


def _load_model_and_labels():
    """Load and validate the Keras model and labels.json once per process."""
    global _CACHED_MODEL, _CACHED_LABELS, _LOAD_ERROR

    if _CACHED_MODEL is not None and _CACHED_LABELS is not None:
        return _CACHED_MODEL, _CACHED_LABELS

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_LABELS is not None:
            return _CACHED_MODEL, _CACHED_LABELS

        model_path = Path(settings.KERAS_MODEL_PATH)
        labels_path = Path(settings.KERAS_LABELS_PATH)

        if not model_path.is_file():
            _LOAD_ERROR = f'Trained Keras model not found at {model_path}'
            raise ClassifierError(_LOAD_ERROR)
        if not labels_path.is_file():
            _LOAD_ERROR = f'Class labels file not found at {labels_path}'
            raise ClassifierError(_LOAD_ERROR)

        try:
            _ensure_writable_keras_home()
            os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
            os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
            os.environ.setdefault('OMP_NUM_THREADS', '1')
            import tensorflow as tf
            try:
                tf.config.threading.set_intra_op_parallelism_threads(1)
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except Exception:
                pass

            with open(labels_path, 'r', encoding='utf-8') as f:
                labels = json.load(f)

            fruit_names = labels.get('fruit_names', [])
            stage_names = labels.get('stage_names', [])
            if not fruit_names or not stage_names:
                raise ClassifierError('labels.json is missing fruit_names or stage_names.')

            model = tf.keras.models.load_model(model_path, compile=False)

            output_names = list(getattr(model, 'output_names', []))
            if output_names != ['fruit_output', 'stage_output']:
                raise ClassifierError(
                    f'Unexpected model output names: {output_names}. '
                    f'Expected [\'fruit_output\', \'stage_output\'].'
                )

            fruit_units = model.outputs[0].shape[-1]
            stage_units = model.outputs[1].shape[-1]
            if fruit_units != len(fruit_names) or stage_units != len(stage_names):
                raise ClassifierError(
                    f'Label count mismatch: model ({fruit_units}, {stage_units}) vs '
                    f'labels.json ({len(fruit_names)}, {len(stage_names)}).'
                )

            _CACHED_MODEL = model
            _CACHED_LABELS = labels
            _LOAD_ERROR = None
            return _CACHED_MODEL, _CACHED_LABELS
        except ClassifierError:
            raise
        except Exception as exc:
            _LOAD_ERROR = f'{type(exc).__name__}: {exc}'
            raise ClassifierError(f'Failed to load classification model: {_LOAD_ERROR}') from exc


def get_classifier_status() -> dict:
    """Return model availability and metadata without failing callers."""
    model_path = Path(settings.KERAS_MODEL_PATH)
    labels_path = Path(settings.KERAS_LABELS_PATH)
    labels = {}
    if labels_path.is_file():
        try:
            labels = json.loads(labels_path.read_text(encoding='utf-8'))
        except Exception:
            labels = {}

    return {
        'model_exists': model_path.is_file(),
        'labels_exists': labels_path.is_file(),
        'model_loaded': _CACHED_MODEL is not None,
        'model_path': str(model_path),
        'model_version': MODEL_VERSION_TAG,
        'fruit_classes': [normalize_fruit_name(f) for f in labels.get('fruit_names', [])],
        'raw_fruit_classes': labels.get('fruit_names', []),
        'stage_classes': labels.get('stage_names', []),
        'load_error': _LOAD_ERROR,
    }


def preprocess_for_mobilenet(image_source) -> np.ndarray:
    """Convert image to RGB, resize to 224x224, and return float32 [0, 255] batch array.

    Note: `fruitlife_model.keras` contains internal MobileNetV2 preprocessing layers
    (`true_divide` and `subtract`), so pixel values remain in [0, 255] here.
    """
    pil_img = load_rgb_pil_image(image_source)
    resized = pil_img.resize(IMAGE_SIZE)
    arr = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict_fruit_and_ripeness(image_source) -> dict:
    """Run MobileNetV2 dual-head inference on a single image."""
    model, labels = _load_model_and_labels()

    try:
        batch = preprocess_for_mobilenet(image_source)
    except Exception as exc:
        raise ClassifierError(f'Failed to decode or preprocess image: {exc}') from exc

    try:
        predictions = model.predict(batch, verbose=0)
    except Exception as exc:
        raise ClassifierError(f'Model inference failed: {exc}') from exc

    if isinstance(predictions, dict):
        fruit_probs = np.asarray(predictions['fruit_output'][0], dtype=float)
        stage_probs = np.asarray(predictions['stage_output'][0], dtype=float)
    else:
        fruit_probs = np.asarray(predictions[0][0], dtype=float)
        stage_probs = np.asarray(predictions[1][0], dtype=float)

    fruit_names = labels['fruit_names']
    stage_names = labels['stage_names']

    fruit_idx = int(np.argmax(fruit_probs))
    stage_idx = int(np.argmax(stage_probs))

    raw_fruit = fruit_names[fruit_idx]
    display_fruit = normalize_fruit_name(raw_fruit)
    ripeness = stage_names[stage_idx]

    fruit_conf = float(fruit_probs[fruit_idx])
    stage_conf = float(stage_probs[stage_idx])

    fruit_prob_map = {
        normalize_fruit_name(name): round(float(prob) * 100, 2)
        for name, prob in sorted(
            zip(fruit_names, fruit_probs),
            key=lambda item: float(item[1]),
            reverse=True,
        )
    }
    stage_prob_map = {
        name: round(float(prob) * 100, 2)
        for name, prob in zip(stage_names, stage_probs)
    }

    low_confidence = min(fruit_conf, stage_conf) < LOW_CONFIDENCE_THRESHOLD

    return {
        'fruit_label_raw': raw_fruit,
        'fruit_name': display_fruit,
        'fruit_confidence': fruit_conf,
        'fruit_confidence_pct': round(fruit_conf * 100, 2),
        'ripeness': ripeness,
        'ripeness_confidence': stage_conf,
        'ripeness_confidence_pct': round(stage_conf * 100, 2),
        'freshness': get_freshness_label(ripeness),
        'fruit_probabilities': fruit_prob_map,
        'stage_probabilities': stage_prob_map,
        'low_confidence': low_confidence,
        'model_version': MODEL_VERSION_TAG,
        'disclaimer': (
            'Predictions reflect visual patterns learned from the training dataset. '
            'Real-world phone photos under different lighting or backgrounds may have lower confidence.'
        ),
    }
