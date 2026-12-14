"""Optional YOLOv8 fruit object detection service.

Loads `ml_models/yolo_fruit.pt` only when valid trained weights exist.
Never fabricates bounding boxes when YOLO weights are missing or pending.
"""

import io
import os
import threading
from pathlib import Path
import cv2
import numpy as np
from django.conf import settings
from PIL import Image

from core.utils.image_utils import load_rgb_pil_image

_YOLO_LOCK = threading.Lock()
_CACHED_YOLO = None
_YOLO_LOAD_ERROR = None


def _ensure_yolo_config_dir():
    if os.environ.get('YOLO_CONFIG_DIR'):
        return
    fallback = Path(settings.BASE_DIR) / '.ultralytics_cache'
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(fallback)


def get_yolo_status() -> dict:
    """Report whether trained YOLO weights are present and ready."""
    weights_path = Path(settings.YOLO_MODEL_PATH)
    return {
        'available': weights_path.is_file(),
        'status': 'ready' if weights_path.is_file() else 'pending',
        'weights_path': str(weights_path),
        'load_error': _YOLO_LOAD_ERROR,
        'note': (
            'YOLOv8 object detection identifies and localizes supported fruit classes via bounding boxes '
            '(does not independently predict ripeness).'
            if weights_path.is_file()
            else 'YOLOv8 training is pending: place the complete valid dataset in dataset/yolo_fruits/ '
                 'and run training/train_yolo.py to generate ml_models/yolo_fruit.pt.'
        ),
    }


def _load_yolo_model():
    global _CACHED_YOLO, _YOLO_LOAD_ERROR
    weights_path = Path(settings.YOLO_MODEL_PATH)
    if not weights_path.is_file():
        return None
    if _CACHED_YOLO is not None:
        return _CACHED_YOLO
    with _YOLO_LOCK:
        if _CACHED_YOLO is not None:
            return _CACHED_YOLO
        try:
            _ensure_yolo_config_dir()
            from ultralytics import YOLO
            _CACHED_YOLO = YOLO(str(weights_path))
            _YOLO_LOAD_ERROR = None
            return _CACHED_YOLO
        except Exception as exc:
            _YOLO_LOAD_ERROR = f'{type(exc).__name__}: {exc}'
            return None


def detect_fruits_yolo(image_source, conf_threshold: float = 0.25) -> dict:
    """Detect fruit bounding boxes using YOLOv8 if trained weights exist."""
    status = get_yolo_status()
    if not status['available']:
        return {
            'available': False,
            'status': 'pending',
            'message': status['note'],
            'detections': [],
            'summary': 'YOLO detection pending (weights not yet trained).',
            'annotated_bytes': None,
        }

    model = _load_yolo_model()
    if model is None:
        return {
            'available': False,
            'status': 'error',
            'message': f'Unable to load YOLO weights: {_YOLO_LOAD_ERROR}',
            'detections': [],
            'summary': 'YOLO weights could not be loaded.',
            'annotated_bytes': None,
        }

    try:
        pil_img = load_rgb_pil_image(image_source)
        rgb = np.asarray(pil_img)
        results = model.predict(source=rgb, conf=conf_threshold, verbose=False)
        detections = []
        annotated_rgb = rgb.copy()

        if results:
            res = results[0]
            names = res.names or {}
            boxes = res.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                    label = names.get(cls_id, f'class_{cls_id}')
                    detections.append({
                        'class_id': cls_id,
                        'class_name': label,
                        'confidence': round(conf * 100, 2),
                        'bbox_xyxy': [x1, y1, x2, y2],
                    })
                    cv2.rectangle(annotated_rgb, (x1, y1), (x2, y2), (38, 123, 62), 3)
                    text = f'{label} {conf * 100:.1f}%'
                    cv2.putText(
                        annotated_rgb,
                        text,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (38, 123, 62),
                        2,
                    )

        annotated_bytes = None
        if detections:
            out_img = Image.fromarray(annotated_rgb)
            buf = io.BytesIO()
            out_img.save(buf, format='JPEG', quality=90)
            annotated_bytes = buf.getvalue()

        summary = (
            f"Detected {len(detections)} fruit object(s): "
            + ', '.join(f"{d['class_name']} ({d['confidence']}%)" for d in detections)
            if detections
            else 'YOLOv8 ran successfully but found no matching fruit bounding boxes above threshold.'
        )

        return {
            'available': True,
            'status': 'completed',
            'message': summary,
            'detections': detections,
            'summary': summary,
            'annotated_bytes': annotated_bytes,
        }
    except Exception as exc:
        return {
            'available': True,
            'status': 'error',
            'message': f'YOLO inference error: {exc}',
            'detections': [],
            'summary': 'YOLO detection failed on this image.',
            'annotated_bytes': None,
        }
