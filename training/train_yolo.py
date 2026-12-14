"""YOLOv8 fruit object detection training & test evaluation script.

Refuses to train unless `training/validate_yolo_dataset.py` confirms that
`dataset/yolo_fruits/` is complete, properly annotated, and corruption-free.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training.validate_yolo_dataset import validate_yolo_dataset

DATASET_DIR = BASE_DIR / 'dataset' / 'yolo_fruits'
MODEL_OUT = BASE_DIR / 'ml_models' / 'yolo_fruit.pt'
RESULTS_DIR = BASE_DIR / 'results' / 'yolo'


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 fruit detection model.')
    parser.add_argument('--dataset', type=Path, default=DATASET_DIR)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--base-weights', type=str, default='yolov8n.pt')
    args = parser.parse_args()

    print('Step 1/4: Validating YOLO dataset...')
    report = validate_yolo_dataset(args.dataset)
    if not report['valid']:
        print('DATASET VALIDATION FAILED. Training aborted:')
        for err in report['errors']:
            print(' -', err)
        raise SystemExit(1)

    print('Dataset validated:', json.dumps(report['stats'], indent=2))

    if not os.environ.get('YOLO_CONFIG_DIR'):
        cfg_dir = BASE_DIR / '.ultralytics_cache'
        cfg_dir.mkdir(parents=True, exist_ok=True)
        os.environ['YOLO_CONFIG_DIR'] = str(cfg_dir)

    from ultralytics import YOLO

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data_yaml = args.dataset / 'data.yaml'

    print(f'Step 2/4: Training YOLOv8 ({args.base_weights}) for {args.epochs} epochs...')
    model = YOLO(args.base_weights)
    train_results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(RESULTS_DIR),
        name='train_run',
        exist_ok=True,
        seed=42,
    )

    best_weights = Path(train_results.save_dir) / 'weights' / 'best.pt'
    if not best_weights.is_file():
        raise FileNotFoundError(f'Expected best weights not found at {best_weights}')

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, MODEL_OUT)
    print(f'Step 3/4: Saved trained YOLO weights to {MODEL_OUT}')

    print('Step 4/4: Evaluating on test split...')
    trained = YOLO(str(MODEL_OUT))
    val_metrics = trained.val(
        data=str(data_yaml),
        split='test',
        imgsz=args.imgsz,
        project=str(RESULTS_DIR),
        name='test_eval',
        exist_ok=True,
    )

    metrics_payload = {
        'weights': str(MODEL_OUT),
        'dataset_stats': report['stats'],
        'mAP50': float(getattr(val_metrics.box, 'map50', 0.0)),
        'mAP50_95': float(getattr(val_metrics.box, 'map', 0.0)),
        'precision': float(getattr(val_metrics.box, 'mp', 0.0)),
        'recall': float(getattr(val_metrics.box, 'mr', 0.0)),
    }
    (RESULTS_DIR / 'yolo_metrics.json').write_text(
        json.dumps(metrics_payload, indent=2),
        encoding='utf-8',
    )

    # Generate sample predictions on up to 6 test images
    test_images = sorted((args.dataset / 'test' / 'images').glob('*'))[:6]
    if test_images:
        trained.predict(
            source=[str(p) for p in test_images],
            conf=0.25,
            save=True,
            project=str(RESULTS_DIR),
            name='sample_predictions',
            exist_ok=True,
        )

    print('YOLOv8 training and evaluation completed:', json.dumps(metrics_payload, indent=2))


if __name__ == '__main__':
    main()
