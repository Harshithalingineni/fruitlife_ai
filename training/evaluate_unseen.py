"""Evaluate FruitLife AI MobileNetV2 classifier on genuinely unseen images.

Usage:
    python training/evaluate_unseen.py --dir path/to/unseen_images

Expected folder structure inside --dir:
    unseen_images/
        <FruitName>/
            <RipenessStage>/
                image1.jpg
                ...

Folder names are normalized (e.g., Apple -> Apple, Custard_Apple -> Custard Apple,
Transform -> Turning) so real-world phone photos can be evaluated cleanly without
leaking training or internal validation/test splits.
"""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
import django  # noqa: E402
django.setup()

from core.services.classifier import predict_fruit_and_ripeness  # noqa: E402
from core.utils.image_utils import ALLOWED_IMAGE_EXTENSIONS, normalize_fruit_name  # noqa: E402

STAGE_ALIASES = {
    'unripe': 'Unripe',
    'turning': 'Turning',
    'transform': 'Turning',
    'ripe': 'Ripe',
    'overripe': 'Overripe',
    'spoiled': 'Spoiled',
}


def normalize_stage(name: str) -> str:
    return STAGE_ALIASES.get(name.strip().lower(), name.strip().title())


def main():
    parser = argparse.ArgumentParser(description='Evaluate classifier on genuinely unseen images.')
    parser.add_argument('--dir', type=Path, required=True, help='Root folder of unseen labeled images.')
    parser.add_argument(
        '--out',
        type=Path,
        default=BASE_DIR / 'results' / 'unseen_evaluation.json',
        help='Where to save evaluation metrics JSON.',
    )
    args = parser.parse_args()

    if not args.dir.is_dir():
        raise FileNotFoundError(f'Unseen image directory not found: {args.dir}')

    y_true_fruit, y_pred_fruit = [], []
    y_true_stage, y_pred_stage = [], []
    failed = []

    for fruit_dir in sorted(args.dir.iterdir()):
        if not fruit_dir.is_dir():
            continue
        actual_fruit = normalize_fruit_name(fruit_dir.name)
        for stage_dir in sorted(fruit_dir.iterdir()):
            if not stage_dir.is_dir():
                continue
            actual_stage = normalize_stage(stage_dir.name)
            for img_path in sorted(stage_dir.rglob('*')):
                if not img_path.is_file() or img_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                    continue
                try:
                    res = predict_fruit_and_ripeness(img_path)
                    y_true_fruit.append(actual_fruit)
                    y_pred_fruit.append(res['fruit_name'])
                    y_true_stage.append(actual_stage)
                    y_pred_stage.append(res['ripeness'])
                except Exception as exc:
                    failed.append({'path': str(img_path), 'error': str(exc)})

    total = len(y_true_fruit)
    if total == 0:
        raise ValueError(
            f'No valid labeled images found under {args.dir}. '
            'Expected <dir>/<Fruit>/<Stage>/<image>.jpg'
        )

    fruit_acc = float(accuracy_score(y_true_fruit, y_pred_fruit))
    stage_acc = float(accuracy_score(y_true_stage, y_pred_stage))
    stages = ['Unripe', 'Turning', 'Ripe', 'Overripe', 'Spoiled']
    cm = confusion_matrix(y_true_stage, y_pred_stage, labels=stages).tolist()

    print(f'\nEvaluated {total} unseen images ({len(failed)} failed).')
    print(f'Unseen Fruit Accuracy:    {fruit_acc * 100:.2f}%')
    print(f'Unseen Ripeness Accuracy: {stage_acc * 100:.2f}%')
    print('\nRipeness Classification Report:')
    print(classification_report(y_true_stage, y_pred_stage, labels=stages, zero_division=0))
    print('Ripeness Confusion Matrix (rows=actual, cols=predicted):')
    print(np.array(cm))
    print(
        '\nNote: Historical internal test split accuracy (100% fruit, 86.06% ripeness on 251 images) '
        'does not guarantee equivalent performance on phone-camera or unseen-source images.'
    )

    payload = {
        'unseen_dir': str(args.dir),
        'total_evaluated': total,
        'failed_count': len(failed),
        'fruit_accuracy': fruit_acc,
        'stage_accuracy': stage_acc,
        'stage_labels': stages,
        'stage_confusion_matrix': cm,
        'failed': failed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Saved unseen evaluation report to: {args.out}')


if __name__ == '__main__':
    main()
