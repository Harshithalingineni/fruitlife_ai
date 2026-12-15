"""Evaluate the trained FruitLife AI MobileNetV2 model on results/test_manifest.csv.

Generates:
- results/evaluation_metrics.json
- results/stage_confusion_matrix.png
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
import django  # noqa: E402
django.setup()

from core.services.classifier import _load_model_and_labels, preprocess_for_mobilenet  # noqa: E402


def evaluate_test_split():
    """Run batch evaluation on results/test_manifest.csv and export metrics + confusion matrix."""
    result_dir = BASE_DIR / 'results'
    result_dir.mkdir(parents=True, exist_ok=True)
    test_manifest = result_dir / 'test_manifest.csv'
    if not test_manifest.is_file():
        raise FileNotFoundError(f'Test manifest not found: {test_manifest}')

    df = pd.read_csv(test_manifest)
    if df.empty:
        raise ValueError('test_manifest.csv is empty.')

    model, labels = _load_model_and_labels()
    fruit_names = labels['fruit_names']
    stage_names = labels['stage_names']

    batches = np.concatenate(
        [preprocess_for_mobilenet(p) for p in df['path'].tolist()],
        axis=0,
    )
    preds = model.predict(batches, verbose=0, batch_size=32)
    if isinstance(preds, dict):
        fruit_probs = preds['fruit_output']
        stage_probs = preds['stage_output']
    else:
        fruit_probs = preds[0]
        stage_probs = preds[1]

    y_pred_fruit_idx = np.argmax(fruit_probs, axis=1)
    y_pred_stage_idx = np.argmax(stage_probs, axis=1)

    y_true_fruit = df['fruit'].tolist()
    y_true_stage = df['stage'].tolist()
    y_pred_fruit = [fruit_names[int(i)] for i in y_pred_fruit_idx]
    y_pred_stage = [stage_names[int(i)] for i in y_pred_stage_idx]

    fruit_acc = float(accuracy_score(y_true_fruit, y_pred_fruit))
    stage_acc = float(accuracy_score(y_true_stage, y_pred_stage))

    print(f'Evaluated {len(df)} test images.')
    print(f'Fruit Accuracy: {fruit_acc * 100:.2f}%')
    print(f'Stage Accuracy: {stage_acc * 100:.2f}%\n')
    print('Fruit Classification Report:')
    print(classification_report(y_true_fruit, y_pred_fruit, labels=fruit_names, zero_division=0))
    print('Ripeness Stage Classification Report:')
    stage_report = classification_report(
        y_true_stage,
        y_pred_stage,
        labels=stage_names,
        output_dict=True,
        zero_division=0,
    )
    print(classification_report(y_true_stage, y_pred_stage, labels=stage_names, zero_division=0))

    metrics_payload = {
        'fruit_accuracy': fruit_acc,
        'stage_accuracy': stage_acc,
        'total_test_images': int(len(df)),
        'fruit_classes': fruit_names,
        'stage_classes': stage_names,
        'stage_classification_report': stage_report,
    }
    metrics_path = result_dir / 'evaluation_metrics.json'
    metrics_path.write_text(json.dumps(metrics_payload, indent=4), encoding='utf-8')
    print(f'Saved evaluation metrics to: {metrics_path}')

    cm = confusion_matrix(y_true_stage, y_pred_stage, labels=stage_names)
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    im = ax.imshow(cm, interpolation='nearest', cmap='YlGn')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(stage_names)),
        yticks=np.arange(len(stage_names)),
        xticklabels=stage_names,
        yticklabels=stage_names,
        xlabel='Predicted Ripeness Stage',
        ylabel='Actual Ripeness Stage',
        title=f'Ripeness Stage Confusion Matrix (Test n={len(df)}, Acc={stage_acc * 100:.2f}%)',
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right', rotation_mode='anchor')

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), 'd'),
                ha='center',
                va='center',
                color='white' if cm[i, j] > thresh else '#1b4332',
                fontsize=11,
                fontweight='bold',
            )

    fig.tight_layout()
    cm_path = result_dir / 'stage_confusion_matrix.png'
    fig.savefig(cm_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved confusion matrix to: {cm_path}')


if __name__ == '__main__':
    evaluate_test_split()
