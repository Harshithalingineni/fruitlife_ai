# YOLOv8 Fruit Object Detection Training Guide

## Current Status: **Pending Complete Dataset**

The partial archive previously extracted to `dataset/yolo_fruits_temp/dataset_fruits_detection-main/` is **incomplete** (missing `train/labels/` and `valid/`). Per project integrity rules, YOLO was **not** trained on incomplete data.

---

## Expected Dataset Layout

Download the complete **Fruit Detection Dataset (Lakshay Tyagi)** from Kaggle (`https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection`) and extract it to:

```text
dataset/yolo_fruits/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Expected 6 classes in `data.yaml`: `Apple`, `Banana`, `Grape`, `Orange`, `Pineapple`, `Watermelon`.

---

## Step 1: Download & Extract the Complete Archive

Download the complete **Fruit Detection Dataset (Lakshay Tyagi)** from Kaggle (`https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection`).

Then extract and validate it automatically using:

```powershell
cd C:\fruitlife_ai\FruitLifeAI
.\venv\Scripts\Activate.ps1
python -m training.setup_yolo_dataset --zip C:\path\to\downloaded_archive.zip
```

*(Or if you have Kaggle API credentials configured in `%USERPROFILE%\.kaggle\kaggle.json` and `kaggle` installed: `python -m training.setup_yolo_dataset --download`)*

---

## Step 2: Validate the Dataset

```powershell
python -m training.validate_yolo_dataset
```

This checks `data.yaml` paths (`train`, `val`, `test`), class IDs, normalized YOLO bounding-box coordinates (`0..1`), 1-to-1 image/label pairing across `train`, `valid`, and `test`, and verifies every image opens cleanly.

---

## Step 3: Train & Evaluate YOLOv8

```powershell
python -m training.train_yolo --epochs 30 --imgsz 640 --batch 16
```

`train_yolo.py` automatically runs validation first and aborts if any dataset errors exist. When training succeeds:
- Best weights are saved to `ml_models/yolo_fruit.pt`.
- Test split metrics (`mAP50`, `mAP50_95`, `precision`, `recall`) are saved to `results/yolo/yolo_metrics.json`.
- Sample test predictions are saved under `results/yolo/sample_predictions/`.
- The Django Unified Fruit Scanner automatically activates YOLOv8 bounding boxes on future scans!

*Note: YOLOv8 detects and locates supported fruit classes using bounding boxes; ripeness classification continues to come from the MobileNetV2 classifier.*
