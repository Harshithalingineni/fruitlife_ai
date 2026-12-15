# AI/ML Methodology, Evaluation Report & Known Limitations

## 1. MobileNetV2 Dual-Head Classification Model

- **Model File:** `ml_models/fruitlife_model.keras`
- **Labels File:** `ml_models/labels.json`
- **Backbone & Architecture:** `MobileNetV2` (`include_top=False`, `input_shape=(224, 224, 3)`) trained with two stages (frozen head training followed by fine-tuning the top 35 non-BatchNorm MobileNetV2 layers), train-only natural background compositing for studio cutouts plus phone-camera augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`, `RandomBrightness`, `RandomContrast`), `GlobalAveragePooling2D(name='global_average_pooling2d')`, and separate `fruit_branch` (`Dense(192, relu)`) / `stage_branch` (`Dense(256, relu)`) heads.
- **Dual Softmax Heads:**
  1. `fruit_output`: 9 classes (`Dragon Fruit`, `Grape`, `Orange`, `Strawberry`, `Apple`, `Banana`, `Custard Apple`, `Mango`, `Pineapple`)
  2. `stage_output`: 5 classes (`Unripe`, `Turning`, `Ripe`, `Overripe`, `Spoiled`)
- **Critical Preprocessing Alignment:** Inspection of `training/train.py` and the serialized Keras layer graph confirmed that `mobilenet_v2.preprocess_input` (`true_divide` and `subtract`) is embedded **inside** `fruitlife_model.keras`. Therefore, `core/services/classifier.py` converts uploaded images to EXIF-corrected RGB, resizes to `224 x 224`, and supplies `float32` pixel values in `[0, 255]` — matching `training/evaluate.py` and avoiding double-preprocessing.

## 2. Evaluation Results

From `results/evaluation_metrics.json` (run on the 276-image 20% internal test split in `results/test_manifest.csv`, using a 60% train / 20% validation / 20% test split after removing Kiwi and deduplicating exact MD5 duplicates):
- **Fruit Classification Accuracy:** `99.64%` (`0.996377`)
- **Ripeness Stage Classification Accuracy:** `88.04%` (`0.880435`)
- **Dataset Split Manifests (`results/`):** 827 train / 276 validation / 276 test unique images (1,379 unique images total; expanded to 2,481 train-only views via background compositing with zero validation/test leakage).

## 3. Evaluating Genuinely Unseen Images

To measure real-world generalization on new phone-camera photos outside the dataset splits:

```powershell
python training/evaluate_unseen.py --dir path\to\unseen_images
```

Organize `unseen_images` as `<FruitName>/<RipenessStage>/<image>.jpg` (`Transform` is automatically mapped to `Turning`). Results are saved to `results/unseen_evaluation.json`.

## 4. Known Limitations

1. **Generalization Gap:** High accuracy on the 276-image internal test split does **not** guarantee equivalent accuracy on phone-camera photos with cluttered backgrounds, multiple fruits, flash glare, shadows, or unseen fruit varieties.
2. **Surface-Only Computer Vision:** Camera photographs cannot detect internal rot, internal bruising, aroma, taste, or microbiological food safety.
3. **Reference Nutrition & Approximate Shelf Life:** Nutrition figures are standard USDA reference values per 100 g (not measured from the photograph). Shelf-life ranges are estimates, not exact expiry dates.
4. **YOLOv8 Pending:** Object detection bounding boxes remain inactive until a complete valid dataset is provided in `dataset/yolo_fruits/` and trained.
