# Project Architecture & Database Documentation

## 1. Architecture Overview

FruitLife AI separates web routing, reusable AI/domain services, and static/template layers cleanly:

- `config/` — Django project settings, root URL routing (`config/urls.py`), WSGI/ASGI entrypoints.
- `core/`
  - `core/knowledge/fruit_data.py` — Documented USDA-aligned reference nutrition (per 100 g), shelf-life baselines, and Fruit Doctor KB.
  - `core/services/classifier.py` — Thread-safe singleton MobileNetV2 Keras model loader and predictor.
  - `core/services/surface_analyzer.py` — OpenCV/NumPy visible color & sharpness analyzer.
  - `core/services/yolo_detector.py` — Optional YOLOv8 detector (gracefully pending when `ml_models/yolo_fruit.pt` is absent).
  - `core/services/shelf_life.py` — Approximate shelf-life forecaster incorporating storage mode, surface metrics, and live IoT readings.
  - `core/services/scan_pipeline.py` — Atomic unified one-image analysis orchestrator.
  - `core/services/fruit_doctor.py` & `core/services/assistant.py` — Controlled offline guidance & context-aware Ask Me chatbot.
  - `core/services/report_generator.py` — Matplotlib PdfPages A4 report generator.
  - `core/services/reminders.py` — Inventory storage reminder generator.
  - `core/utils/image_utils.py` — Strict upload validation, EXIF orientation correction, and label normalization.
- `user/` — User models, forms, views, URLs, context processor, and management commands.
- `admin_panel/` — Logically separate staff-only views and URLs (`staff_required` returning 403 for ordinary users).
- `templates/` & `static/` — Bootstrap 5 UI with shared `base.html`, `admin/admin_base.html`, Chart.js visualizations, and `static/js/main.js`.
- `training/` — MobileNetV2 training/evaluation (`train.py`, `evaluate.py`, `evaluate_unseen.py`) and YOLO validation/training (`validate_yolo_dataset.py`, `train_yolo.py`).
- `iot/` — ESP8266/ESP32 firmware (`esp_dht22_client.ino`) and legacy FastAPI stub (`server.py`).

---

## 2. Database Schema (`user/models.py`)

| Model | Purpose | Key Fields & Relationships |
|---|---|---|
| `UserProfile` | User preferences | `OneToOne(User)`, `preferred_storage`, `location_city`, `browser_notifications_enabled` |
| `FruitInventory` | Owned fruit batches | `FK(User)`, `fruit_name`, `quantity`, `unit`, `purchase_date`, `storage_condition`, `status`, `estimated_consume_by` |
| `FruitScan` | Unified scan summary | `FK(User)`, `FK(FruitInventory, null)`, `fruit_image`, `fruit_name`, `ripeness`, `freshness`, `fruit_confidence`, `ripeness_confidence`, `estimated_shelf_life_days`, `yolo_detected` |
| `ScanPredictionDetail` | Detailed JSON & YOLO outputs | `OneToOne(FruitScan)`, `fruit_probabilities`, `stage_probabilities`, `yolo_detections`, `surface_observations`, `nutrition_reference`, `shelf_life_details`, `annotated_image` |
| `RipenessHistory` | Time-series ripeness log | `FK(User)`, `FK(FruitInventory, null)`, `OneToOne(FruitScan, null)`, `fruit_name`, `ripeness`, `ripeness_score` (1–5), `observed_at` |
| `Notification` | DB alerts & reminders | `FK(User)`, `category`, `title`, `message`, `FK(FruitScan, null)`, `FK(FruitInventory, null)`, `is_read` |
| `IoTDevice` | Registered ESP8266/ESP32 sensor | `FK(User, null)`, `device_id` (unique), `api_token`, `temp_min/max`, `humidity_min/max`, `is_active`, `last_seen_at` |
| `IoTReading` | Sensor readings | `FK(IoTDevice)`, `temperature`, `humidity`, `alert_triggered`, `alert_message`, `recorded_at` |

All user-facing queries filter strictly by `user=request.user` to guarantee complete tenant data isolation.
