# FruitLife AI — Phase 1 Project Inspection Report

**Workspace:** `C:\fruitlife_ai\FruitLifeAI`  
**Backup Created:** `C:\fruitlife_ai\FruitLifeAI\backups\phase1_initial` (preserving `db.sqlite3`, `config/`, `user/`, `admin_panel/`, `templates/`, `manage.py`, and `requirements.txt`; existing `backup_before_retraining/` was left untouched)

---

## 1. Current Project Structure

Observed top-level items inside `C:\fruitlife_ai\FruitLifeAI`:

- **Virtual environments:** `.venv/` (Python 3.11.9) and `venv/` (Python 3.11.9)
- **Django project & apps:**
  - `config/` (`settings.py`, `urls.py`, `wsgi.py`, `asgi.py`)
  - `user/` (`models.py`, `views.py`, `urls.py`, `forms.py`, `admin.py`, `migrations/0001_initial.py`)
  - `admin_panel/` (`views.py`, `urls.py`, `url.py`, `models.py`, `admin.py`, `migrations/`)
  - `manage.py`
- **Templates & static:**
  - `templates/` (`base.html`, `home.html`, `login.html`, `register.html`, `dashboard.html`, `scanner.html`, `history.html`, `includes/navbar.html`, `includes/footer.html`)
  - `static/` (`css/`, `js/`, `images/` — currently empty)
  - Stray root `scanner.html` (appears to be an older template draft referencing `static/js/camera.js` and `name="image"`)
- **AI / ML & Training:**
  - `ml_models/` (`fruitlife_model.keras`, `best_model.keras`, `labels.json`, `test_metrics.json`, `confusion_matrix.png`)
  - `training/` (`train.py`, `evaluate.py`)
  - `results/` (`evaluation_metrics.json`, `stage_confusion_matrix.png`, `train_manifest.csv`, `validation_manifest.csv`, `test_manifest.csv`)
  - `backup_before_retraining/` (`best_model.keras`, `fruitlife_model.keras`, `labels.json`)
  - Root evaluation/debug scripts: `check_model.py`, `check_test_dataset.py`, `detailed_evaluation.py`, `evaluate_model.py`, `test_prediction.py`
  - `detection/app.py` (standalone Streamlit prototype)
- **IoT:** `iot/server.py` (minimal FastAPI in-memory `/sensor` stub)
- **Data & Media:** `dataset/` (`raw_images/`, `train/`, `validation/`, `test/`, `yolo_fruits_temp/`, `documentation/`, `metadata/`, `scripts/`), `media/fruit_scans/` (3 uploaded test images)
- **Duplicate/nested folder:** `FruitLifeAI/FruitLifeAI/` containing a copy of `requirements.txt` and partial `dataset/` (`raw_images` with 670 files).
- **Database & Dependencies:** `db.sqlite3` (139,264 bytes), `requirements.txt` (113 bytes).

---

## 2. Existing Working Features

- **Django Core & Auth:** `manage.py check` passes with 0 issues. `user/` implements registration (`RegisterForm`), login (`UserLoginView`), logout (`UserLogoutView`), landing page (`home.html`), protected dashboard (`dashboard.html`), scanner UI (`scanner.html`) with file upload + `getUserMedia` camera capture, and scan upload validation (extension `.jpg/.jpeg/.png`, size <= 10 MB, PIL `Image.verify()`).
- **Database Persistence:** `FruitScan` model (`user_fruitscan`) stores uploaded images and links them to `auth_user`.
- **Trained MobileNetV2 Multi-Output Classifier:** `ml_models/fruitlife_model.keras` loads cleanly in TensorFlow 2.22.0 (`venv`) and outputs `fruit_output` (10 classes) and `stage_output` (5 classes). Verified on `media/fruit_scans/apple_ripe_01.jpg` -> `apple` (99.97%) and `Ripe` (96.03%).
- **Django Admin Registration:** `FruitScanAdmin` is registered in `user/admin.py`.

---

## 3. Existing Incomplete Features

- **Django AI Connection:** `user/views.py:scan` saves `FruitScan` with `fruit_name=''`, `ripeness='Pending'`, `freshness=''` and redirects to `history` without running inference. All 3 existing DB scan rows are `Pending`.
- **Unified Analysis & Results Page:** No unified scan results page, nutrition reference data, visible surface observation summary, shelf-life forecasting, or PDF/HTML scan report export exists.
- **Dashboard Analytics:** `templates/dashboard.html` shows static feature cards (several linking back to `user:scanner`) and no real database stats, charts, inventory summary, or reminders.
- **Admin Panel:** `admin_panel/urls.py` has `urlpatterns = []` (and a duplicate unused `admin_panel/url.py`); `admin_panel/views.py` returns hardcoded zeros (`total_users: 0`, `total_scans: 0`). Note that `templates/includes/navbar.html` references `{% url 'admin_panel:dashboard' %}`, which fails with `NoReverseMatch` if rendered.
- **Core Modules Not Yet Built:** No `core/services/` layer, no Ripeness Progression Tracker, no Fruit Doctor knowledge base, no Ask Me assistant, no Fruit Inventory CRUD, no Notifications/Reminders, and no search/filter/pagination/delete on Scan History.
- **IoT Module:** `iot/server.py` is a standalone 27-line FastAPI stub storing a single dict in memory — not integrated into Django, no DB persistence, no device/threshold models, no firmware/wiring docs.
- **YOLO Object Detection:** No trained YOLO weights exist (`ml_models/` has no `.pt` file), `dataset/yolo_fruits/` does not exist, and `dataset/yolo_fruits_temp/` is an incomplete extraction.
- **Static Assets & Template Inheritance:** `templates/home.html`, `dashboard.html`, `scanner.html`, `history.html`, `login.html`, `register.html` do not extend `templates/base.html`, and `static/css/style.css` & `static/js/main.js` referenced by `base.html` do not exist yet.
- **Tests:** `user/tests.py` and `admin_panel/tests.py` are empty (63 bytes each).

---

## 4. Existing AI Model Status

- **Model File:** `ml_models/fruitlife_model.keras` (13.6 MB) — Functional Keras model with layers:
  `input_layer_1` -> `sequential` (augmentation, inactive at inference) -> `true_divide` -> `subtract` (`mobilenet_v2.preprocess_input` baked into the model graph!) -> `mobilenetv2_1.00_224` -> `global_average_pooling2d` -> `dropout` -> `dense` (256, ReLU) -> `fruit_output` (10 softmax) & `stage_output` (5 softmax).
- **Labels (`ml_models/labels.json`):**
  - `fruit_names` (10): `["Dragon_Fruit", "Grape", "Kiwi", "Orange", "Strawberry", "apple", "banana", "custered apple", "mango", "pine apple"]`
  - `stage_names` (5): `["Unripe", "Turning", "Ripe", "Overripe", "Spoiled"]`
- **Historical Evaluation (`results/evaluation_metrics.json`):**
  - `fruit_accuracy`: 1.0 (100%) on `results/test_manifest.csv` (251 images)
  - `stage_accuracy`: 0.8605577689243028 (86.06%) on 251 test images
  - Note: High accuracy on the internal split does not guarantee equivalent accuracy on unseen phone-camera photos or external lighting/backgrounds.
- **Critical Preprocessing Finding:** Because `mobilenet_v2.preprocess_input` is already inside `fruitlife_model.keras`, inputs MUST be RGB float32 images in `[0, 255]` resized to `224x224` (matching `training/evaluate.py` and `test_prediction.py`). Calling `preprocess_input` externally (as `detection/app.py` line 108 does) causes double preprocessing and wrong predictions (`apple_ripe_01.jpg` misclassified as `Kiwi / Overripe`).

---

## 5. Dataset Status

- **`dataset/raw_images/`:** 1,614 files across 10 fruit folders (`apple`, `banana`, `custered apple`, `Dragon_Fruit`, `Grape`, `Kiwi`, `mango`, `Orange`, `pine apple`, `Strawberry`), each containing 5 stage folders (`Overripe`, `Ripe`, `Spoiled`, `Turning`, `Unripe`).
- **Manifest splits (`results/`):** `train_manifest.csv` (1,058 rows), `validation_manifest.csv` (203 rows), `test_manifest.csv` (251 rows) -> 1,512 split images total.
- **`dataset/train/`, `dataset/validation/`, `dataset/test/`:** Pre-split directories (835 train, 244 val, 241 test). Note `dataset/test/Apple/` contains a `transform/` folder (mapped to `Turning` in `evaluate_model.py`).
- **YOLO Dataset (`dataset/yolo_fruits/`):** **Not present.** Only `dataset/yolo_fruits_temp/dataset_fruits_detection-main/` exists, and it is **incomplete/invalid**: `train/images` has 268 files, `train/labels` is missing, `valid/` is missing, and `test/` has 457 images + 457 labels (`data.yaml` lists 6 classes: Apple, Banana, Grape, Orange, Pineapple, Watermelon). Per project rules, YOLO training will remain **pending** until a valid complete dataset is placed in `dataset/yolo_fruits/`.

---

## 6. Missing Dependencies

- `requirements.txt` only lists 11 ML/FastAPI/Streamlit packages and is **missing `Django`** (5.2.20 is installed in both `.venv` and `venv`), `ultralytics`, `torch`, `torchvision`, etc.
- Comparing virtual environments:
  - `.venv` has Django 5.2.20 + TensorFlow 2.20.0 + Keras 3.15.1, **no `ultralytics`/`torch`**.
  - `venv` has Django 5.2.20 + TensorFlow 2.22.0 + Keras 3.16.0 + `ultralytics 8.4.236` + `torch 2.15.0` + `opencv-python` + `pillow` + `pandas` + `scikit-learn` + `matplotlib`.
- No dedicated PDF library (like `reportlab` or `fpdf2`) is installed in `venv`, though `matplotlib` (`PdfPages`) and `Pillow` (`save(..., "PDF")`) are already installed and work offline.

---

## 7. Database Status

- Engine: SQLite3 (`db.sqlite3`, 139,264 bytes).
- Migrations applied: Django built-ins + `user.0001_initial`; `admin_panel` has no migrations.
- Existing records preserved:
  - `auth_user`: 1 user (`id=1`, `username='pothula_gayatri'`, `email='gayatri@gmail.com'`, `is_staff=0`, `is_superuser=0`).
  - `user_fruitscan`: 3 records (all belonging to user `id=1`, `fruit_name=''`, `ripeness='Pending'`, `freshness=''`, images in `media/fruit_scans/`).

---

## 8. Potential Compatibility Problems

1. **Double preprocessing bug** in `detection/app.py` (must NOT be repeated in Django inference service).
2. **Label spelling normalization:** `labels.json` uses `"custered apple"`, `"pine apple"`, `"Dragon_Fruit"`, lowercase `"apple"`, `"banana"`, `"mango"`. UI display names and nutrition/knowledge-base lookups must map these exact raw labels cleanly to display names (`Custard Apple`, `Pineapple`, `Dragon Fruit`, etc.).
3. **Hardcoded insecure `SECRET_KEY`** (`'replace-this-with-a-new-secret-key'`) and `DEBUG = True` in `config/settings.py`.
4. **Navbar `NoReverseMatch`:** `templates/includes/navbar.html` links to `admin_panel:dashboard`, which is not registered in `admin_panel/urls.py`.
5. **Template inconsistency & missing static files:** `base.html` references `static/css/style.css` and `static/js/main.js` which do not exist, while current page templates duplicate inline CSS/HTML instead of extending `base.html`.
6. **Two virtual environments (`.venv` and `venv`) & duplicate nested `FruitLifeAI/FruitLifeAI/`:** `venv` is the complete environment containing Django, TensorFlow, and Ultralytics; we should use `venv` consistently and update root `requirements.txt`.
7. **Windows/Sandbox environment config paths:** TensorFlow (`KERAS_HOME`) and Ultralytics (`YOLO_CONFIG_DIR`) default to user profile directories; our service should handle environment/cache gracefully without breaking when run normally or in restricted environments.
8. **Django `timezone` / `USE_TZ = True`:** `settings.py` uses `TIME_ZONE = 'Asia/Kolkata'` and `USE_TZ = True`; all datetime queries and reminders should use `django.utils.timezone`.

---

## 9. Recommended Implementation Order

1. **Phase 1 (Done):** Project inspection, backup (`backups/phase1_initial/`), and inspection report.
2. **Phase 2 — Backend Stabilization & Database Design:** Secure `config/settings.py` (env var support for `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, `FILE_UPLOAD_MAX_MEMORY_SIZE`), fix `admin_panel/urls.py`, clean up `requirements.txt`, add `core/` package structure, extend models (`UserProfile`, `FruitScan` fields, `FruitInventory`, `RipenessHistory`, `Notification`, `IoTDevice`, `IoTReading`), create and test migrations while preserving existing records.
3. **Phase 3 — AI/ML Services & YOLO Validator:** Build `core/services/classifier.py` (cached singleton MobileNetV2 inference with exact `[0,255]` RGB preprocessing + label mapping + unseen-image evaluation tool), `core/services/surface_analyzer.py` (honest OpenCV/PIL color & blemish surface metrics), `core/services/yolo_detector.py` + `training/validate_yolo_dataset.py` + `training/train_yolo.py` (gracefully reporting YOLO pending until valid dataset/weights exist).
4. **Phase 4 — Unified Scanner & Results Pipeline:** Build `core/services/fruit_knowledge.py`, `core/services/shelf_life.py`, `core/services/scan_pipeline.py`; upgrade `scanner.html` (camera front/rear switch, preview, retake, remove, fallback upload, loading state) and create unified scan result detail page.
5. **Phase 5 — User Features & Reports:** Upgrade Landing page, User Dashboard (real DB stats + Chart.js), Scan History (search, filter, pagination, delete confirmation), Inventory CRUD + status updates, Ripeness Progression Tracker (real timeline + chart), Fruit Doctor page, Floating Ask Me Assistant (context-aware local KB), Notifications/Reminders + optional Windows Task Scheduler management command, and PDF/HTML Scan Report generator (`matplotlib` / `Pillow` PDF).
6. **Phase 6 — Admin Module:** Separate staff-only `admin_panel/` views (dashboard with real DB metrics & charts, user management, scan management, dataset & model evaluation metrics page, system health, IoT device status).
7. **Phase 7 — Optional IoT Integration:** Django API endpoint (`/iot/api/readings/`), IoT dashboard, threshold alerts, ESP8266/ESP32 Arduino firmware (`iot/esp_dht22_client.ino`), wiring guide, example JSON payload, and honest `"IoT device not connected."` state when no live readings exist.
8. **Phase 8 — UI/UX Polish & Testing:** Shared `base.html`, `static/css/style.css`, `static/js/main.js`, responsive layout, Django + AI + YOLO validator + UI tests, `manage.py check`, `makemigrations --check`.
9. **Phase 9 — Final Documentation:** Complete `README.md` and guides covering installation, architecture, database, AI/ML methodology, evaluation, YOLO training, IoT setup, user/admin manuals, and known limitations.
