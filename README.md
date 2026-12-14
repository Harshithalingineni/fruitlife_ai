# FruitLife AI — Visual Ripeness Progression and Freshness Forecasting

**Tagline:** See the Fruit. Understand Its Life.  
**Main Heading:** Discover the Intelligence Behind Every Fruit.

FruitLife AI is an open-source, Django-powered web application and deep learning platform designed as a final-year B.Tech Artificial Intelligence & Machine Learning project. From a single uploaded or camera-captured fruit photograph, FruitLife AI runs fruit identification, ripeness classification, pixel-level visible surface analysis, reference nutrition lookup, and approximate shelf-life forecasting.

---

## Key Features

- **Unified Fruit Scanner (One Image -> Complete Analysis):** Upload an image or capture via device camera (`navigator.mediaDevices.getUserMedia` with front/rear switching, preview, retake, remove, and upload fallback).
- **MobileNetV2 Dual-Head Classification:** Predicts 10 fruit classes (`Apple`, `Banana`, `Custard Apple`, `Dragon Fruit`, `Grape`, `Kiwi`, `Mango`, `Orange`, `Pineapple`, `Strawberry`) and 5 ripeness stages (`Unripe`, `Turning`, `Ripe`, `Overripe`, `Spoiled`).
- **YOLOv8 Fruit Object Detection (Pending Dataset):** Dataset validator (`training/validate_yolo_dataset.py`), trainer (`training/train_yolo.py`), and automatic bounding-box overlay when `ml_models/yolo_fruit.pt` is generated from a complete dataset.
- **Visible Surface Condition Inspection:** OpenCV/NumPy color and sharpness cues with explicit transparency that photographs cannot assess internal rot, smell, taste, or food safety.
- **Reference Nutrition & Shelf-Life Forecasting:** Documented USDA reference nutrition per 100 g plus approximate shelf-life range factoring in fruit type, ripeness, storage condition, surface observations, and optional IoT readings.
- **Ripeness Progression Tracker:** Visualizes observed ripeness changes over real saved scans in Chart.js.
- **Fruit Inventory & Reminders:** Batch CRUD, linked scans, status tracking, DB notifications, optional browser notifications, and Windows Task Scheduler reminder command (`python manage.py check_storage_reminders`).
- **Fruit Doctor & Floating Ask Me Assistant:** Controlled offline knowledge base (zero paid APIs).
- **Downloadable PDF Reports:** A4 report per scan rendered with Matplotlib & Pillow.
- **Separate Admin Console (`/admin-panel/`):** Staff-only analytics, user management, scan management, model evaluation metrics, and IoT overview.
- **Optional ESP8266 / ESP32 + DHT22 IoT Integration:** Authenticated JSON ingestion endpoint (`/iot/api/readings/`), live/historical charts, and threshold alerts.

---

## Quick Start (Windows)

```powershell
cd C:\fruitlife_ai\FruitLifeAI
.\venv\Scripts\Activate.ps1
python manage.py check
python manage.py migrate
python manage.py runserver
```

Open in browser: `http://127.0.0.1:8000/`

### Create an Admin Account (Optional)

```powershell
python manage.py createsuperuser
```

Then sign in and visit `http://127.0.0.1:8000/admin-panel/`.

---

## Documentation Index

- [Project Inspection Report](docs/PROJECT_INSPECTION_REPORT.md)
- [Installation, User Manual & Admin Manual](docs/INSTALLATION_AND_USAGE.md)
- [Project Architecture & Database Schema](docs/ARCHITECTURE_AND_DATABASE.md)
- [AI/ML Methodology, Evaluation & Limitations](docs/AI_METHODOLOGY_AND_EVALUATION.md)
- [YOLOv8 Training Guide](docs/YOLO_TRAINING_GUIDE.md)
- [IoT Setup & Firmware Guide](docs/IOT_SETUP_GUIDE.md)
