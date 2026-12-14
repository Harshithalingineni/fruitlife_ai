# Installation Guide, User Manual & Admin Manual

## 1. Installation & Setup (Windows)

1. Open PowerShell in `C:\fruitlife_ai\FruitLifeAI`.
2. Activate the project virtual environment (`venv` includes Django, TensorFlow, OpenCV, Matplotlib, and Ultralytics):
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
3. Verify/install dependencies if setting up on a fresh machine:
   ```powershell
   pip install -r requirements.txt
   ```
4. Apply database migrations (preserves existing data):
   ```powershell
   python manage.py migrate
   ```
5. Run system checks and automated tests:
   ```powershell
   python manage.py check
   python manage.py test user admin_panel
   ```
6. Start the development server:
   ```powershell
   python manage.py runserver
   ```

### Optional Environment Variables

- `DJANGO_SECRET_KEY`: Set a strong secret key in production (otherwise a local `.secret_key` file is auto-generated for development).
- `DJANGO_DEBUG`: `True` (default) or `False` for production.
- `DJANGO_ALLOWED_HOSTS`: Comma-separated hostnames (default: `127.0.0.1,localhost,testserver`).

### Optional Windows Task Scheduler Reminders

To run periodic inventory storage reminder checks in the background:

```powershell
C:\fruitlife_ai\FruitLifeAI\venv\Scripts\python.exe C:\fruitlife_ai\FruitLifeAI\manage.py check_storage_reminders
```

---

## 2. User Manual

1. **Register / Login:** Create an account at `/register/` or sign in at `/login/`.
2. **Dashboard (`/dashboard/`):** View your real scan totals, ripeness chart, active inventory summary, upcoming reminders, and IoT sensor status.
3. **Unified Fruit Scanner (`/scanner/`):**
   - Choose a storage condition (`Room Temperature`, `Cool & Dry`, `Refrigerated`, or `Paper Bag`).
   - Optionally select an existing Inventory Batch and add notes.
   - Upload a `.jpg`, `.jpeg`, `.png`, or `.webp` image (<= 10 MB) **or** click **Start Camera** to capture a photo (switch front/rear camera, preview, retake, or remove).
   - Click **Run Unified AI Analysis** to go directly to the Unified Results Page.
4. **Unified Results (`/scans/<id>/`):** Review Fruit Identification, Ripeness Analysis, Visible Surface Metrics, Reference Nutrition per 100 g, Approximate Shelf-Life Forecast, Recommended Actions, and **Download PDF Report**.
5. **Scan History (`/history/`):** Search by keyword, filter by fruit or ripeness stage, paginate, export PDF, or delete scans.
6. **Ripeness Tracker (`/tracker/`):** Filter by fruit or inventory batch to view observed stage transitions across multiple scans.
7. **Fruit Inventory (`/inventory/`):** Add batches, update statuses (`Active`, `Check Soon`, `Consumed`, `Discarded`), and track estimated remaining days.
8. **Fruit Doctor (`/fruit-doctor/`) & Floating Ask Me Widget:** Ask questions about browning, storage, slowing ripening, or reference nutrition.
9. **Notifications (`/notifications/`):** View alerts, click **Run Reminder Check Now**, or enable optional browser notifications.

---

## 3. Admin Manual

Staff users (`is_staff=True`) can access `/admin-panel/`:

- **Overview (`/admin-panel/`):** Total users, total scans, fruit/ripeness charts, system health, and recent scans.
- **Users (`/admin-panel/users/`):** Search accounts and activate/deactivate non-self users.
- **Scans (`/admin-panel/scans/`):** Search/filter all scans and remove invalid records.
- **Models & Evaluation (`/admin-panel/models/`):** View dataset split counts, Keras test metrics, confusion matrix PNG, and YOLOv8 readiness status.
- **IoT Overview (`/admin-panel/iot/`):** Inspect registered ESP8266/ESP32 devices and latest readings.
