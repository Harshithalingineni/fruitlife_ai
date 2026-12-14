import io
import json
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from PIL import Image

from core.services.classifier import ClassifierError, predict_fruit_and_ripeness
from core.services.reminders import generate_inventory_reminders
from core.services.unknown_detector import check_supported_fruit
from core.services.yolo_detector import detect_fruits_yolo
from core.utils.image_utils import ImageValidationError, validate_uploaded_image
from training.validate_yolo_dataset import validate_yolo_dataset
from user.models import (
    FruitInventory,
    FruitScan,
    IoTDevice,
    IoTReading,
    Notification,
    RipenessHistory,
)


def make_test_image_bytes(color=(200, 40, 40), size=(240, 240), fmt='JPEG'):
    img = Image.new('RGB', size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class FruitLifeUserFlowTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.mkdtemp(prefix='fruitlife_test_media_')
        self.override = override_settings(MEDIA_ROOT=self.temp_media)
        self.override.enable()

        self.user_a = User.objects.create_user(
            username='alice',
            email='alice@example.com',
            password='StrongPass!123',
        )
        self.user_b = User.objects.create_user(
            username='bob',
            email='bob@example.com',
            password='StrongPass!123',
        )

    def tearDown(self):
        self.override.disable()
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_landing_and_auth_protection(self):
        resp = self.client.get(reverse('user:home'))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'Discover the Intelligence Behind')

        # Protected views redirect anonymous users to login
        for url_name in ('user:dashboard', 'user:scanner', 'user:history', 'user:inventory_list', 'user:tracker'):
            r = self.client.get(reverse(url_name))
            self.assertEqual(r.status_code, 302)
            self.assertIn('/login/', r.url)

    def test_guest_scanner_access_and_prediction(self):
        get_resp = self.client.get(reverse('user:guest_scanner'))
        self.assertEqual(get_resp.status_code, 200)
        self.assertContains(get_resp, 'Guest AI Fruit Scanner')

        sample_path = Path(settings.BASE_DIR) / 'media' / 'fruit_scans' / 'apple_ripe_01.jpg'
        img_bytes = sample_path.read_bytes() if sample_path.is_file() else make_test_image_bytes()
        upload = SimpleUploadedFile('guest_apple.jpg', img_bytes, content_type='image/jpeg')

        post_resp = self.client.post(reverse('user:guest_scanner'), {
            'fruit_image': upload,
            'storage_condition': 'room_temp',
        })
        self.assertEqual(post_resp.status_code, 200)
        self.assertContains(post_resp, 'Guest Analysis Results')
        self.assertContains(post_resp, 'Apple')
        self.assertEqual(FruitScan.objects.count(), 0)

    def test_registration_login_logout(self):
        resp = self.client.post(reverse('user:register'), {
            'username': 'charlie_ai',
            'first_name': 'Charlie',
            'last_name': 'Test',
            'email': 'charlie@example.com',
            'password1': 'ComplexPass!987',
            'password2': 'ComplexPass!987',
        })
        self.assertRedirects(resp, reverse('user:dashboard'))
        self.assertTrue(User.objects.filter(username='charlie_ai').exists())

        logout_resp = self.client.post(reverse('user:logout'))
        self.assertRedirects(logout_resp, reverse('user:home'))

        login_resp = self.client.post(reverse('user:login'), {
            'username': 'charlie_ai',
            'password': 'ComplexPass!987',
        })
        self.assertRedirects(login_resp, reverse('user:dashboard'))

    def test_upload_validation_rejects_bad_files(self):
        self.client.force_login(self.user_a)

        # Invalid extension
        bad_ext = SimpleUploadedFile('notes.txt', b'not an image', content_type='text/plain')
        r1 = self.client.post(reverse('user:scan'), {'fruit_image': bad_ext})
        self.assertRedirects(r1, reverse('user:scanner'))
        self.assertEqual(FruitScan.objects.count(), 0)

        # Spoofed extension with corrupt bytes
        corrupt_jpg = SimpleUploadedFile('fake.jpg', b'not-real-jpeg-bytes', content_type='image/jpeg')
        r2 = self.client.post(reverse('user:scan'), {'fruit_image': corrupt_jpg})
        self.assertRedirects(r2, reverse('user:scanner'))
        self.assertEqual(FruitScan.objects.count(), 0)

        with self.assertRaises(ImageValidationError):
            validate_uploaded_image(corrupt_jpg)

    def test_unified_scan_pipeline_pdf_history_tracker_and_isolation(self):
        self.client.force_login(self.user_a)

        # Create an inventory batch first
        inv = FruitInventory.objects.create(
            user=self.user_a,
            fruit_name='Apple',
            quantity=4,
            unit='pieces',
            storage_condition='refrigerated',
        )

        sample_path = Path(settings.BASE_DIR) / 'media' / 'fruit_scans' / 'apple_ripe_01.jpg'
        if sample_path.is_file():
            img_bytes = sample_path.read_bytes()
        else:
            img_bytes = make_test_image_bytes()

        upload = SimpleUploadedFile('apple_test.jpg', img_bytes, content_type='image/jpeg')
        resp = self.client.post(reverse('user:scan'), {
            'fruit_image': upload,
            'storage_condition': 'refrigerated',
            'inventory_item_id': inv.id,
            'notes': 'Day 1 check',
        })

        scan = FruitScan.objects.get(user=self.user_a)
        self.assertRedirects(resp, reverse('user:scan_detail', args=[scan.id]))
        self.assertEqual(scan.fruit_name, 'Apple')
        self.assertIn(scan.ripeness, ('Unripe', 'Turning', 'Ripe', 'Overripe', 'Spoiled'))
        self.assertIsNotNone(scan.fruit_confidence)
        self.assertTrue(hasattr(scan, 'detail'))
        self.assertTrue(RipenessHistory.objects.filter(scan=scan).exists())

        # Scan detail renders all sections A-F
        detail_resp = self.client.get(reverse('user:scan_detail', args=[scan.id]))
        self.assertEqual(detail_resp.status_code, 200)
        self.assertContains(detail_resp, 'A. Fruit Identification')
        self.assertContains(detail_resp, 'D. Reference Nutrition')

        # PDF report downloads valid PDF bytes
        pdf_resp = self.client.get(reverse('user:scan_report_pdf', args=[scan.id]))
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp['Content-Type'], 'application/pdf')
        self.assertTrue(pdf_resp.content.startswith(b'%PDF'))

        # History & Tracker
        hist_resp = self.client.get(reverse('user:history'), {'q': 'Apple'})
        self.assertEqual(hist_resp.status_code, 200)
        self.assertContains(hist_resp, 'Apple')

        tracker_resp = self.client.get(reverse('user:tracker'), {'inventory': inv.id})
        self.assertEqual(tracker_resp.status_code, 200)
        self.assertContains(tracker_resp, 'Observed Ripeness Stage Progression')

        # User B isolation: cannot view, export PDF, or delete User A's scan
        self.client.force_login(self.user_b)
        self.assertEqual(self.client.get(reverse('user:scan_detail', args=[scan.id])).status_code, 404)
        self.assertEqual(self.client.get(reverse('user:scan_report_pdf', args=[scan.id])).status_code, 404)
        self.assertEqual(self.client.post(reverse('user:scan_delete', args=[scan.id])).status_code, 404)

        # User A can delete own scan
        self.client.force_login(self.user_a)
        del_resp = self.client.post(reverse('user:scan_delete', args=[scan.id]))
        self.assertRedirects(del_resp, reverse('user:history'))
        self.assertFalse(FruitScan.objects.filter(id=scan.id).exists())

    def test_inventory_crud_and_reminders(self):
        self.client.force_login(self.user_a)
        due_date = (timezone.localdate() + timedelta(days=1)).isoformat()

        r = self.client.post(reverse('user:inventory_create'), {
            'fruit_name': 'Banana',
            'quantity': '6',
            'unit': 'pieces',
            'purchase_date': timezone.localdate().isoformat(),
            'storage_condition': 'room_temp',
            'status': 'Active',
            'estimated_consume_by': due_date,
            'notes': 'Counter bunch',
        })
        self.assertRedirects(r, reverse('user:inventory_list'))
        item = FruitInventory.objects.get(user=self.user_a)

        # Reminder generator creates 1 notification and avoids duplicates
        created1 = generate_inventory_reminders(user=self.user_a)
        created2 = generate_inventory_reminders(user=self.user_a)
        self.assertEqual(created1, 1)
        self.assertEqual(created2, 0)
        self.assertEqual(Notification.objects.filter(user=self.user_a).count(), 1)

        # Status update & delete
        self.client.post(reverse('user:inventory_status', args=[item.id]), {'status': 'Consumed'})
        item.refresh_from_db()
        self.assertEqual(item.status, 'Consumed')

        self.client.post(reverse('user:inventory_delete', args=[item.id]))
        self.assertFalse(FruitInventory.objects.filter(id=item.id).exists())

    def test_fruit_doctor_and_ask_me_assistant(self):
        self.client.force_login(self.user_a)
        r = self.client.post(reverse('user:fruit_doctor'), {
            'fruit': 'Banana',
            'stage': 'Turning',
            'question': 'Why is this fruit turning brown?',
        })
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'Fruit Doctor Answer')

        # Ask Me API (in KB vs out-of-KB limitation)
        api_ok = self.client.post(
            reverse('user:ask_me_api'),
            data=json.dumps({'message': 'How should I store Apple?'}),
            content_type='application/json',
        )
        self.assertEqual(api_ok.status_code, 200)
        self.assertIn('refrigerator', api_ok.json()['reply'].lower())

        api_oob = self.client.post(
            reverse('user:ask_me_api'),
            data=json.dumps({'message': 'Who won the 1998 chess match?'}),
            content_type='application/json',
        )
        self.assertEqual(api_oob.status_code, 200)
        self.assertEqual(api_oob.json()['source'], 'limitation')

    def test_ask_me_uses_user_inventory_and_enforces_safety_and_isolation(self):
        FruitInventory.objects.create(
            user=self.user_a,
            fruit_name='Mango',
            quantity=3,
            unit='pieces',
            status='Check Soon',
        )
        FruitInventory.objects.create(
            user=self.user_b,
            fruit_name='Strawberry',
            quantity=10,
            unit='pieces',
            status='Active',
        )

        self.client.force_login(self.user_a)
        inv_resp = self.client.post(
            reverse('user:ask_me_api'),
            data=json.dumps({'message': 'What is in my inventory?'}),
            content_type='application/json',
        )
        self.assertEqual(inv_resp.status_code, 200)
        body = inv_resp.json()
        self.assertEqual(body['source'], 'inventory_context')
        self.assertIn('Mango', body['reply'])
        self.assertNotIn('Strawberry', body['reply'])

        safety_resp = self.client.post(
            reverse('user:ask_me_api'),
            data=json.dumps({'message': 'Is this fruit safe to eat?'}),
            content_type='application/json',
        )
        self.assertEqual(safety_resp.status_code, 200)
        self.assertEqual(safety_resp.json()['source'], 'safety_notice')
        self.assertIn('cannot confirm', safety_resp.json()['reply'].lower())

    def test_unknown_image_rejected_on_upload_and_guest_scanner(self):
        # Use a clear non-fruit chart or synthetic image
        chart = Path(settings.BASE_DIR) / 'results' / 'stage_confusion_matrix.png'
        non_fruit_bytes = chart.read_bytes() if chart.is_file() else make_test_image_bytes(color=(15, 15, 220))

        # 1. Guest scanner rejects unknown image and hides fruit ID, ripeness, nutrition, shelf life & PDF report
        guest_upload = SimpleUploadedFile('bottle_or_chart.png', non_fruit_bytes, content_type='image/png')
        guest_resp = self.client.post(reverse('user:guest_scanner'), {'fruit_image': guest_upload})
        self.assertEqual(guest_resp.status_code, 200)
        self.assertContains(guest_resp, 'Unknown image. Please upload a clear photo of a supported fruit.')
        self.assertNotContains(guest_resp, 'A. Fruit Identification')
        self.assertNotContains(guest_resp, 'B. Ripeness Analysis')
        self.assertNotContains(guest_resp, 'D. Reference Nutrition')
        self.assertNotContains(guest_resp, 'Shelf-Life Forecast')
        self.assertNotContains(guest_resp, 'Download PDF Report')
        self.assertEqual(FruitScan.objects.count(), 0)

        # 2. Authenticated scanner rejects unknown image and hides predictions / saves nothing to DB
        self.client.force_login(self.user_a)
        auth_upload = SimpleUploadedFile('unknown_obj.png', non_fruit_bytes, content_type='image/png')
        auth_resp = self.client.post(reverse('user:scan'), {'fruit_image': auth_upload})
        self.assertEqual(auth_resp.status_code, 200)
        self.assertContains(auth_resp, 'Unknown image. Please upload a clear photo of a supported fruit.')
        self.assertNotContains(auth_resp, 'A. Fruit Identification')
        self.assertNotContains(auth_resp, 'B. Ripeness Analysis')
        self.assertNotContains(auth_resp, 'D. Reference Nutrition')
        self.assertNotContains(auth_resp, 'Download PDF Report')
        self.assertEqual(FruitScan.objects.filter(user=self.user_a).count(), 0)
        self.assertEqual(RipenessHistory.objects.filter(user=self.user_a).count(), 0)

    def test_ui_text_and_removed_iot_tabs(self):
        home_resp = self.client.get(reverse('user:home'))
        self.assertEqual(home_resp.status_code, 200)
        self.assertContains(home_resp, 'Get Started')
        self.assertContains(home_resp, 'Try Guest Scanner')
        self.assertNotContains(home_resp, 'Try Guest Scanner (No Login)')
        self.assertContains(home_resp, '2026 FruitLife AI')

        self.client.force_login(self.user_a)
        dash_resp = self.client.get(reverse('user:dashboard'))
        self.assertEqual(dash_resp.status_code, 200)
        self.assertNotContains(dash_resp, 'IoT Storage Sensor')
        self.assertNotContains(dash_resp, '/iot/')
        self.assertContains(dash_resp, '2026 FruitLife AI')

    def test_iot_empty_state_and_ingest_threshold_alert(self):
        self.client.force_login(self.user_a)
        empty_resp = self.client.get(reverse('user:iot_dashboard'))
        self.assertEqual(empty_resp.status_code, 200)
        self.assertContains(empty_resp, 'IoT device not connected.')

        dev = IoTDevice.objects.create(
            user=self.user_a,
            device_id='esp32-unit-1',
            name='Test Box',
            temp_min=5.0,
            temp_max=25.0,
            humidity_min=40.0,
            humidity_max=80.0,
        )

        # Unauthorized token rejected
        bad = self.client.post(
            reverse('user:iot_ingest_api'),
            data=json.dumps({'device_id': 'esp32-unit-1', 'api_token': 'wrong', 'temperature': 22, 'humidity': 60}),
            content_type='application/json',
        )
        self.assertEqual(bad.status_code, 403)

        # High temperature triggers threshold alert notification
        good = self.client.post(
            reverse('user:iot_ingest_api'),
            data=json.dumps({'device_id': 'esp32-unit-1', 'api_token': dev.api_token, 'temperature': 32.5, 'humidity': 60.0}),
            content_type='application/json',
        )
        self.assertEqual(good.status_code, 201)
        self.assertTrue(good.json()['alert_triggered'])
        self.assertEqual(IoTReading.objects.filter(device=dev).count(), 1)
        self.assertTrue(Notification.objects.filter(user=self.user_a, category='IoT Alert').exists())


class AIServiceAndYoloValidationTests(TestCase):
    def test_classifier_inference_and_invalid_input(self):
        sample = Path(settings.BASE_DIR) / 'media' / 'fruit_scans' / 'apple_ripe_01.jpg'
        if not sample.is_file():
            self.skipTest('Sample apple image not present.')
        res = predict_fruit_and_ripeness(sample)
        self.assertEqual(res['fruit_name'], 'Apple')
        self.assertEqual(res['ripeness'], 'Ripe')
        self.assertGreater(res['fruit_confidence'], 0.90)

        with self.assertRaises(ClassifierError):
            predict_fruit_and_ripeness(b'not-an-image')

    def test_unknown_detector_gate_on_supported_vs_unknown(self):
        sample = Path(settings.BASE_DIR) / 'media' / 'fruit_scans' / 'apple_ripe_01.jpg'
        if sample.is_file():
            ok_gate = check_supported_fruit(sample)
            self.assertFalse(ok_gate['is_unknown'], msg=ok_gate)

        banana_samples = sorted((Path(settings.BASE_DIR) / 'dataset' / 'test' / 'Banana').rglob('*.jpg'))
        if banana_samples:
            banana_gate = check_supported_fruit(banana_samples[0])
            self.assertFalse(banana_gate['is_unknown'], msg=banana_gate)

        chart = Path(settings.BASE_DIR) / 'results' / 'stage_confusion_matrix.png'
        if chart.is_file():
            bad_gate = check_supported_fruit(chart)
            self.assertTrue(bad_gate['is_unknown'], msg=bad_gate)

        solid_gate = check_supported_fruit(make_test_image_bytes(color=(30, 30, 210)))
        self.assertTrue(solid_gate['is_unknown'], msg=solid_gate)

    def test_yolo_pending_when_weights_missing_and_validator_logic(self):
        yolo = detect_fruits_yolo(make_test_image_bytes())
        if not Path(settings.YOLO_MODEL_PATH).is_file():
            self.assertFalse(yolo['available'])
            self.assertEqual(yolo['status'], 'pending')
            self.assertEqual(yolo['detections'], [])

        # Validate incomplete dataset fails cleanly
        incomplete = Path(settings.BASE_DIR) / 'dataset' / 'yolo_fruits_temp' / 'dataset_fruits_detection-main'
        if incomplete.is_dir():
            rep = validate_yolo_dataset(incomplete, check_all_images=False)
            self.assertFalse(rep['valid'])

        # Validate a well-formed synthetic YOLO dataset passes cleanly
        tmp_ds = Path(tempfile.mkdtemp(prefix='yolo_valid_ds_'))
        try:
            (tmp_ds / 'data.yaml').write_text(
                "train: train/images\nval: valid/images\ntest: test/images\n"
                "nc: 2\nnames: ['Apple', 'Banana']\n",
                encoding='utf-8',
            )
            for split in ('train', 'valid', 'test'):
                (tmp_ds / split / 'images').mkdir(parents=True)
                (tmp_ds / split / 'labels').mkdir(parents=True)
                (tmp_ds / split / 'images' / 'img1.jpg').write_bytes(make_test_image_bytes())
                (tmp_ds / split / 'labels' / 'img1.txt').write_text('0 0.5 0.5 0.4 0.4\n', encoding='utf-8')
            ok_rep = validate_yolo_dataset(tmp_ds, check_all_images=True)
            self.assertTrue(ok_rep['valid'], msg=ok_rep['errors'])
        finally:
            shutil.rmtree(tmp_ds, ignore_errors=True)
