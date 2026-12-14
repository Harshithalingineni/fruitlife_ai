"""Unified one-image analysis pipeline connecting validation, AI models, forecasting, and DB."""

from datetime import timedelta
from django.core.files.base import ContentFile
from django.db import transaction
from django.utils import timezone

from core.knowledge.fruit_data import RIPENESS_EXPLANATIONS, get_fruit_knowledge
from core.services.classifier import ClassifierError, MODEL_VERSION_TAG, predict_fruit_and_ripeness
from core.services.shelf_life import forecast_shelf_life
from core.services.surface_analyzer import analyze_visible_surface
from core.services.unknown_detector import check_supported_fruit
from core.services.yolo_detector import detect_fruits_yolo
from core.utils.image_utils import load_rgb_pil_image, validate_uploaded_image
from user.models import (
    FruitInventory,
    FruitScan,
    IoTReading,
    Notification,
    RIPENESS_SCORE_MAP,
    RipenessHistory,
    ScanPredictionDetail,
)


def _build_preview_data_url(image_bytes: bytes) -> str:
    """Encode a downsized RGB JPEG preview as a data URL without saving to disk."""
    import base64
    from io import BytesIO

    pil_img = load_rgb_pil_image(image_bytes)
    pil_img.thumbnail((720, 720))
    buf = BytesIO()
    pil_img.save(buf, format='JPEG', quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    return f'data:image/jpeg;base64,{b64}'


def run_guest_scan_analysis(
    uploaded_file,
    storage_condition: str = 'room_temp',
) -> dict:
    """Run unified AI analysis in-memory for guest visitors without saving to a user account."""
    import base64

    validate_uploaded_image(uploaded_file)

    uploaded_file.seek(0)
    image_bytes = uploaded_file.read()
    uploaded_file.seek(0)

    gate = check_supported_fruit(image_bytes)
    if gate['is_unknown']:
        return {
            'is_unknown': True,
            'preview_data_url': _build_preview_data_url(image_bytes),
            'unknown_info': gate,
        }

    cls_result = predict_fruit_and_ripeness(image_bytes)
    surface_result = analyze_visible_surface(image_bytes)
    yolo_result = detect_fruits_yolo(image_bytes)

    kb = get_fruit_knowledge(cls_result['fruit_name'])
    nutrition_ref = kb.get('nutrition_per_100g') or {}

    shelf_result = forecast_shelf_life(
        fruit_name=cls_result['fruit_name'],
        ripeness=cls_result['ripeness'],
        storage_condition=storage_condition,
        surface_obs=surface_result,
        iot_reading=None,
    )

    stage_info = RIPENESS_EXPLANATIONS.get(cls_result['ripeness'], {})
    recommended_action = stage_info.get(
        'default_action',
        'Inspect fruit manually before consumption.',
    )

    # Create a safe JPEG data URL for immediate guest preview (no persistent disk files)
    annotated_bytes = yolo_result.get('annotated_bytes')
    if annotated_bytes:
        preview_b64 = base64.b64encode(annotated_bytes).decode('ascii')
        preview_url = f'data:image/jpeg;base64,{preview_b64}'
    else:
        preview_url = _build_preview_data_url(image_bytes)

    return {
        'is_unknown': False,
        'preview_data_url': preview_url,
        'is_annotated': bool(annotated_bytes),
        'classification': cls_result,
        'surface': surface_result,
        'yolo': yolo_result,
        'nutrition': nutrition_ref,
        'shelf_life': shelf_result,
        'ripeness_info': stage_info,
        'recommended_action': recommended_action,
        'fruit_probs_top': list(cls_result['fruit_probabilities'].items())[:5],
    }


def _get_latest_iot_reading_for_user(user):
    """Fetch latest IoT reading within the past 24 hours if user has an active connected device."""
    cutoff = timezone.now() - timedelta(hours=24)
    reading = (
        IoTReading.objects.select_related('device')
        .filter(device__user=user, device__is_active=True, recorded_at__gte=cutoff)
        .order_by('-recorded_at')
        .first()
    )
    if not reading:
        return None
    return {
        'device_id': reading.device.device_id,
        'temperature': reading.temperature,
        'humidity': reading.humidity,
        'recorded_at': reading.recorded_at.isoformat(),
    }


def run_unified_scan_pipeline(
    user,
    uploaded_file,
    storage_condition: str = 'room_temp',
    inventory_item: FruitInventory | None = None,
    notes: str = '',
) -> dict:
    """Validate an uploaded image, check Supported-Fruit gate, and save only supported fruits.

    Returns a dict:
        {'is_unknown': True, 'preview_data_url': ..., 'unknown_info': ...} when unknown
        {'is_unknown': False, 'scan': FruitScan} when a supported fruit was saved.
    """
    validate_uploaded_image(uploaded_file)

    # Read bytes once so all analyzers operate cleanly on memory without exhausting the stream
    uploaded_file.seek(0)
    image_bytes = uploaded_file.read()
    uploaded_file.seek(0)

    # 0. Supported fruit vs Unknown gate (never saves unknown images to DB/inventory/stats)
    gate = check_supported_fruit(image_bytes)
    if gate['is_unknown']:
        return {
            'is_unknown': True,
            'preview_data_url': _build_preview_data_url(image_bytes),
            'unknown_info': gate,
        }

    # 1. MobileNetV2 fruit + ripeness prediction (required)
    cls_result = predict_fruit_and_ripeness(image_bytes)

    # 2. Visible surface analysis (OpenCV/PIL)
    surface_result = analyze_visible_surface(image_bytes)

    # 3. Optional YOLOv8 bounding-box detection (pending if weights missing)
    yolo_result = detect_fruits_yolo(image_bytes)

    # 4. Reference nutrition & Fruit Doctor knowledge
    kb = get_fruit_knowledge(cls_result['fruit_name'])
    nutrition_ref = kb.get('nutrition_per_100g') or {}

    # 5. Shelf-life estimate (using storage condition + surface + optional IoT)
    iot_reading = _get_latest_iot_reading_for_user(user)
    shelf_result = forecast_shelf_life(
        fruit_name=cls_result['fruit_name'],
        ripeness=cls_result['ripeness'],
        storage_condition=storage_condition,
        surface_obs=surface_result,
        iot_reading=iot_reading,
    )

    stage_info = RIPENESS_EXPLANATIONS.get(cls_result['ripeness'], {})
    recommended_action = stage_info.get(
        'default_action',
        'Inspect fruit manually before consumption.',
    )

    with transaction.atomic():
        scan = FruitScan.objects.create(
            user=user,
            inventory_item=inventory_item,
            fruit_image=uploaded_file,
            fruit_name=cls_result['fruit_name'],
            fruit_label_raw=cls_result['fruit_label_raw'],
            ripeness=cls_result['ripeness'],
            freshness=cls_result['freshness'],
            fruit_confidence=cls_result['fruit_confidence'],
            ripeness_confidence=cls_result['ripeness_confidence'],
            storage_condition=shelf_result['storage_condition'],
            estimated_shelf_life_days=shelf_result['range_text'],
            shelf_life_summary=shelf_result['summary'],
            recommended_action=recommended_action,
            yolo_detected=bool(yolo_result.get('detections')),
            yolo_summary=yolo_result.get('summary', ''),
            surface_summary=surface_result.get('summary', ''),
            model_version=MODEL_VERSION_TAG,
            notes=(notes or '').strip(),
        )

        detail = ScanPredictionDetail.objects.create(
            scan=scan,
            fruit_probabilities=cls_result['fruit_probabilities'],
            stage_probabilities=cls_result['stage_probabilities'],
            yolo_detections=yolo_result.get('detections', []),
            surface_observations=surface_result,
            nutrition_reference=nutrition_ref,
            shelf_life_details=shelf_result,
        )

        annotated_bytes = yolo_result.get('annotated_bytes')
        if annotated_bytes:
            detail.annotated_image.save(
                f'scan_{scan.id}_yolo.jpg',
                ContentFile(annotated_bytes),
                save=True,
            )

        # Record RipenessHistory observation
        RipenessHistory.objects.create(
            user=user,
            inventory_item=inventory_item,
            scan=scan,
            fruit_name=scan.fruit_name,
            ripeness=scan.ripeness,
            ripeness_score=RIPENESS_SCORE_MAP.get(scan.ripeness, 3),
            confidence=scan.ripeness_confidence,
            notes=scan.notes or f'Unified scan #{scan.id}',
        )

        # Update linked inventory item if present
        if inventory_item is not None:
            inventory_item.estimated_shelf_life_days = shelf_result['midpoint_days']
            if shelf_result['estimated_consume_by']:
                inventory_item.estimated_consume_by = shelf_result['estimated_consume_by']
            if scan.ripeness in ('Overripe', 'Spoiled') and inventory_item.status == 'Active':
                inventory_item.status = 'Check Soon'
            inventory_item.save()

        # Create helpful DB notification when prompt attention is advised
        if scan.ripeness in ('Overripe', 'Spoiled'):
            Notification.objects.create(
                user=user,
                category='Check Soon',
                title=f'{scan.fruit_name}: {scan.ripeness} stage detected',
                message=(
                    f'Scan #{scan.id} classified {scan.fruit_name} as {scan.ripeness} '
                    f'({scan.ripeness_confidence_pct}% confidence). {recommended_action}'
                ),
                related_scan=scan,
                related_inventory=inventory_item,
            )
        elif shelf_result['max_days'] <= 2 and scan.ripeness == 'Ripe':
            Notification.objects.create(
                user=user,
                category='Consume Soon',
                title=f'Consume {scan.fruit_name} soon ({shelf_result["range_text"]})',
                message=(
                    f'Estimated window for {scan.fruit_name} under {shelf_result["storage_label"]} '
                    f'is {shelf_result["range_text"]}.'
                ),
                related_scan=scan,
                related_inventory=inventory_item,
            )

    return {'is_unknown': False, 'scan': scan}
