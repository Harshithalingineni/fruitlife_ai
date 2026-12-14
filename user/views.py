import json
from datetime import timedelta
from pathlib import Path

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView, LogoutView
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from core.knowledge.fruit_data import FRUIT_KNOWLEDGE, RIPENESS_EXPLANATIONS, get_fruit_knowledge
from core.services.assistant import generate_assistant_reply
from core.services.classifier import ClassifierError, get_classifier_status
from core.services.fruit_doctor import COMMON_TOPICS, answer_fruit_doctor_question, get_fruit_doctor_guide
from core.services.reminders import generate_inventory_reminders
from core.services.report_generator import generate_scan_pdf_report
from core.services.scan_pipeline import run_guest_scan_analysis, run_unified_scan_pipeline
from core.services.yolo_detector import get_yolo_status
from core.utils.image_utils import DISPLAY_FRUIT_CHOICES, ImageValidationError

from .forms import (
    FruitInventoryForm,
    IoTDeviceForm,
    RegisterForm,
    UserProfileForm,
    UserUpdateForm,
)
from .models import (
    FruitInventory,
    FruitScan,
    IoTDevice,
    IoTReading,
    Notification,
    RIPENESS_CHOICES,
    RipenessHistory,
    STORAGE_CHOICES,
    UserProfile,
)


def home(request):
    """Public landing page with Portal Selector (User vs Admin) and Guest Scanner entry."""
    classifier_status = get_classifier_status()
    yolo_status = get_yolo_status()
    return render(request, 'home.html', {
        'supported_fruits': DISPLAY_FRUIT_CHOICES,
        'ripeness_stages': [s[0] for s in RIPENESS_CHOICES if s[0] != 'Pending'],
        'classifier_ready': classifier_status['model_exists'],
        'yolo_ready': yolo_status['available'],
        'force_public_layout': True,
    })


def guest_scanner(request):
    """Public guest fruit scanner accessible before login or registration."""
    if request.user.is_authenticated:
        return redirect('user:scanner')

    result = None
    selected_storage = 'room_temp'
    if request.method == 'POST':
        uploaded_file = request.FILES.get('fruit_image')
        selected_storage = request.POST.get('storage_condition', 'room_temp')
        if selected_storage not in dict(STORAGE_CHOICES):
            selected_storage = 'room_temp'

        try:
            result = run_guest_scan_analysis(
                uploaded_file=uploaded_file,
                storage_condition=selected_storage,
            )
            if result.get('is_unknown'):
                messages.warning(request, result['unknown_info']['message'])
            else:
                messages.success(
                    request,
                    f"Guest analysis complete: {result['classification']['fruit_name']} "
                    f"({result['classification']['ripeness']}). Sign in or register to save scans."
                )
        except ImageValidationError as exc:
            messages.error(request, str(exc))
        except ClassifierError as exc:
            messages.error(request, f'AI analysis could not complete: {exc}')
        except Exception as exc:
            messages.error(request, f'Unexpected error during guest analysis: {exc}')

    return render(request, 'guest_scanner.html', {
        'storage_choices': STORAGE_CHOICES,
        'selected_storage': selected_storage,
        'classifier_status': get_classifier_status(),
        'yolo_status': get_yolo_status(),
        'result': result,
    })


def register(request):
    """Register a new user and create their UserProfile."""
    if request.user.is_authenticated:
        return redirect('user:dashboard')
    if request.method == 'POST':
        form = RegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            UserProfile.objects.get_or_create(user=user)
            login(request, user)
            messages.success(request, 'Registration successful! Welcome to FruitLife AI.')
            return redirect('user:dashboard')
    else:
        form = RegisterForm()
    return render(request, 'register.html', {'form': form})


class UserLoginView(LoginView):
    template_name = 'login.html'
    redirect_authenticated_user = True


class UserLogoutView(LogoutView):
    next_page = 'user:home'


@login_required
def profile(request):
    """View and update user account & storage/notification preferences."""
    user_profile, _ = UserProfile.objects.get_or_create(user=request.user)
    if request.method == 'POST':
        user_form = UserUpdateForm(request.POST, instance=request.user)
        profile_form = UserProfileForm(request.POST, instance=user_profile)
        if user_form.is_valid() and profile_form.is_valid():
            user_form.save()
            profile_form.save()
            messages.success(request, 'Profile updated successfully.')
            return redirect('user:profile')
    else:
        user_form = UserUpdateForm(instance=request.user)
        profile_form = UserProfileForm(instance=user_profile)

    return render(request, 'profile.html', {
        'user_form': user_form,
        'profile_form': profile_form,
        'profile': user_profile,
    })


@login_required
def dashboard(request):
    """User dashboard displaying real database scan, inventory, reminder, and IoT stats."""
    user_scans = FruitScan.objects.filter(user=request.user)
    total_scans = user_scans.count()
    analyzed_scans = user_scans.exclude(ripeness='Pending').exclude(fruit_name='')
    distinct_fruits = analyzed_scans.values('fruit_name').distinct().count()

    ripeness_order = ['Unripe', 'Turning', 'Ripe', 'Overripe', 'Spoiled', 'Pending']
    ripeness_raw = dict(
        user_scans.values('ripeness').annotate(c=Count('id')).values_list('ripeness', 'c')
    )
    ripeness_counts = {stage: ripeness_raw.get(stage, 0) for stage in ripeness_order}

    fruit_counts = list(
        analyzed_scans.values('fruit_name')
        .annotate(count=Count('id'))
        .order_by('-count')[:6]
    )

    recent_scans = user_scans.select_related('inventory_item')[:5]

    inventory_qs = FruitInventory.objects.filter(user=request.user)
    active_inventory = inventory_qs.filter(status__in=['Active', 'Check Soon'])
    inventory_summary = {
        'total': inventory_qs.count(),
        'active': active_inventory.count(),
        'check_soon': inventory_qs.filter(status='Check Soon').count(),
    }

    upcoming_reminders = active_inventory.filter(
        estimated_consume_by__isnull=False
    ).order_by('estimated_consume_by')[:5]

    recent_notifications = Notification.objects.filter(user=request.user)[:5]
    unread_count = Notification.objects.filter(user=request.user, is_read=False).count()

    return render(request, 'dashboard.html', {
        'total_scans': total_scans,
        'distinct_fruits': distinct_fruits,
        'ripeness_counts_json': json.dumps(ripeness_counts),
        'ripeness_counts': ripeness_counts,
        'fruit_counts': fruit_counts,
        'recent_scans': recent_scans,
        'inventory_summary': inventory_summary,
        'upcoming_reminders': upcoming_reminders,
        'recent_notifications': recent_notifications,
        'unread_count': unread_count,
    })


@login_required
def scanner(request):
    """Unified Fruit Scanner view supporting image upload and device camera capture."""
    user_profile, _ = UserProfile.objects.get_or_create(user=request.user)
    active_inventory = FruitInventory.objects.filter(
        user=request.user,
        status__in=['Active', 'Check Soon']
    ).order_by('-updated_at')

    return render(request, 'scanner.html', {
        'storage_choices': STORAGE_CHOICES,
        'default_storage': user_profile.preferred_storage,
        'active_inventory': active_inventory,
        'classifier_status': get_classifier_status(),
        'yolo_status': get_yolo_status(),
    })


@login_required
def scan(request):
    """Process one uploaded/captured fruit image through the unified AI pipeline."""
    if request.method != 'POST':
        return redirect('user:scanner')

    uploaded_file = request.FILES.get('fruit_image')
    storage_condition = request.POST.get('storage_condition', 'room_temp')
    if storage_condition not in dict(STORAGE_CHOICES):
        storage_condition = 'room_temp'

    notes = request.POST.get('notes', '')
    inventory_item = None
    inv_id = request.POST.get('inventory_item_id')
    if inv_id:
        inventory_item = FruitInventory.objects.filter(id=inv_id, user=request.user).first()

    try:
        pipeline_res = run_unified_scan_pipeline(
            user=request.user,
            uploaded_file=uploaded_file,
            storage_condition=storage_condition,
            inventory_item=inventory_item,
            notes=notes,
        )
    except ImageValidationError as exc:
        messages.error(request, str(exc))
        return redirect('user:scanner')
    except ClassifierError as exc:
        messages.error(request, f'AI analysis could not complete: {exc}')
        return redirect('user:scanner')
    except Exception as exc:
        messages.error(request, f'Unexpected error during scan processing: {exc}')
        return redirect('user:scanner')

    if pipeline_res.get('is_unknown'):
        messages.warning(request, pipeline_res['unknown_info']['message'])
        user_profile, _ = UserProfile.objects.get_or_create(user=request.user)
        active_inventory = FruitInventory.objects.filter(
            user=request.user,
            status__in=['Active', 'Check Soon']
        ).order_by('-updated_at')
        return render(request, 'scanner.html', {
            'storage_choices': STORAGE_CHOICES,
            'default_storage': storage_condition or user_profile.preferred_storage,
            'active_inventory': active_inventory,
            'classifier_status': get_classifier_status(),
            'yolo_status': get_yolo_status(),
            'unknown_result': pipeline_res,
        })

    scan_obj = pipeline_res['scan']
    messages.success(
        request,
        f'Analysis complete: {scan_obj.fruit_name} ({scan_obj.ripeness}).'
    )
    return redirect('user:scan_detail', scan_id=scan_obj.id)


@login_required
def scan_detail(request, scan_id):
    """Unified Analysis Results page (Sections A-F)."""
    scan_obj = get_object_or_404(
        FruitScan.objects.select_related('detail', 'inventory_item'),
        id=scan_id,
        user=request.user,
    )
    detail = getattr(scan_obj, 'detail', None)

    nutrition = (detail.nutrition_reference if detail else None) or (
        get_fruit_knowledge(scan_obj.fruit_name).get('nutrition_per_100g')
        if scan_obj.fruit_name
        else {}
    )
    surface = (detail.surface_observations if detail else None) or {}
    shelf_details = (detail.shelf_life_details if detail else None) or {}
    stage_probs = (detail.stage_probabilities if detail else None) or {}
    fruit_probs = (detail.fruit_probabilities if detail else None) or {}
    yolo_detections = (detail.yolo_detections if detail else None) or []

    ripeness_info = RIPENESS_EXPLANATIONS.get(scan_obj.ripeness, {})
    doctor_guide = (
        get_fruit_doctor_guide(scan_obj.fruit_name, scan_obj.ripeness)
        if scan_obj.fruit_name and scan_obj.ripeness != 'Pending'
        else None
    )

    return render(request, 'scan_detail.html', {
        'scan': scan_obj,
        'detail': detail,
        'nutrition': nutrition,
        'surface': surface,
        'shelf_details': shelf_details,
        'stage_probs': stage_probs,
        'fruit_probs_top': list(fruit_probs.items())[:5],
        'yolo_detections': yolo_detections,
        'yolo_status': get_yolo_status(),
        'ripeness_info': ripeness_info,
        'doctor_guide': doctor_guide,
        'active_scan_context': scan_obj,
    })


@login_required
def scan_report_pdf(request, scan_id):
    """Generate and download a PDF analysis report for a specific scan."""
    scan_obj = get_object_or_404(
        FruitScan.objects.select_related('detail'),
        id=scan_id,
        user=request.user,
    )
    pdf_bytes = generate_scan_pdf_report(scan_obj)
    response = HttpResponse(pdf_bytes, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="fruitlife_scan_{scan_obj.id}.pdf"'
    return response


@login_required
@require_POST
def scan_delete(request, scan_id):
    """Delete a user-owned scan record and its associated image file."""
    scan_obj = get_object_or_404(FruitScan, id=scan_id, user=request.user)
    image_path = None
    if scan_obj.fruit_image:
        try:
            image_path = Path(scan_obj.fruit_image.path)
        except Exception:
            image_path = None
    scan_obj.delete()
    if image_path and image_path.is_file():
        try:
            image_path.unlink()
        except OSError:
            pass
    messages.success(request, f'Scan #{scan_id} has been deleted.')
    return redirect('user:history')


@login_required
def history(request):
    """Paginated, searchable, filterable scan history isolated to the current user."""
    scans_qs = FruitScan.objects.filter(user=request.user).select_related('inventory_item')

    query = request.GET.get('q', '').strip()
    fruit_filter = request.GET.get('fruit', '').strip()
    ripeness_filter = request.GET.get('ripeness', '').strip()

    if query:
        scans_qs = scans_qs.filter(
            Q(fruit_name__icontains=query)
            | Q(ripeness__icontains=query)
            | Q(freshness__icontains=query)
            | Q(notes__icontains=query)
        )
    if fruit_filter:
        scans_qs = scans_qs.filter(fruit_name=fruit_filter)
    if ripeness_filter:
        scans_qs = scans_qs.filter(ripeness=ripeness_filter)

    paginator = Paginator(scans_qs, 10)
    page_obj = paginator.get_page(request.GET.get('page'))

    return render(request, 'history.html', {
        'page_obj': page_obj,
        'scans': page_obj.object_list,
        'query': query,
        'fruit_filter': fruit_filter,
        'ripeness_filter': ripeness_filter,
        'fruit_choices': DISPLAY_FRUIT_CHOICES,
        'ripeness_choices': [c[0] for c in RIPENESS_CHOICES],
    })


@login_required
def tracker(request):
    """Fruit Ripeness Progression Tracker based on real saved RipenessHistory records."""
    history_qs = (
        RipenessHistory.objects.filter(user=request.user)
        .select_related('scan', 'inventory_item')
        .order_by('observed_at')
    )

    selected_fruit = request.GET.get('fruit', '').strip()
    selected_inventory_id = request.GET.get('inventory', '').strip()

    if selected_inventory_id and selected_inventory_id.isdigit():
        history_qs = history_qs.filter(inventory_item_id=int(selected_inventory_id))
    elif selected_fruit:
        history_qs = history_qs.filter(fruit_name=selected_fruit)

    records = list(history_qs)
    transitions = []
    for idx, rec in enumerate(records):
        delta_note = 'Initial scan'
        if idx > 0:
            prev = records[idx - 1]
            diff = rec.ripeness_score - prev.ripeness_score
            if diff > 0:
                delta_note = f'Progressed: {prev.ripeness} → {rec.ripeness}'
            elif diff == 0:
                delta_note = f'Unchanged: stayed {rec.ripeness}'
            else:
                delta_note = f'Shifted: {prev.ripeness} → {rec.ripeness}'
        transitions.append({
            'record': rec,
            'delta_note': delta_note,
        })

    chart_data = {
        'labels': [r.observed_at.strftime('%d %b %H:%M') for r in records],
        'scores': [r.ripeness_score for r in records],
        'stages': [r.ripeness for r in records],
        'fruits': [r.fruit_name for r in records],
    }

    available_fruits = list(
        RipenessHistory.objects.filter(user=request.user)
        .values_list('fruit_name', flat=True)
        .distinct()
        .order_by('fruit_name')
    )
    user_batches = FruitInventory.objects.filter(user=request.user).order_by('-created_at')

    return render(request, 'tracker.html', {
        'transitions': list(reversed(transitions)),
        'chart_data_json': json.dumps(chart_data),
        'has_records': len(records) > 0,
        'available_fruits': available_fruits,
        'user_batches': user_batches,
        'selected_fruit': selected_fruit,
        'selected_inventory_id': selected_inventory_id,
    })


@login_required
def inventory_list(request):
    """Manage user fruit inventory batches."""
    items = FruitInventory.objects.filter(user=request.user).prefetch_related('scans')
    status_filter = request.GET.get('status', '').strip()
    if status_filter:
        items = items.filter(status=status_filter)

    return render(request, 'inventory.html', {
        'items': items,
        'status_filter': status_filter,
        'status_choices': FruitInventory.STATUS_CHOICES,
        'form': FruitInventoryForm(),
    })


@login_required
def inventory_create(request):
    """Create a new fruit inventory entry."""
    if request.method == 'POST':
        form = FruitInventoryForm(request.POST)
        if form.is_valid():
            item = form.save(commit=False)
            item.user = request.user
            item.save()
            messages.success(request, f'Added {item.fruit_name} to your inventory.')
            return redirect('user:inventory_list')
        messages.error(request, 'Please correct the errors in the inventory form.')
    else:
        form = FruitInventoryForm()
    return render(request, 'inventory_form.html', {'form': form, 'mode': 'Add'})


@login_required
def inventory_update(request, item_id):
    """Edit an existing user-owned fruit inventory entry."""
    item = get_object_or_404(FruitInventory, id=item_id, user=request.user)
    if request.method == 'POST':
        form = FruitInventoryForm(request.POST, instance=item)
        if form.is_valid():
            form.save()
            messages.success(request, f'Updated {item.fruit_name} batch.')
            return redirect('user:inventory_list')
    else:
        form = FruitInventoryForm(instance=item)
    return render(request, 'inventory_form.html', {'form': form, 'item': item, 'mode': 'Edit'})


@login_required
@require_POST
def inventory_status(request, item_id):
    """Quickly update inventory status (Active, Check Soon, Consumed, Discarded)."""
    item = get_object_or_404(FruitInventory, id=item_id, user=request.user)
    new_status = request.POST.get('status', '')
    valid_statuses = {s[0] for s in FruitInventory.STATUS_CHOICES}
    if new_status in valid_statuses:
        item.status = new_status
        item.save(update_fields=['status', 'updated_at'])
        messages.success(request, f'Marked {item.fruit_name} as {new_status}.')
    else:
        messages.error(request, 'Invalid status selected.')
    return redirect('user:inventory_list')


@login_required
@require_POST
def inventory_delete(request, item_id):
    """Delete a user-owned fruit inventory entry."""
    item = get_object_or_404(FruitInventory, id=item_id, user=request.user)
    name = item.fruit_name
    item.delete()
    messages.success(request, f'Removed {name} from inventory.')
    return redirect('user:inventory_list')


@login_required
def fruit_doctor(request):
    """Fruit Doctor diagnostic and storage guidance page."""
    selected_fruit = request.GET.get('fruit', 'Apple')
    if selected_fruit not in FRUIT_KNOWLEDGE:
        selected_fruit = 'Apple'
    selected_stage = request.GET.get('stage', 'Ripe')
    if selected_stage not in RIPENESS_EXPLANATIONS:
        selected_stage = 'Ripe'

    question = ''
    qa_answer = None
    if request.method == 'POST':
        question = request.POST.get('question', '').strip()
        selected_fruit = request.POST.get('fruit', selected_fruit)
        selected_stage = request.POST.get('stage', selected_stage)
        qa_answer = answer_fruit_doctor_question(
            question=question,
            fruit_name=selected_fruit,
            ripeness=selected_stage,
        )

    guide = get_fruit_doctor_guide(selected_fruit, selected_stage)
    return render(request, 'fruit_doctor.html', {
        'guide': guide,
        'fruit_choices': DISPLAY_FRUIT_CHOICES,
        'stage_choices': list(RIPENESS_EXPLANATIONS.keys()),
        'selected_fruit': selected_fruit,
        'selected_stage': selected_stage,
        'common_topics': COMMON_TOPICS,
        'question': question,
        'qa_answer': qa_answer,
    })


@login_required
@require_POST
def ask_me_api(request):
    """Local context-aware Ask Me chatbot endpoint."""
    try:
        payload = json.loads(request.body.decode('utf-8'))
    except Exception:
        payload = request.POST

    message = (payload.get('message') or '').strip()
    scan_id = payload.get('scan_id')
    scan_obj = None
    if scan_id and str(scan_id).isdigit():
        scan_obj = FruitScan.objects.filter(id=int(scan_id), user=request.user).first()
    if scan_obj is None:
        scan_obj = (
            FruitScan.objects.filter(user=request.user)
            .exclude(ripeness='Pending')
            .order_by('-created_at')
            .first()
        )

    inventory_items = FruitInventory.objects.filter(user=request.user).order_by('-updated_at')[:20]
    result = generate_assistant_reply(message, scan=scan_obj, inventory_items=inventory_items)
    return JsonResponse(result)


@login_required
def notifications_view(request):
    """List user notifications and reminders."""
    notifs = Notification.objects.filter(user=request.user)
    unread_list = list(notifs.filter(is_read=False)[:5])
    return render(request, 'notifications.html', {
        'notifications': notifs,
        'unread_alerts_json': json.dumps([
            {'id': n.id, 'title': n.title, 'message': n.message} for n in unread_list
        ]),
    })


@login_required
@require_POST
def notification_mark_read(request, notif_id):
    notif = get_object_or_404(Notification, id=notif_id, user=request.user)
    notif.is_read = True
    notif.save(update_fields=['is_read'])
    return redirect('user:notifications')


@login_required
@require_POST
def notifications_mark_all_read(request):
    Notification.objects.filter(user=request.user, is_read=False).update(is_read=True)
    messages.success(request, 'All notifications marked as read.')
    return redirect('user:notifications')


@login_required
@require_POST
def notifications_check_reminders(request):
    """Trigger real database check for inventory storage reminders."""
    created = generate_inventory_reminders(user=request.user)
    if created:
        messages.success(request, f'Generated {created} new storage reminder(s) from your active inventory.')
    else:
        messages.info(request, 'No new inventory reminders are due right now.')
    return redirect('user:notifications')


@login_required
def iot_dashboard(request):
    """Optional ESP8266/ESP32 environmental sensor monitoring dashboard."""
    devices = IoTDevice.objects.filter(user=request.user).order_by('-created_at')
    selected_device = devices.first()
    device_id = request.GET.get('device')
    if device_id:
        selected_device = devices.filter(device_id=device_id).first() or selected_device

    readings = []
    latest_reading = None
    is_connected = False

    if selected_device:
        readings_qs = IoTReading.objects.filter(device=selected_device).order_by('-recorded_at')
        latest_reading = readings_qs.first()
        readings = list(readings_qs[:30])
        if latest_reading:
            is_connected = (timezone.now() - latest_reading.recorded_at) <= timedelta(hours=24)

    chart_readings = list(reversed(readings))
    chart_data = {
        'labels': [r.recorded_at.strftime('%d %b %H:%M') for r in chart_readings],
        'temperatures': [r.temperature for r in chart_readings],
        'humidities': [r.humidity for r in chart_readings],
    }

    return render(request, 'iot_dashboard.html', {
        'devices': devices,
        'selected_device': selected_device,
        'latest_reading': latest_reading,
        'readings': readings,
        'is_connected': is_connected,
        'chart_data_json': json.dumps(chart_data),
        'device_form': IoTDeviceForm(),
        'sample_payload': json.dumps({
            'device_id': selected_device.device_id if selected_device else 'esp32-box-01',
            'api_token': selected_device.api_token if selected_device else '<your-device-token>',
            'temperature': 21.4,
            'humidity': 62.5,
        }, indent=2),
    })


@login_required
@require_POST
def iot_device_register(request):
    """Register an optional ESP8266/ESP32 IoT sensor device for the user."""
    form = IoTDeviceForm(request.POST)
    if form.is_valid():
        device = form.save(commit=False)
        device.user = request.user
        device.save()
        messages.success(request, f'IoT device "{device.name}" registered. Copy its API token for firmware setup.')
    else:
        messages.error(request, 'Could not register IoT device: ' + '; '.join(
            f'{k}: {", ".join(v)}' for k, v in form.errors.items()
        ))
    return redirect('user:iot_dashboard')


@login_required
@require_POST
def iot_device_delete(request, device_pk):
    """Delete a user-owned IoT device configuration."""
    device = get_object_or_404(IoTDevice, id=device_pk, user=request.user)
    name = device.name
    device.delete()
    messages.success(request, f'Removed IoT device "{name}".')
    return redirect('user:iot_dashboard')


@csrf_exempt
@require_POST
def iot_ingest_api(request):
    """Documented JSON ingestion endpoint for ESP8266/ESP32 DHT22 sensors.

    Expects JSON: {"device_id": "...", "api_token": "...", "temperature": 22.5, "humidity": 65.0}
    """
    try:
        payload = json.loads(request.body.decode('utf-8'))
    except Exception:
        return JsonResponse({'status': 'error', 'message': 'Invalid JSON payload.'}, status=400)

    device_id = (payload.get('device_id') or '').strip()
    api_token = (payload.get('api_token') or '').strip()
    if not device_id or not api_token:
        return JsonResponse(
            {'status': 'error', 'message': 'Both device_id and api_token are required.'},
            status=400,
        )

    device = IoTDevice.objects.filter(device_id=device_id, is_active=True).first()
    if not device or device.api_token != api_token:
        return JsonResponse({'status': 'error', 'message': 'Unauthorized device credentials.'}, status=403)

    try:
        temperature = float(payload['temperature'])
        humidity = float(payload['humidity'])
    except (KeyError, TypeError, ValueError):
        return JsonResponse(
            {'status': 'error', 'message': 'Numeric temperature and humidity fields are required.'},
            status=400,
        )

    if not (-40.0 <= temperature <= 80.0) or not (0.0 <= humidity <= 100.0):
        return JsonResponse(
            {'status': 'error', 'message': 'Sensor reading out of physical DHT22 bounds.'},
            status=400,
        )

    alerts = []
    if temperature < device.temp_min:
        alerts.append(f'Temperature low ({temperature:.1f}°C < {device.temp_min:.1f}°C)')
    elif temperature > device.temp_max:
        alerts.append(f'Temperature high ({temperature:.1f}°C > {device.temp_max:.1f}°C)')
    if humidity < device.humidity_min:
        alerts.append(f'Humidity low ({humidity:.1f}% < {device.humidity_min:.1f}%)')
    elif humidity > device.humidity_max:
        alerts.append(f'Humidity high ({humidity:.1f}% > {device.humidity_max:.1f}%)')

    alert_triggered = bool(alerts)
    alert_message = '; '.join(alerts)

    reading = IoTReading.objects.create(
        device=device,
        temperature=temperature,
        humidity=humidity,
        alert_triggered=alert_triggered,
        alert_message=alert_message,
    )
    device.last_seen_at = reading.recorded_at
    device.save(update_fields=['last_seen_at'])

    if alert_triggered and device.user:
        Notification.objects.create(
            user=device.user,
            category='IoT Alert',
            title=f'IoT Threshold Alert ({device.name})',
            message=f'{device.location}: {alert_message} (T={temperature:.1f}°C, RH={humidity:.1f}%).',
        )

    return JsonResponse({
        'status': 'success',
        'reading_id': reading.id,
        'alert_triggered': alert_triggered,
        'alert_message': alert_message,
        'recorded_at': reading.recorded_at.isoformat(),
    }, status=201)
