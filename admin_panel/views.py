import json
import sys
from datetime import timedelta
from functools import wraps
from pathlib import Path

import django
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.exceptions import PermissionDenied
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import FileResponse, Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from core.services.classifier import get_classifier_status
from core.services.yolo_detector import get_yolo_status
from user.models import FruitInventory, FruitScan, IoTDevice, IoTReading


def staff_required(view_func):
    """Require authenticated staff/admin user; return 403 Forbidden for ordinary users."""

    @login_required
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.user.is_staff:
            raise PermissionDenied('Administrator privileges are required.')
        return view_func(request, *args, **kwargs)

    return _wrapped


def admin_login(request):
    """Dedicated Admin Panel login page enforcing staff privileges."""
    if request.user.is_authenticated:
        if request.user.is_staff:
            return redirect('admin_panel:dashboard')
        messages.error(
            request,
            'Your current account is a regular user account and does not have Admin Panel access.'
        )
        return redirect('user:dashboard')

    error_message = None
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        user = authenticate(request, username=username, password=password)
        if user is None:
            error_message = 'Invalid administrator username or password.'
        elif not user.is_active:
            error_message = 'This account is inactive.'
        elif not user.is_staff:
            error_message = (
                'This account does not have Administrator privileges. '
                'Please sign in through the User Portal instead.'
            )
        else:
            login(request, user)
            return redirect('admin_panel:dashboard')

    return render(request, 'admin/admin_login.html', {
        'error_message': error_message,
    })


def _read_json_safe(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def _count_csv_rows(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return None


@staff_required
def dashboard(request):
    """Administrator analytics dashboard using real DB and evaluation records."""
    total_users = User.objects.count()
    total_scans = FruitScan.objects.count()
    total_inventory = FruitInventory.objects.count()
    total_iot_devices = IoTDevice.objects.count()

    fruit_dist = list(
        FruitScan.objects.exclude(fruit_name='')
        .values('fruit_name')
        .annotate(count=Count('id'))
        .order_by('-count')
    )
    ripeness_dist = list(
        FruitScan.objects.values('ripeness')
        .annotate(count=Count('id'))
        .order_by('-count')
    )

    recent_scans = FruitScan.objects.select_related('user').order_by('-created_at')[:10]
    eval_metrics = _read_json_safe(Path(settings.RESULTS_DIR) / 'evaluation_metrics.json')
    classifier_status = get_classifier_status()
    yolo_status = get_yolo_status()

    db_path = Path(settings.BASE_DIR) / 'db.sqlite3'
    db_size_kb = round(db_path.stat().st_size / 1024, 1) if db_path.is_file() else 0

    return render(request, 'admin/admin_dashboard.html', {
        'total_users': total_users,
        'total_scans': total_scans,
        'total_inventory': total_inventory,
        'total_iot_devices': total_iot_devices,
        'fruit_dist_json': json.dumps({row['fruit_name']: row['count'] for row in fruit_dist}),
        'ripeness_dist_json': json.dumps({row['ripeness']: row['count'] for row in ripeness_dist}),
        'fruit_dist': fruit_dist,
        'ripeness_dist': ripeness_dist,
        'recent_scans': recent_scans,
        'eval_metrics': eval_metrics,
        'classifier_status': classifier_status,
        'yolo_status': yolo_status,
        'system_health': {
            'django_version': django.get_version(),
            'python_version': sys.version.split()[0],
            'db_size_kb': db_size_kb,
            'debug_mode': settings.DEBUG,
        },
    })


@staff_required
def users_list(request):
    """Admin user management list (excludes sensitive fields)."""
    query = request.GET.get('q', '').strip()
    users_qs = User.objects.annotate(
        scan_count=Count('fruit_scans', distinct=True),
        inventory_count=Count('fruit_inventory', distinct=True),
    ).order_by('-date_joined')

    if query:
        users_qs = users_qs.filter(Q(username__icontains=query) | Q(first_name__icontains=query))

    paginator = Paginator(users_qs, 15)
    page_obj = paginator.get_page(request.GET.get('page'))
    return render(request, 'admin/admin_users.html', {
        'page_obj': page_obj,
        'users': page_obj.object_list,
        'query': query,
    })


@staff_required
@require_POST
def user_toggle_active(request, user_id):
    """Toggle is_active for non-self user accounts."""
    target = get_object_or_404(User, id=user_id)
    if target == request.user:
        messages.error(request, 'You cannot deactivate your own active administrator account.')
        return redirect('admin_panel:users')
    target.is_active = not target.is_active
    target.save(update_fields=['is_active'])
    state = 'activated' if target.is_active else 'deactivated'
    messages.success(request, f'User "{target.username}" has been {state}.')
    return redirect('admin_panel:users')


@staff_required
def scans_list(request):
    """Admin scan management view with search, filter, pagination, and deletion."""
    scans_qs = FruitScan.objects.select_related('user').order_by('-created_at')
    query = request.GET.get('q', '').strip()
    ripeness = request.GET.get('ripeness', '').strip()

    if query:
        scans_qs = scans_qs.filter(
            Q(user__username__icontains=query) | Q(fruit_name__icontains=query)
        )
    if ripeness:
        scans_qs = scans_qs.filter(ripeness=ripeness)

    paginator = Paginator(scans_qs, 15)
    page_obj = paginator.get_page(request.GET.get('page'))
    return render(request, 'admin/admin_scans.html', {
        'page_obj': page_obj,
        'scans': page_obj.object_list,
        'query': query,
        'ripeness_filter': ripeness,
    })


@staff_required
@require_POST
def admin_scan_delete(request, scan_id):
    """Delete any scan record from admin panel."""
    scan_obj = get_object_or_404(FruitScan, id=scan_id)
    img_path = Path(scan_obj.fruit_image.path) if scan_obj.fruit_image else None
    scan_obj.delete()
    if img_path and img_path.is_file():
        try:
            img_path.unlink()
        except OSError:
            pass
    messages.success(request, f'Deleted scan #{scan_id}.')
    return redirect('admin_panel:scans')


@staff_required
def model_evaluation(request):
    """Display real dataset splits, Keras/YOLO model status, and evaluation artifacts."""
    results_dir = Path(settings.RESULTS_DIR)
    ml_dir = Path(settings.ML_MODELS_DIR)

    eval_metrics = _read_json_safe(results_dir / 'evaluation_metrics.json')
    test_metrics = _read_json_safe(ml_dir / 'test_metrics.json')
    unseen_metrics = _read_json_safe(results_dir / 'unseen_evaluation.json')
    yolo_metrics = _read_json_safe(results_dir / 'yolo' / 'yolo_metrics.json')

    split_counts = {
        'train': _count_csv_rows(results_dir / 'train_manifest.csv'),
        'validation': _count_csv_rows(results_dir / 'validation_manifest.csv'),
        'test': _count_csv_rows(results_dir / 'test_manifest.csv'),
    }

    cm_exists = (results_dir / 'stage_confusion_matrix.png').is_file()

    return render(request, 'admin/admin_models.html', {
        'classifier_status': get_classifier_status(),
        'yolo_status': get_yolo_status(),
        'eval_metrics': eval_metrics,
        'test_metrics': test_metrics,
        'unseen_metrics': unseen_metrics,
        'yolo_metrics': yolo_metrics,
        'split_counts': split_counts,
        'cm_exists': cm_exists,
    })


@staff_required
def confusion_matrix_image(request):
    """Serve the generated stage confusion matrix PNG safely to staff users."""
    cm_path = Path(settings.RESULTS_DIR) / 'stage_confusion_matrix.png'
    if not cm_path.is_file():
        raise Http404('Confusion matrix image not found.')
    return FileResponse(open(cm_path, 'rb'), content_type='image/png')


@staff_required
def iot_overview(request):
    """Admin overview of registered IoT devices and latest readings."""
    devices = IoTDevice.objects.select_related('user').order_by('-created_at')
    cutoff = timezone.now() - timedelta(hours=24)
    device_rows = []
    for dev in devices:
        latest = IoTReading.objects.filter(device=dev).order_by('-recorded_at').first()
        device_rows.append({
            'device': dev,
            'latest': latest,
            'connected': bool(latest and latest.recorded_at >= cutoff),
        })
    return render(request, 'admin/admin_iot.html', {
        'device_rows': device_rows,
    })
