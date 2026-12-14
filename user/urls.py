from django.urls import path
from . import views

app_name = 'user'

urlpatterns = [
    path('', views.home, name='home'),
    path('guest-scanner/', views.guest_scanner, name='guest_scanner'),
    path('register/', views.register, name='register'),
    path('login/', views.UserLoginView.as_view(), name='login'),
    path('logout/', views.UserLogoutView.as_view(), name='logout'),
    path('profile/', views.profile, name='profile'),

    path('dashboard/', views.dashboard, name='dashboard'),
    path('scanner/', views.scanner, name='scanner'),
    path('scan/', views.scan, name='scan'),
    path('scans/<int:scan_id>/', views.scan_detail, name='scan_detail'),
    path('scans/<int:scan_id>/report.pdf', views.scan_report_pdf, name='scan_report_pdf'),
    path('scans/<int:scan_id>/delete/', views.scan_delete, name='scan_delete'),
    path('history/', views.history, name='history'),

    path('tracker/', views.tracker, name='tracker'),

    path('inventory/', views.inventory_list, name='inventory_list'),
    path('inventory/add/', views.inventory_create, name='inventory_create'),
    path('inventory/<int:item_id>/edit/', views.inventory_update, name='inventory_update'),
    path('inventory/<int:item_id>/status/', views.inventory_status, name='inventory_status'),
    path('inventory/<int:item_id>/delete/', views.inventory_delete, name='inventory_delete'),

    path('fruit-doctor/', views.fruit_doctor, name='fruit_doctor'),
    path('api/ask-me/', views.ask_me_api, name='ask_me_api'),

    path('notifications/', views.notifications_view, name='notifications'),
    path('notifications/<int:notif_id>/read/', views.notification_mark_read, name='notification_mark_read'),
    path('notifications/mark-all-read/', views.notifications_mark_all_read, name='notifications_mark_all_read'),
    path('notifications/check-reminders/', views.notifications_check_reminders, name='notifications_check_reminders'),

    path('iot/', views.iot_dashboard, name='iot_dashboard'),
    path('iot/register/', views.iot_device_register, name='iot_device_register'),
    path('iot/device/<int:device_pk>/delete/', views.iot_device_delete, name='iot_device_delete'),
    path('iot/api/readings/', views.iot_ingest_api, name='iot_ingest_api'),
]
