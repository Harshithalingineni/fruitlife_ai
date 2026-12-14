from django.contrib import admin
from .models import (
    UserProfile,
    FruitInventory,
    FruitScan,
    ScanPredictionDetail,
    RipenessHistory,
    Notification,
    IoTDevice,
    IoTReading,
)


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ('user', 'preferred_storage', 'location_city', 'browser_notifications_enabled')
    search_fields = ('user__username', 'location_city')


@admin.register(FruitInventory)
class FruitInventoryAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'fruit_name', 'quantity', 'unit', 'status', 'estimated_consume_by')
    list_filter = ('status', 'storage_condition', 'fruit_name')
    search_fields = ('user__username', 'fruit_name')


@admin.register(FruitScan)
class FruitScanAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'user',
        'fruit_name',
        'ripeness',
        'fruit_confidence',
        'ripeness_confidence',
        'created_at',
    )
    list_filter = ('ripeness', 'fruit_name', 'created_at')
    search_fields = ('user__username', 'fruit_name')
    readonly_fields = ('created_at',)


@admin.register(ScanPredictionDetail)
class ScanPredictionDetailAdmin(admin.ModelAdmin):
    list_display = ('id', 'scan', 'created_at')


@admin.register(RipenessHistory)
class RipenessHistoryAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'fruit_name', 'ripeness', 'ripeness_score', 'observed_at')
    list_filter = ('ripeness', 'fruit_name')


@admin.register(Notification)
class NotificationAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'category', 'title', 'is_read', 'created_at')
    list_filter = ('category', 'is_read')


@admin.register(IoTDevice)
class IoTDeviceAdmin(admin.ModelAdmin):
    list_display = ('device_id', 'name', 'user', 'location', 'is_active', 'last_seen_at')
    search_fields = ('device_id', 'name')


@admin.register(IoTReading)
class IoTReadingAdmin(admin.ModelAdmin):
    list_display = ('id', 'device', 'temperature', 'humidity', 'alert_triggered', 'recorded_at')
    list_filter = ('alert_triggered', 'device')
