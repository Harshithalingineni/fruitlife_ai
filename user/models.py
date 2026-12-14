import secrets
from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone


RIPENESS_CHOICES = [
    ('Pending', 'Pending'),
    ('Unripe', 'Unripe'),
    ('Turning', 'Turning'),
    ('Ripe', 'Ripe'),
    ('Overripe', 'Overripe'),
    ('Spoiled', 'Spoiled'),
]

STORAGE_CHOICES = [
    ('room_temp', 'Room Temperature (20–25°C)'),
    ('cool_dry', 'Cool & Dry Pantry (15–20°C)'),
    ('refrigerated', 'Refrigerated (2–6°C)'),
    ('paper_bag', 'Paper Bag (Ripening)'),
]

RIPENESS_SCORE_MAP = {
    'Unripe': 1,
    'Turning': 2,
    'Ripe': 3,
    'Overripe': 4,
    'Spoiled': 5,
}


class UserProfile(models.Model):
    """Extended profile and notification preferences for each user."""

    user = models.OneToOneField(
        User,
        on_delete=models.CASCADE,
        related_name='profile'
    )
    preferred_storage = models.CharField(
        max_length=30,
        choices=STORAGE_CHOICES,
        default='room_temp'
    )
    location_city = models.CharField(max_length=100, blank=True, default='')
    browser_notifications_enabled = models.BooleanField(default=True)
    bio = models.TextField(blank=True, default='')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Profile({self.user.username})"


class FruitInventory(models.Model):
    """Tracks fruit batches owned or purchased by a user."""

    STATUS_CHOICES = [
        ('Active', 'Active'),
        ('Check Soon', 'Check Soon'),
        ('Consumed', 'Consumed'),
        ('Discarded', 'Discarded'),
    ]

    UNIT_CHOICES = [
        ('pieces', 'Pieces'),
        ('kg', 'Kilograms (kg)'),
        ('grams', 'Grams (g)'),
        ('bunches', 'Bunches'),
        ('boxes', 'Boxes'),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='fruit_inventory'
    )
    fruit_name = models.CharField(max_length=100, db_index=True)
    quantity = models.DecimalField(max_digits=8, decimal_places=2, default=1)
    unit = models.CharField(max_length=20, choices=UNIT_CHOICES, default='pieces')
    purchase_date = models.DateField(default=timezone.localdate)
    storage_condition = models.CharField(
        max_length=30,
        choices=STORAGE_CHOICES,
        default='room_temp'
    )
    status = models.CharField(
        max_length=20,
        choices=STATUS_CHOICES,
        default='Active',
        db_index=True
    )
    estimated_shelf_life_days = models.PositiveIntegerField(null=True, blank=True)
    estimated_consume_by = models.DateField(null=True, blank=True, db_index=True)
    notes = models.TextField(blank=True, default='')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at', '-created_at']
        indexes = [
            models.Index(fields=['user', 'status']),
            models.Index(fields=['user', 'estimated_consume_by']),
        ]

    @property
    def estimated_days_remaining(self):
        """Return approximate days until estimated consume-by date, if set."""
        if not self.estimated_consume_by:
            return None
        delta = (self.estimated_consume_by - timezone.localdate()).days
        return delta

    def __str__(self):
        return f"{self.fruit_name} ({self.quantity} {self.unit}) - {self.user.username}"


class FruitScan(models.Model):
    """Stores each unified fruit image scan and top-level AI summary."""

    RIPENESS_CHOICES = RIPENESS_CHOICES

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='fruit_scans'
    )
    inventory_item = models.ForeignKey(
        FruitInventory,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='scans'
    )
    fruit_image = models.ImageField(upload_to='fruit_scans/')
    fruit_name = models.CharField(max_length=100, blank=True, default='', db_index=True)
    fruit_label_raw = models.CharField(max_length=100, blank=True, default='')
    ripeness = models.CharField(
        max_length=20,
        choices=RIPENESS_CHOICES,
        default='Pending',
        db_index=True
    )
    freshness = models.CharField(max_length=100, blank=True, default='')
    fruit_confidence = models.FloatField(null=True, blank=True)
    ripeness_confidence = models.FloatField(null=True, blank=True)
    storage_condition = models.CharField(
        max_length=30,
        choices=STORAGE_CHOICES,
        default='room_temp'
    )
    estimated_shelf_life_days = models.CharField(max_length=60, blank=True, default='')
    shelf_life_summary = models.TextField(blank=True, default='')
    recommended_action = models.TextField(blank=True, default='')
    yolo_detected = models.BooleanField(default=False)
    yolo_summary = models.CharField(max_length=255, blank=True, default='')
    surface_summary = models.TextField(blank=True, default='')
    model_version = models.CharField(max_length=80, blank=True, default='')
    notes = models.TextField(blank=True, default='')
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['user', '-created_at']),
            models.Index(fields=['user', 'fruit_name']),
            models.Index(fields=['user', 'ripeness']),
        ]

    @property
    def fruit_confidence_pct(self):
        if self.fruit_confidence is None:
            return None
        return round(self.fruit_confidence * 100, 2)

    @property
    def ripeness_confidence_pct(self):
        if self.ripeness_confidence is None:
            return None
        return round(self.ripeness_confidence * 100, 2)

    def __str__(self):
        return f"{self.user.username} - {self.fruit_name or 'Pending Scan'} ({self.ripeness})"


class ScanPredictionDetail(models.Model):
    """Stores structured detailed outputs for a FruitScan."""

    scan = models.OneToOneField(
        FruitScan,
        on_delete=models.CASCADE,
        related_name='detail'
    )
    fruit_probabilities = models.JSONField(default=dict, blank=True)
    stage_probabilities = models.JSONField(default=dict, blank=True)
    yolo_detections = models.JSONField(default=list, blank=True)
    surface_observations = models.JSONField(default=dict, blank=True)
    nutrition_reference = models.JSONField(default=dict, blank=True)
    shelf_life_details = models.JSONField(default=dict, blank=True)
    annotated_image = models.ImageField(
        upload_to='scan_annotations/',
        null=True,
        blank=True
    )
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Details for Scan #{self.scan_id}"


class RipenessHistory(models.Model):
    """Tracks ripeness observations over time for timeline and progression charts."""

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='ripeness_history'
    )
    inventory_item = models.ForeignKey(
        FruitInventory,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='ripeness_history'
    )
    scan = models.OneToOneField(
        FruitScan,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name='history_entry'
    )
    fruit_name = models.CharField(max_length=100, db_index=True)
    ripeness = models.CharField(max_length=20, choices=RIPENESS_CHOICES)
    ripeness_score = models.PositiveSmallIntegerField(default=3)
    confidence = models.FloatField(null=True, blank=True)
    observed_at = models.DateTimeField(default=timezone.now, db_index=True)
    notes = models.CharField(max_length=255, blank=True, default='')

    class Meta:
        ordering = ['observed_at']
        indexes = [
            models.Index(fields=['user', 'fruit_name', 'observed_at']),
            models.Index(fields=['inventory_item', 'observed_at']),
        ]

    def __str__(self):
        return f"{self.fruit_name}: {self.ripeness} @ {self.observed_at:%Y-%m-%d}"


class Notification(models.Model):
    """Database notifications and reminders for users."""

    CATEGORY_CHOICES = [
        ('Check Soon', 'Check Soon'),
        ('Inventory Reminder', 'Inventory Reminder'),
        ('Consume Soon', 'Consume Soon'),
        ('IoT Alert', 'IoT Alert'),
        ('System', 'System'),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='notifications'
    )
    category = models.CharField(
        max_length=30,
        choices=CATEGORY_CHOICES,
        default='System',
        db_index=True
    )
    title = models.CharField(max_length=160)
    message = models.TextField()
    related_scan = models.ForeignKey(
        FruitScan,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='notifications'
    )
    related_inventory = models.ForeignKey(
        FruitInventory,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='notifications'
    )
    is_read = models.BooleanField(default=False, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['user', 'is_read', '-created_at']),
        ]

    def __str__(self):
        return f"[{self.category}] {self.title} ({self.user.username})"


def _default_iot_token():
    return secrets.token_hex(16)


class IoTDevice(models.Model):
    """Registered optional ESP8266/ESP32 environmental monitoring device."""

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='iot_devices',
        null=True,
        blank=True
    )
    device_id = models.CharField(max_length=64, unique=True)
    name = models.CharField(max_length=100, default='Fruit Storage Sensor')
    location = models.CharField(max_length=120, blank=True, default='Storage Box')
    api_token = models.CharField(max_length=64, default=_default_iot_token)
    temp_min = models.FloatField(default=2.0)
    temp_max = models.FloatField(default=28.0)
    humidity_min = models.FloatField(default=40.0)
    humidity_max = models.FloatField(default=85.0)
    is_active = models.BooleanField(default=True)
    last_seen_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.device_id})"


class IoTReading(models.Model):
    """Time-series temperature and humidity reading from an IoT device."""

    device = models.ForeignKey(
        IoTDevice,
        on_delete=models.CASCADE,
        related_name='readings'
    )
    temperature = models.FloatField()
    humidity = models.FloatField()
    alert_triggered = models.BooleanField(default=False)
    alert_message = models.CharField(max_length=255, blank=True, default='')
    recorded_at = models.DateTimeField(default=timezone.now, db_index=True)

    class Meta:
        ordering = ['-recorded_at']
        indexes = [
            models.Index(fields=['device', '-recorded_at']),
        ]

    def __str__(self):
        return f"{self.device.device_id}: {self.temperature}°C, {self.humidity}%"
