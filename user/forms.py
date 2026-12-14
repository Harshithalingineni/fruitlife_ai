from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User

from core.utils.image_utils import DISPLAY_FRUIT_CHOICES
from .models import FruitInventory, IoTDevice, STORAGE_CHOICES, UserProfile


class RegisterForm(UserCreationForm):
    """User registration form with email and Bootstrap styling."""

    email = forms.EmailField(
        required=True,
        widget=forms.EmailInput(attrs={'class': 'form-control', 'placeholder': 'Enter email address'})
    )
    first_name = forms.CharField(
        required=False,
        max_length=150,
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'First name (optional)'})
    )
    last_name = forms.CharField(
        required=False,
        max_length=150,
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Last name (optional)'})
    )

    class Meta:
        model = User
        fields = ['username', 'first_name', 'last_name', 'email', 'password1', 'password2']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name, field in self.fields.items():
            if 'class' not in field.widget.attrs:
                field.widget.attrs['class'] = 'form-control'
        self.fields['username'].widget.attrs['placeholder'] = 'Choose a username'
        self.fields['password1'].widget.attrs['placeholder'] = 'Create a strong password'
        self.fields['password2'].widget.attrs['placeholder'] = 'Confirm your password'


class UserUpdateForm(forms.ModelForm):
    """Update basic Django User details."""

    email = forms.EmailField(required=True, widget=forms.EmailInput(attrs={'class': 'form-control'}))

    class Meta:
        model = User
        fields = ['first_name', 'last_name', 'email']
        widgets = {
            'first_name': forms.TextInput(attrs={'class': 'form-control'}),
            'last_name': forms.TextInput(attrs={'class': 'form-control'}),
        }


class UserProfileForm(forms.ModelForm):
    """Update FruitLife AI profile preferences."""

    class Meta:
        model = UserProfile
        fields = ['preferred_storage', 'location_city', 'browser_notifications_enabled', 'bio']
        widgets = {
            'preferred_storage': forms.Select(attrs={'class': 'form-select'}),
            'location_city': forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'City (optional)'}),
            'browser_notifications_enabled': forms.CheckboxInput(attrs={'class': 'form-check-input'}),
            'bio': forms.Textarea(attrs={'class': 'form-control', 'rows': 3, 'placeholder': 'Notes or preferences...'}),
        }


class FruitInventoryForm(forms.ModelForm):
    """Create or edit a fruit inventory batch."""

    FRUIT_SELECT_CHOICES = [(f, f) for f in DISPLAY_FRUIT_CHOICES]

    fruit_name = forms.ChoiceField(
        choices=FRUIT_SELECT_CHOICES,
        widget=forms.Select(attrs={'class': 'form-select'})
    )

    class Meta:
        model = FruitInventory
        fields = [
            'fruit_name',
            'quantity',
            'unit',
            'purchase_date',
            'storage_condition',
            'status',
            'estimated_consume_by',
            'notes',
        ]
        widgets = {
            'quantity': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1', 'min': '0.1'}),
            'unit': forms.Select(attrs={'class': 'form-select'}),
            'purchase_date': forms.DateInput(attrs={'class': 'form-control', 'type': 'date'}),
            'storage_condition': forms.Select(attrs={'class': 'form-select'}),
            'status': forms.Select(attrs={'class': 'form-select'}),
            'estimated_consume_by': forms.DateInput(attrs={'class': 'form-control', 'type': 'date'}),
            'notes': forms.Textarea(attrs={'class': 'form-control', 'rows': 2, 'placeholder': 'Batch notes (optional)'}),
        }


class IoTDeviceForm(forms.ModelForm):
    """Register or update threshold settings for an optional ESP8266/ESP32 sensor."""

    class Meta:
        model = IoTDevice
        fields = ['device_id', 'name', 'location', 'temp_min', 'temp_max', 'humidity_min', 'humidity_max', 'is_active']
        widgets = {
            'device_id': forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'e.g. esp32-box-01'}),
            'name': forms.TextInput(attrs={'class': 'form-control'}),
            'location': forms.TextInput(attrs={'class': 'form-control'}),
            'temp_min': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.5'}),
            'temp_max': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.5'}),
            'humidity_min': forms.NumberInput(attrs={'class': 'form-control', 'step': '1'}),
            'humidity_max': forms.NumberInput(attrs={'class': 'form-control', 'step': '1'}),
            'is_active': forms.CheckboxInput(attrs={'class': 'form-check-input'}),
        }
