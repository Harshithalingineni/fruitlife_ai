"""Image validation, normalization, and fruit label helpers."""

from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 8000

RAW_TO_DISPLAY_FRUIT = {
    'Dragon_Fruit': 'Dragon Fruit',
    'Grape': 'Grape',
    'Kiwi': 'Kiwi',
    'Orange': 'Orange',
    'Strawberry': 'Strawberry',
    'apple': 'Apple',
    'banana': 'Banana',
    'custered apple': 'Custard Apple',
    'mango': 'Mango',
    'pine apple': 'Pineapple',
}

DISPLAY_FRUIT_CHOICES = sorted(RAW_TO_DISPLAY_FRUIT.values())

FRESHNESS_BY_STAGE = {
    'Unripe': 'Not Yet Ripe — Needs Time to Ripen',
    'Turning': 'Ripening — Approaching Optimal Freshness',
    'Ripe': 'Fresh — Optimal Ripeness Window',
    'Overripe': 'Past Peak Ripeness — Consume or Process Soon',
    'Spoiled': 'Visibly Deteriorated — Inspect Carefully Before Any Use',
}


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


def normalize_fruit_name(raw_label: str) -> str:
    """Map raw model/folder fruit labels to clean display names."""
    if not raw_label:
        return ''
    if raw_label in RAW_TO_DISPLAY_FRUIT:
        return RAW_TO_DISPLAY_FRUIT[raw_label]
    cleaned = raw_label.replace('_', ' ').strip()
    lowered = cleaned.lower()
    for raw_key, display in RAW_TO_DISPLAY_FRUIT.items():
        if raw_key.replace('_', ' ').lower() == lowered or display.lower() == lowered:
            return display
    return cleaned.title()


def get_freshness_label(stage: str) -> str:
    """Return an honest, descriptive freshness label for a ripeness stage."""
    return FRESHNESS_BY_STAGE.get(stage, 'Unknown')


def validate_uploaded_image(uploaded_file) -> tuple[int, int]:
    """Validate extension, file size, image integrity, and dimensions.

    Returns (width, height) and rewinds the uploaded file pointer to 0.
    """
    if uploaded_file is None:
        raise ImageValidationError('Please select or capture a fruit image.')

    extension = Path(getattr(uploaded_file, 'name', '')).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError('Only JPG, JPEG, PNG, and WEBP images are allowed.')

    size = getattr(uploaded_file, 'size', None)
    if size is not None and size > MAX_IMAGE_BYTES:
        raise ImageValidationError('Image size must be below 10 MB.')
    if size == 0:
        raise ImageValidationError('The uploaded image file is empty.')

    try:
        uploaded_file.seek(0)
        with Image.open(uploaded_file) as img:
            img.verify()
        uploaded_file.seek(0)
        with Image.open(uploaded_file) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageValidationError('Image dimensions are invalid.')
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ImageValidationError(
                    f'Image dimensions ({width}x{height}) exceed {MAX_IMAGE_DIMENSION}px limit.'
                )
        uploaded_file.seek(0)
        return width, height
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError('The uploaded file is not a valid image.') from exc


def load_rgb_pil_image(source) -> Image.Image:
    """Open an image path, file-like object, or bytes as an EXIF-corrected RGB PIL Image."""
    if isinstance(source, (bytes, bytearray)):
        source = BytesIO(source)
    elif hasattr(source, 'seek'):
        source.seek(0)

    with Image.open(source) as img:
        transposed = ImageOps.exif_transpose(img)
        return transposed.convert('RGB')
