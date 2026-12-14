"""Honest pixel-level visible surface condition analyzer using OpenCV/NumPy.

This module inspects only observable color, dark-spot, and sharpness metrics
from the image. It never claims to detect internal rot, taste, smell, or
microbiological food safety.
"""

import cv2
import numpy as np
from core.utils.image_utils import load_rgb_pil_image


def analyze_visible_surface(image_source) -> dict:
    """Compute observable color, dark-region, and sharpness statistics from an image."""
    pil_img = load_rgb_pil_image(image_source)
    resized = pil_img.resize((256, 256))
    rgb = np.asarray(resized, dtype=np.uint8)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # OpenCV HSV ranges: H in [0, 179], S in [0, 255], V in [0, 255]
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Focus on non-near-white / non-pure-black background where possible
    foreground_mask = ~((s < 20) & (v > 235))
    fg_pixels = int(np.count_nonzero(foreground_mask))
    if fg_pixels < 100:
        foreground_mask = np.ones_like(h, dtype=bool)
        fg_pixels = int(h.size)

    green_mask = foreground_mask & (h >= 32) & (h <= 88) & (s >= 35) & (v >= 35)
    yellow_orange_mask = foreground_mask & (h >= 10) & (h < 32) & (s >= 50) & (v >= 60)
    red_mask = foreground_mask & ((h <= 10) | (h >= 168)) & (s >= 50) & (v >= 45)
    dark_region_mask = foreground_mask & (v < 65)

    green_pct = round(float(np.count_nonzero(green_mask)) / fg_pixels * 100, 1)
    yellow_orange_pct = round(float(np.count_nonzero(yellow_orange_mask)) / fg_pixels * 100, 1)
    red_pct = round(float(np.count_nonzero(red_mask)) / fg_pixels * 100, 1)
    dark_pct = round(float(np.count_nonzero(dark_region_mask)) / fg_pixels * 100, 1)

    mean_brightness = round(float(np.mean(v[foreground_mask])), 1)
    laplacian_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
    is_blurry = laplacian_var < 45.0

    observations = []
    if green_pct >= 20:
        observations.append(
            f'Noticeable green surface tones ({green_pct}% of foreground pixels), common in unripe or green-skinned fruit.'
        )
    if yellow_orange_pct >= 20:
        observations.append(
            f'Prominent yellow/amber surface tones ({yellow_orange_pct}% of foreground pixels).'
        )
    if red_pct >= 20:
        observations.append(
            f'Significant red/warm surface tones ({red_pct}% of foreground pixels).'
        )
    if dark_pct >= 15:
        observations.append(
            f'Dark or low-brightness regions cover {dark_pct}% of foreground pixels (could reflect bruising, dark skin, shadows, or surface aging).'
        )
    elif dark_pct < 5:
        observations.append(
            f'Minimal dark/shadowed regions detected ({dark_pct}% of foreground pixels).'
        )

    if is_blurry:
        observations.append(
            f'Image sharpness is low (Laplacian variance {laplacian_var}); a sharper, well-lit photo may improve accuracy.'
        )

    if not observations:
        observations.append(
            'Surface color distribution appears balanced without dominant dark patches.'
        )

    summary = (
        f'Observed pixel profile — Green: {green_pct}%, Yellow/Orange: {yellow_orange_pct}%, '
        f'Red: {red_pct}%, Dark regions: {dark_pct}%. '
        'Visual image analysis cannot detect internal rot, smell, taste, or food safety.'
    )

    return {
        'green_pct': green_pct,
        'yellow_orange_pct': yellow_orange_pct,
        'red_pct': red_pct,
        'dark_pct': dark_pct,
        'mean_brightness': mean_brightness,
        'sharpness_score': laplacian_var,
        'is_blurry': is_blurry,
        'observations': observations,
        'summary': summary,
    }
