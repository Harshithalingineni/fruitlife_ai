"""Generate downloadable PDF scan reports using Matplotlib PdfPages & Pillow."""

import io
import textwrap
from pathlib import Path
from PIL import Image, ImageOps


def generate_scan_pdf_report(scan) -> bytes:
    """Render a clean A4 PDF report for a FruitScan and return raw PDF bytes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = io.BytesIO()
    detail = getattr(scan, 'detail', None)
    nutrition = (detail.nutrition_reference if detail else None) or {}
    surface = (detail.surface_observations if detail else None) or {}
    shelf_details = (detail.shelf_life_details if detail else None) or {}

    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
        fig.patch.set_facecolor('white')

        # Header banner
        ax_head = fig.add_axes([0.05, 0.90, 0.90, 0.075])
        ax_head.axis('off')
        ax_head.add_patch(plt.Rectangle((0, 0), 1, 1, color='#1f7139', transform=ax_head.transAxes))
        ax_head.text(
            0.03, 0.62, 'FruitLife AI — Unified Fruit Analysis Report',
            color='white', fontsize=15, fontweight='bold', va='center'
        )
        ax_head.text(
            0.03, 0.24,
            f'Scan #{scan.id}  |  User: {scan.user.username}  |  Date: {scan.created_at:%d %b %Y, %I:%M %p}  |  Model: {scan.model_version or "MobileNetV2"}',
            color='#e4f7dc', fontsize=8.5, va='center'
        )

        # Left column: Fruit image (annotated if available, else original)
        ax_img = fig.add_axes([0.05, 0.63, 0.38, 0.24])
        ax_img.axis('off')
        img_path = None
        if detail and detail.annotated_image and Path(detail.annotated_image.path).is_file():
            img_path = detail.annotated_image.path
        elif scan.fruit_image and Path(scan.fruit_image.path).is_file():
            img_path = scan.fruit_image.path

        if img_path:
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                ax_img.imshow(im)
        else:
            ax_img.text(0.5, 0.5, 'Image unavailable', ha='center', va='center')
        ax_img.set_title('Scanned Fruit Image', fontsize=10, fontweight='bold', color='#1f7139', pad=6)

        # Right column: Core Predictions & Surface Summary
        ax_pred = fig.add_axes([0.46, 0.63, 0.49, 0.24])
        ax_pred.axis('off')
        fruit_conf = f'{scan.fruit_confidence_pct:.2f}%' if scan.fruit_confidence_pct is not None else 'N/A'
        stage_conf = f'{scan.ripeness_confidence_pct:.2f}%' if scan.ripeness_confidence_pct is not None else 'N/A'
        pred_lines = [
            f'Predicted Fruit:  {scan.fruit_name or "Pending"} ({fruit_conf})',
            f'Ripeness Stage:   {scan.ripeness} ({stage_conf})',
            f'Freshness Status: {scan.freshness or "N/A"}',
            f'Storage Setting:  {scan.get_storage_condition_display()}',
            f'YOLO Detection:   {scan.yolo_summary or "Pending"}',
            '',
            'Visible Surface Observations (Pixel-Level):',
        ]
        obs_list = surface.get('observations') or [scan.surface_summary or 'No surface metrics recorded.']
        for obs in obs_list[:3]:
            pred_lines.extend(textwrap.wrap(f'- {obs}', width=54))

        ax_pred.text(
            0.0, 0.96, '\n'.join(pred_lines),
            va='top', ha='left', fontsize=8.8, color='#223026', linespacing=1.42
        )

        # Middle section: Shelf-Life Estimate & Recommendations
        ax_shelf = fig.add_axes([0.05, 0.38, 0.90, 0.22])
        ax_shelf.axis('off')
        ax_shelf.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor='#f4f9f1', edgecolor='#cde2c4', lw=1))
        shelf_lines = [
            'APPROXIMATE SHELF-LIFE FORECAST (ESTIMATE ONLY — NOT AN EXPIRY DATE)',
            f'Estimated Window: {scan.estimated_shelf_life_days or "Not calculated"}',
        ]
        if scan.shelf_life_summary:
            shelf_lines.extend(textwrap.wrap(scan.shelf_life_summary, width=102))
        shelf_lines.append('')
        shelf_lines.append('Storage & Action Recommendations:')
        recs = shelf_details.get('recommendations') or ([scan.recommended_action] if scan.recommended_action else [])
        for r in recs[:4]:
            shelf_lines.extend(textwrap.wrap(f'• {r}', width=100))

        ax_shelf.text(
            0.02, 0.92, '\n'.join(shelf_lines),
            va='top', ha='left', fontsize=8.8, color='#1f3524', linespacing=1.42
        )

        # Bottom section: Reference Nutrition & Disclaimers
        ax_nut = fig.add_axes([0.05, 0.11, 0.90, 0.24])
        ax_nut.axis('off')
        ax_nut.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor='#ffffff', edgecolor='#d9e2d5', lw=1))
        nut_lines = [
            'REFERENCE NUTRITION PER 100 g (STANDARD TABLE VALUES — NOT MEASURED FROM PHOTO)',
        ]
        if nutrition:
            nut_lines.append(
                f"Calories: {nutrition.get('calories_kcal', 'N/A')} kcal  |  "
                f"Carbs: {nutrition.get('carbohydrates_g', 'N/A')} g  |  "
                f"Protein: {nutrition.get('protein_g', 'N/A')} g  |  "
                f"Fat: {nutrition.get('fat_g', 'N/A')} g"
            )
            nut_lines.append(
                f"Fiber: {nutrition.get('fiber_g', 'N/A')} g  |  "
                f"Vitamin C: {nutrition.get('vitamin_c_mg', 'N/A')} mg  |  "
                f"Potassium: {nutrition.get('potassium_mg', 'N/A')} mg"
            )
            nut_lines.append(f"Source: {nutrition.get('source', 'Reference nutrition table')}")
        else:
            nut_lines.append('Reference nutrition values are not available for this category.')

        nut_lines.append('')
        nut_lines.append('IMPORTANT LIMITATIONS & SAFETY NOTICE:')
        nut_lines.extend(textwrap.wrap(
            '• Visual AI predictions cannot detect internal rot, internal bruising, smell, taste, or microbiological food safety. '
            'Always inspect fruit texture, aroma, and interior before consumption.',
            width=102,
        ))
        nut_lines.extend(textwrap.wrap(
            '• Historical test-split accuracy (100% fruit, 86.06% ripeness on 251 split images) does not guarantee equivalent '
            'accuracy on real-world camera photos.',
            width=102,
        ))

        ax_nut.text(
            0.02, 0.92, '\n'.join(nut_lines),
            va='top', ha='left', fontsize=8.6, color='#2b382e', linespacing=1.42
        )

        # Footer
        fig.text(
            0.5, 0.05,
            'FruitLife AI — See the Fruit. Understand Its Life. | Generated automatically from saved scan data.',
            ha='center', fontsize=8, color='#66756a'
        )

        pdf.savefig(fig)
        plt.close(fig)

    return buffer.getvalue()
