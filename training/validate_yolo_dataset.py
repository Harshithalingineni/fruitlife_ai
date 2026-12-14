"""Strict dataset validator for the YOLOv8 Fruit Detection dataset.

Expected layout under `dataset/yolo_fruits/`:
    data.yaml
    train/images/  train/labels/
    valid/images/  valid/labels/
    test/images/   test/labels/
"""

import argparse
import ast
import json
from pathlib import Path
from PIL import Image, UnidentifiedImageError


def _parse_data_yaml(text: str) -> dict:
    """Parse data.yaml using PyYAML if available, else a lightweight YAML subset parser."""
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ImportError:
        pass

    result = {}
    current_list_key = None
    for raw_line in text.splitlines():
        line = raw_line.split('#', 1)[0].rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith('- ') and current_list_key:
            item = line.lstrip()[2:].strip().strip('"').strip("'")
            result.setdefault(current_list_key, []).append(item)
            continue
        if ':' in line:
            key, val = line.split(':', 1)
            key = key.strip()
            val = val.strip()
            if not val:
                current_list_key = key
                result[key] = []
            else:
                current_list_key = None
                if val.startswith('[') and val.endswith(']'):
                    try:
                        result[key] = ast.literal_eval(val)
                        continue
                    except Exception:
                        pass
                if val.isdigit():
                    result[key] = int(val)
                else:
                    result[key] = val.strip('"').strip("'")
    return result

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_YOLO_DATASET = BASE_DIR / 'dataset' / 'yolo_fruits'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def validate_yolo_dataset(dataset_dir: Path = DEFAULT_YOLO_DATASET, check_all_images: bool = True) -> dict:
    """Validate structure, data.yaml, image-label pairs, YOLO label format, and image readability."""
    errors = []
    warnings = []
    stats = {}

    if not dataset_dir.is_dir():
        return {
            'valid': False,
            'dataset_dir': str(dataset_dir),
            'errors': [f'Dataset directory does not exist: {dataset_dir}'],
            'warnings': [],
            'stats': {},
        }

    data_yaml_path = dataset_dir / 'data.yaml'
    if not data_yaml_path.is_file():
        errors.append(f'Missing data.yaml at {data_yaml_path}')
        return {
            'valid': False,
            'dataset_dir': str(dataset_dir),
            'errors': errors,
            'warnings': warnings,
            'stats': stats,
        }

    try:
        yaml_data = _parse_data_yaml(data_yaml_path.read_text(encoding='utf-8'))
    except Exception as exc:
        errors.append(f'Failed to parse data.yaml: {exc}')
        return {
            'valid': False,
            'dataset_dir': str(dataset_dir),
            'errors': errors,
            'warnings': warnings,
            'stats': stats,
        }

    names = yaml_data.get('names')
    nc = yaml_data.get('nc')
    if isinstance(names, dict):
        num_classes = len(names)
        class_names = [names[k] for k in sorted(names.keys())]
    elif isinstance(names, list):
        num_classes = len(names)
        class_names = names
    else:
        num_classes = 0
        class_names = []
        errors.append('data.yaml must define "names" as a list or id->name dict.')

    if nc is not None and num_classes and int(nc) != num_classes:
        errors.append(f'data.yaml nc ({nc}) does not match len(names) ({num_classes}).')

    stats['nc'] = num_classes
    stats['names'] = class_names

    # Validate data.yaml split paths (train, val, test)
    yaml_split_keys = {'train': 'train', 'valid': 'val', 'test': 'test'}
    for folder_split, yaml_key in yaml_split_keys.items():
        configured = yaml_data.get(yaml_key)
        if not configured:
            errors.append(f'data.yaml is missing "{yaml_key}" path entry.')
            continue
        raw_path = Path(str(configured))
        candidates = [
            raw_path if raw_path.is_absolute() else (dataset_dir / raw_path),
            dataset_dir / folder_split / 'images',
        ]
        # Also allow common Roboflow/Kaggle "../train/images" relative notation when dataset_dir is root
        if str(configured).startswith('../'):
            candidates.insert(1, dataset_dir / str(configured).lstrip('./'))
        resolved = next((p for p in candidates if p.is_dir()), None)
        if resolved is None:
            errors.append(
                f'data.yaml "{yaml_key}" path "{configured}" does not resolve to an existing directory.'
            )

    for split in ('train', 'valid', 'test'):
        img_dir = dataset_dir / split / 'images'
        lbl_dir = dataset_dir / split / 'labels'

        if not img_dir.is_dir():
            errors.append(f'Missing {split}/images directory: {img_dir}')
            continue
        if not lbl_dir.is_dir():
            errors.append(f'Missing {split}/labels directory: {lbl_dir}')
            continue

        images = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        labels = sorted(
            p for p in lbl_dir.iterdir()
            if p.is_file() and p.suffix.lower() == '.txt'
        )

        if not images:
            errors.append(f'{split}/images contains 0 supported images.')
        if not labels:
            errors.append(f'{split}/labels contains 0 .txt label files.')

        img_stems = {p.stem: p for p in images}
        lbl_stems = {p.stem: p for p in labels}

        missing_labels = sorted(set(img_stems) - set(lbl_stems))
        orphan_labels = sorted(set(lbl_stems) - set(img_stems))

        if missing_labels:
            errors.append(
                f'{split}: {len(missing_labels)} image(s) missing label files '
                f'(first: {missing_labels[0]}).'
            )
        if orphan_labels:
            warnings.append(
                f'{split}: {len(orphan_labels)} label file(s) without matching image '
                f'(first: {orphan_labels[0]}).'
            )

        bad_label_lines = 0
        bad_class_ids = 0
        box_count = 0
        for lbl_path in labels:
            lines = lbl_path.read_text(encoding='utf-8', errors='replace').splitlines()
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) < 5:
                    bad_label_lines += 1
                    continue
                try:
                    cls_id = int(parts[0])
                    coords = [float(v) for v in parts[1:5]]
                except ValueError:
                    bad_label_lines += 1
                    continue

                if num_classes and not (0 <= cls_id < num_classes):
                    bad_class_ids += 1
                if any(c < 0.0 or c > 1.0 for c in coords):
                    bad_label_lines += 1
                box_count += 1

        if bad_label_lines:
            errors.append(f'{split}: {bad_label_lines} malformed YOLO annotation line(s).')
        if bad_class_ids:
            errors.append(f'{split}: {bad_class_ids} annotation(s) with out-of-range class ID.')

        corrupt_images = 0
        if check_all_images:
            for img_path in images:
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                except (UnidentifiedImageError, OSError, ValueError):
                    corrupt_images += 1
            if corrupt_images:
                errors.append(f'{split}: {corrupt_images} corrupted/unreadable image(s).')

        stats[split] = {
            'images': len(images),
            'labels': len(labels),
            'boxes': box_count,
            'missing_labels': len(missing_labels),
            'corrupt_images': corrupt_images,
        }

    return {
        'valid': len(errors) == 0,
        'dataset_dir': str(dataset_dir),
        'errors': errors,
        'warnings': warnings,
        'stats': stats,
    }


def main():
    parser = argparse.ArgumentParser(description='Validate YOLOv8 fruit detection dataset.')
    parser.add_argument(
        '--dataset',
        type=Path,
        default=DEFAULT_YOLO_DATASET,
        help='Path to YOLO dataset root containing data.yaml',
    )
    parser.add_argument(
        '--skip-image-decode',
        action='store_true',
        help='Skip PIL verify pass over all images (faster structural check).',
    )
    args = parser.parse_args()

    report = validate_yolo_dataset(
        dataset_dir=args.dataset,
        check_all_images=not args.skip_image_decode,
    )
    print(json.dumps(report, indent=2))
    if not report['valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
