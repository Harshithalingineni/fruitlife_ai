"""Safe extractor and validator for the Kaggle Fruit Detection YOLOv8 dataset.

Source dataset:
    https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection

Usage:
    # Option A: Extract a ZIP archive you downloaded from Kaggle
    python -m training.setup_yolo_dataset --zip C:\\path\\to\\archive.zip

    # Option B: Download via Kaggle CLI (requires ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)
    python -m training.setup_yolo_dataset --download
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from training.validate_yolo_dataset import validate_yolo_dataset

BASE_DIR = Path(__file__).resolve().parents[1]
TARGET_DIR = BASE_DIR / 'dataset' / 'yolo_fruits'
KAGGLE_SLUG = 'lakshaytyagi01/fruit-detection'


def _locate_dataset_root(extracted_dir: Path) -> Path | None:
    """Find the directory containing data.yaml inside an extracted archive."""
    if (extracted_dir / 'data.yaml').is_file():
        return extracted_dir
    for candidate in extracted_dir.rglob('data.yaml'):
        if candidate.is_file():
            return candidate.parent
    return None


def _normalize_data_yaml(dataset_root: Path):
    """Ensure train/val/test paths in data.yaml resolve cleanly relative to dataset_root."""
    yaml_path = dataset_root / 'data.yaml'
    if not yaml_path.is_file():
        return
    lines = yaml_path.read_text(encoding='utf-8').splitlines()
    updated = []
    replacements = {
        'train:': 'train: train/images',
        'val:': 'val: valid/images',
        'test:': 'test: test/images',
    }
    for line in lines:
        stripped = line.strip()
        replaced = False
        for prefix, target_val in replacements.items():
            if stripped.startswith(prefix):
                updated.append(target_val)
                replaced = True
                break
        if not replaced:
            updated.append(line)
    yaml_path.write_text('\n'.join(updated) + '\n', encoding='utf-8')


def extract_and_validate_zip(zip_path: Path, target_dir: Path = TARGET_DIR) -> dict:
    """Verify ZIP integrity, extract cleanly into dataset/yolo_fruits/, and validate."""
    if not zip_path.is_file():
        raise FileNotFoundError(f'ZIP file not found: {zip_path}')

    if not zipfile.is_zipfile(zip_path):
        raise ValueError(
            f'"{zip_path}" is not a valid complete ZIP archive (missing ZIP central directory). '
            'The download may be truncated or an HTML login page. Please re-download the complete archive from Kaggle.'
        )

    tmp_extract = Path(tempfile.mkdtemp(prefix='yolo_extract_'))
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise ValueError(f'Corrupted archive entry detected: {bad_member}')
            zf.extractall(tmp_extract)

        root = _locate_dataset_root(tmp_extract)
        if root is None:
            raise ValueError('Could not locate data.yaml inside extracted archive.')

        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root, target_dir)
        _normalize_data_yaml(target_dir)

        report = validate_yolo_dataset(target_dir, check_all_images=True)
        if not report['valid']:
            # Do not leave an invalid dataset in place as if it were valid
            shutil.rmtree(target_dir, ignore_errors=True)
        return report
    finally:
        shutil.rmtree(tmp_extract, ignore_errors=True)


def download_with_kaggle_cli(dest_dir: Path) -> Path:
    """Download dataset ZIP using official Kaggle CLI if installed and configured."""
    kaggle_exe = shutil.which('kaggle')
    if not kaggle_exe:
        raise RuntimeError(
            'Kaggle CLI ("kaggle") is not installed in this environment. '
            'Download the dataset manually from https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection '
            'and run: python -m training.setup_yolo_dataset --zip C:\\path\\to\\archive.zip'
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [kaggle_exe, 'datasets', 'download', '-d', KAGGLE_SLUG, '-p', str(dest_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'Kaggle download failed: {res.stderr or res.stdout}')

    zips = sorted(dest_dir.glob('*.zip'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise FileNotFoundError('Kaggle download finished but no .zip file was found.')
    return zips[0]


def main():
    parser = argparse.ArgumentParser(description='Setup and validate Kaggle Fruit Detection YOLOv8 dataset.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--zip', type=Path, help='Path to downloaded Kaggle dataset ZIP archive.')
    group.add_argument('--download', action='store_true', help='Download via Kaggle CLI (requires API credentials).')
    args = parser.parse_args()

    try:
        if args.download:
            tmp_dl = Path(tempfile.mkdtemp(prefix='kaggle_dl_'))
            try:
                zip_path = download_with_kaggle_cli(tmp_dl)
                report = extract_and_validate_zip(zip_path)
            finally:
                shutil.rmtree(tmp_dl, ignore_errors=True)
        else:
            report = extract_and_validate_zip(args.zip)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f'ERROR: {exc}')
        raise SystemExit(1)

    print(json.dumps(report, indent=2))
    if not report['valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
