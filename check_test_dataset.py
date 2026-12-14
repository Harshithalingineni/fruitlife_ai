
from pathlib import Path

TEST_DIR = Path("dataset/test")

extensions = {".jpg", ".jpeg", ".png"}

total_images = 0

print("\n===== TEST DATASET SUMMARY =====\n")

for fruit_dir in sorted(TEST_DIR.iterdir()):
    if not fruit_dir.is_dir():
        continue

    fruit_total = 0
    print(f"\nFruit: {fruit_dir.name}")

    for stage_dir in sorted(fruit_dir.iterdir()):
        if not stage_dir.is_dir():
            continue

        count = sum(
            1 for image in stage_dir.rglob("*")
            if image.is_file() and image.suffix.lower() in extensions
        )

        print(f"  {stage_dir.name}: {count} images")

        fruit_total += count

    print(f"  Total: {fruit_total}")
    total_images += fruit_total

print("\nTotal test images:", total_images)
