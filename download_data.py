"""Download GTSRB via kagglehub and copy Train/, Test/, Test.csv into ./data."""

import shutil
from pathlib import Path

import kagglehub

from common import DATA_DIR, TRAIN_DIR, TEST_DIR, TEST_CSV, NUM_CLASSES


def main() -> None:
    src = Path(kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"))
    print(f"Downloaded to cache: {src}")

    DATA_DIR.mkdir(exist_ok=True)
    for name, dst in [("Train", TRAIN_DIR), ("Test", TEST_DIR)]:
        if dst.exists():
            print(f"{dst} already exists, skipping copy")
            continue
        print(f"Copying {name} ...")
        shutil.copytree(src / name, dst)
    if not TEST_CSV.exists():
        shutil.copy2(src / "Test.csv", TEST_CSV)

    print("\nPer-class training image counts:")
    total = 0
    for class_id in range(NUM_CLASSES):
        count = len(list((TRAIN_DIR / str(class_id)).glob("*.png")))
        total += count
        print(f"  class {class_id:2d}: {count:5d}")
    test_count = sum(1 for _ in open(TEST_CSV)) - 1
    print(f"\nTotal train images: {total}")
    print(f"Test images (Test.csv rows): {test_count}")


if __name__ == "__main__":
    main()
