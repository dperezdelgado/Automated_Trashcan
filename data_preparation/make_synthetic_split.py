from pathlib import Path
import csv
import random
import shutil

# Project paths
BASE = Path(__file__).resolve().parents[1]
DATASET = BASE / "data" / "raw" / "synthetic_outdoor_waste" / "SynWasteNet"

IMAGE_DIR = DATASET / "images"
LABEL_DIR = DATASET / "labels"
OUTPUT_DIR = DATASET / "verified_splits"

SEED = 42
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def main():
    random.seed(SEED)

    images = sorted(IMAGE_DIR.glob("*.jpg"))

    if not images:
        raise RuntimeError("No source images found.")

    # Verify image-label pairs
    pairs = []

    for image in images:
        label = LABEL_DIR / f"{image.stem}.txt"

        if not label.exists():
            raise RuntimeError(f"Missing label: {label.name}")

        pairs.append((image, label))

    labels = list(LABEL_DIR.glob("*.txt"))

    if len(labels) != len(images):
        raise RuntimeError("Image and label counts do not match.")

    # Deterministic shuffle
    random.shuffle(pairs)

    total = len(pairs)
    train_end = int(total * SPLIT_RATIOS["train"])
    val_end = train_end + int(total * SPLIT_RATIOS["val"])

    assignments = {
        "train": pairs[:train_end],
        "val": pairs[train_end:val_end],
        "test": pairs[val_end:],
    }

    manifest_path = OUTPUT_DIR / "split_manifest.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Label", "Split"])

        for split, split_pairs in assignments.items():
            image_out = OUTPUT_DIR / split / "images"
            label_out = OUTPUT_DIR / split / "labels"

            image_out.mkdir(parents=True, exist_ok=True)
            label_out.mkdir(parents=True, exist_ok=True)

            for image, label in split_pairs:
                shutil.copy2(image, image_out / image.name)
                shutil.copy2(label, label_out / label.name)

                writer.writerow([image.name, label.name, split])

            print(f"{split}: {len(split_pairs)} images")

    print(f"\nTotal: {total} images")
    print(f"Seed: {SEED}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
