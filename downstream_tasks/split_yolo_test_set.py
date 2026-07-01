from pathlib import Path
import shutil

import pandas as pd


# -------------------------
# Constants
# -------------------------
CSV_PATH = Path("downstream_tasks/grazpedwri_cast_combined_dataset/Pure_dataset/pure_dataset.csv")
ROOT_FOLDER = Path("downstream_tasks/grazpedwri_cast_combined_dataset/Pure_dataset/pure_yolo_dataset/test")
OUTPUT_FOLDER = Path("downstream_tasks/grazpedwri_cast_combined_dataset/Pure_dataset/pure_yolo_dataset/test_split")

IMAGES_DIR_NAME = "images"
LABELS_DIR_NAME = "labels"

CSV_STEM_COLUMN = "filestem"
CSV_CAST_COLUMN = "cast"

CAST_SPLIT_DIR_NAME = "cast_split"
NOCAST_SPLIT_DIR_NAME = "nocast_split"

OUTPUT_IMAGES_DIR_NAME = "images"
OUTPUT_LABELS_DIR_NAME = "labels"


def is_cast_one(value) -> bool:
    """
    Returns True only when cast is 1.
    Handles NaN, empty strings, and 1.0 cleanly.
    """
    return pd.to_numeric(value, errors="coerce") == 1


def main():
    images_dir = ROOT_FOLDER / IMAGES_DIR_NAME
    labels_dir = ROOT_FOLDER / LABELS_DIR_NAME

    cast_images_dir = OUTPUT_FOLDER / CAST_SPLIT_DIR_NAME / OUTPUT_IMAGES_DIR_NAME
    cast_labels_dir = OUTPUT_FOLDER / CAST_SPLIT_DIR_NAME / OUTPUT_LABELS_DIR_NAME

    nocast_images_dir = OUTPUT_FOLDER / NOCAST_SPLIT_DIR_NAME / OUTPUT_IMAGES_DIR_NAME
    nocast_labels_dir = OUTPUT_FOLDER / NOCAST_SPLIT_DIR_NAME / OUTPUT_LABELS_DIR_NAME

    cast_images_dir.mkdir(parents=True, exist_ok=True)
    cast_labels_dir.mkdir(parents=True, exist_ok=True)
    nocast_images_dir.mkdir(parents=True, exist_ok=True)
    nocast_labels_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)

    required_columns = {CSV_STEM_COLUMN, CSV_CAST_COLUMN}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df["_stem_norm"] = df[CSV_STEM_COLUMN].astype(str).str.strip().str.lower()
    df["_cast_is_one"] = pd.to_numeric(df[CSV_CAST_COLUMN], errors="coerce").eq(1)

    # One row per stem, keeping the first occurrence
    lookup_df = df.drop_duplicates(subset=["_stem_norm"], keep="first").copy()
    lookup = {
        row["_stem_norm"]: row
        for _, row in lookup_df.iterrows()
        if row["_stem_norm"] and row["_stem_norm"] != "nan"
    }

    image_files = [
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    ]

    copied_cast = 0
    copied_nocast = 0
    skipped_no_csv_match = 0
    skipped_missing_label = 0

    for image_path in image_files:
        stem = image_path.stem.lower()
        row = lookup.get(stem)

        if row is None:
            skipped_no_csv_match += 1
            continue

        is_cast = bool(row["_cast_is_one"])

        # Prefer label_path from CSV if it exists; otherwise fall back to ROOT_FOLDER/labels/<stem>.txt
        if "label_path" in df.columns and pd.notna(row.get("label_path")):
            label_path = Path(str(row["label_path"]))
        else:
            label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            print(f"Warning: missing label for {image_path.name}: {label_path}")
            skipped_missing_label += 1
            continue

        if is_cast:
            shutil.copy2(image_path, cast_images_dir / image_path.name)
            shutil.copy2(label_path, cast_labels_dir / label_path.name)
            copied_cast += 1
        else:
            shutil.copy2(image_path, nocast_images_dir / image_path.name)
            shutil.copy2(label_path, nocast_labels_dir / label_path.name)
            copied_nocast += 1

    print("Done.")
    print(f"Copied to cast_split: {copied_cast}")
    print(f"Copied to nocast_split: {copied_nocast}")
    print(f"Skipped because no CSV match: {skipped_no_csv_match}")
    print(f"Skipped because missing label: {skipped_missing_label}")


if __name__ == "__main__":
    main()