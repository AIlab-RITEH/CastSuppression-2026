import pandas as pd
import pathlib
import shutil
import cv2
import os
from sklearn.model_selection import train_test_split
from config.config import random_state
import imutils


# Constants
CSV_PATH = \
"downstream_tasks/grazpedwri_cast_combined_dataset/Pure_dataset/pure_dataset.csv"
DATASET_ROOT = pathlib.Path(
    "downstream_tasks/grazpedwri_cast_combined_dataset/Pure_dataset/pure_yolo_dataset"
)

from config.config import project_dir

OSTEOPENIA_IMAGES_FOLDER = pathlib.Path(os.environ.get('OSTEOPENIA_IMAGES_FOLDER', os.path.join(project_dir, "..", "external_datasets", "osteopenia", "dataset", "images")))
IMG_SIZE = 256
N_TRAIN = 15327
N_VAL = 4000
N_TEST = 1000


IMAGES_COL = "image_path"
LABELS_COL = "label_path"
FILESTEM_COL = "filestem"
EXT_IMG = ".png"
EXT_LBL = ".txt"


def main():
    # Read and validate
    df = pd.read_csv(CSV_PATH, index_col=0)
    assert len(df) == N_TRAIN + N_VAL + N_TEST, f"Not enough rows. SUM = {N_TRAIN + N_VAL + N_TEST}. ROW count = {len(df)}"
    print(DATASET_ROOT)

    # Set random seeds for reproducibility
    pd.core.common.random_state = random_state

    # Create dataset folders
    for split in ["train", "val", "test"]:
        (DATASET_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    # Split data with fixed seed
    df["cast"] = df["cast"].fillna(0).astype(int)

    train_df, temp_df = train_test_split(
        df,
        train_size=N_TRAIN,
        random_state=random_state,
        stratify=df["cast"],
    )

    val_df, test_df = train_test_split(
        temp_df,
        train_size=N_VAL,
        random_state=random_state,
        stratify=temp_df["cast"],
    )

    splits = [("train", train_df), ("val", val_df), ("test", test_df)]

    # Copy files for each split
    for split_name, split_df in splits:
        print(f"Processing {split_name}: {len(split_df)} samples")

        for _, row in split_df.iterrows():
            filestem = row[FILESTEM_COL]

            # Copy image (as grayscale)
            src_img_path = str(pathlib.Path(row[IMAGES_COL]))
            src_img = cv2.imread(src_img_path, cv2.IMREAD_GRAYSCALE)

            if row["cast"] == 1 and "fake_nocast" in row["image_path"]:
                org_img_path = str(OSTEOPENIA_IMAGES_FOLDER / f"{filestem}{EXT_IMG}")  
                org_img = cv2.imread(org_img_path, cv2.IMREAD_GRAYSCALE)  
                org_img = imutils.resize(org_img, height=IMG_SIZE)
                target_w = org_img.shape[1]
                left = 128 - target_w // 2
                right = left + target_w
                src_img = src_img[:, left:right]
                dst_img_path = str(DATASET_ROOT / split_name / "images" / f"cast_suppressed_{filestem}{EXT_IMG}")
            else:
                src_img = imutils.resize(src_img, height=IMG_SIZE)
                if row["cast"] == 1:
                    dst_img_path = str(DATASET_ROOT / split_name / "images" / f"cast_{filestem}{EXT_IMG}")
                else:
                    dst_img_path = str(DATASET_ROOT / split_name / "images" / f"{filestem}{EXT_IMG}")

            cv2.imwrite(dst_img_path, src_img)            

            # Copy label
            src_lbl = pathlib.Path(row[LABELS_COL])
            dst_lbl = DATASET_ROOT / split_name / "labels" / f"{filestem}{EXT_LBL}"
            shutil.copy2(src_lbl, dst_lbl)

    print("YOLO dataset created!")
    print(f"Structure: {DATASET_ROOT}/")
    print(f"  ├── train/images/")
    print(f"  ├── train/labels/")
    print(f"  ├── val/images/")
    print(f"  └── test/images/")


if __name__ == "__main__":
    main()
