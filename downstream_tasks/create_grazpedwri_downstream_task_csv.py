import os
from pathlib import Path
import pandas as pd
import re
from config.config import project_dir


# ---------- configurable "arguments" ----------
MODEL_NAME = "CycleDiffusion"
MODEL_FOLDER = f"{MODEL_NAME}/generated_images/epoch_200/checkpoint_1_Tes=100"
INPUT_CSV = Path(os.path.join(project_dir, "..", "external_datasets", "osteopenia", "dataset", "dataset.csv"))       # CSV with 'cast' and 'filestem'
OUTPUT_CSV = Path(f"downstream_tasks/grazpedwri_cast_removed_dataset/{MODEL_NAME}/checkpoint_1_Tes=100/{MODEL_NAME}-Tes=100_grazpedwri_cast_removal_dataset.csv")       # where to store results
PARENT_FOLDER = Path(os.path.join(project_dir, "..", "external_datasets", "osteopenia", "dataset", "images")) # folder where the PNGs live
MODEL_GEN_IMAGES_FOLDER = Path(os.path.join(project_dir, "downstream_tasks", "grazpedwri_cast_removed_images", MODEL_FOLDER))
CAST_COLUMN = "cast"                                           # column to filter on
FILESTEM_COLUMN = "filestem"                                   # column with name without .png
CAST_VALUE = 1                                                 # keep rows where cast == 1
EXTENSION = ".png"                                             # image extension to append
# ---------------------------------------------

def remove_fake_nocast(filename):
    pattern = r'\d+_fake_nocast_'
    return re.sub(pattern, '', filename)

def main():
    df = pd.read_csv(INPUT_CSV)

    # basic column checks
    for col in (CAST_COLUMN, FILESTEM_COLUMN):
        if col not in df.columns:
            raise ValueError(f"CSV must contain '{col}' column")

    cast_df = df[df[CAST_COLUMN] == CAST_VALUE].copy()
    nocast_df = df[df[CAST_COLUMN] != CAST_VALUE]

    nocast_df.loc[:, "image_path"] = nocast_df[FILESTEM_COLUMN].apply(
        lambda stem: PARENT_FOLDER / f"{stem}{EXTENSION}"
    )

    generated_files = []
    for folder in os.listdir(MODEL_GEN_IMAGES_FOLDER):
        batch_path = os.path.join(MODEL_GEN_IMAGES_FOLDER, folder)
        for name in os.listdir(batch_path):
            if "fake_nocast" in name:
                filestem = remove_fake_nocast(name)
                generated_files.append((filestem[:-4], os.path.join(batch_path, name)))

    cast_file_to_path = dict(generated_files)
    cast_df["image_path"] = cast_df[FILESTEM_COLUMN].map(cast_file_to_path)

    df = pd.concat([nocast_df, cast_df], ignore_index=True, sort=False)

    for i in range(len(df)):
        if df.iloc[i]["cast"] == CAST_VALUE:
            assert remove_fake_nocast(str(df.iloc[i]["image_path"]).split("/")[-1])[:-4] == str(df.iloc[i]["filestem"])
        else:
            assert str(df.iloc[i]["image_path"]).split("/")[-1][:-4] == str(df.iloc[i]["filestem"])
    
    print("TESTS PASSED")

    df.to_csv(OUTPUT_CSV)

    print("CSV_SAVED")


if __name__ == "__main__":
    main()
