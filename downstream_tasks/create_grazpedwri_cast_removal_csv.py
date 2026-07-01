import csv
from pathlib import Path
import pandas as pd


# ---------- configurable "arguments" ----------
INPUT_CSV = Path("")                                            # CSV with 'cast' and 'filestem'
OUTPUT_CSV = Path("")                                           # where to store results
PARENT_FOLDER = Path()                                          # folder where the PNGs live
CAST_COLUMN = "cast"                                            # column to filter on
FILESTEM_COLUMN = "filestem"                                    # column with name without .png
CAST_VALUE = 1                                                  # keep rows where cast == 1
EXTENSION = ".png"                                              # image extension to append
# ---------------------------------------------


def main():
    df = pd.read_csv(INPUT_CSV)

    # basic column checks
    for col in (CAST_COLUMN, FILESTEM_COLUMN):
        if col not in df.columns:
            raise ValueError(f"CSV must contain '{col}' column")

    # filter: cast == 1
    df = df[df[CAST_COLUMN] == CAST_VALUE].copy()

    if df.empty:
        print(f"No rows with {CAST_COLUMN} == {CAST_VALUE}; nothing to process.")
        return

    records = []

    for _, row in df.iterrows():
        filestem = str(row[FILESTEM_COLUMN])
        image_path = PARENT_FOLDER / f"{filestem}{EXTENSION}"
        records.append({"image_path": str(image_path.resolve())})

    if not records:
        print("No valid image paths after filtering.")
        return

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["image_path"]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} image paths to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
