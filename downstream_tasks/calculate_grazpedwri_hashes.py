import hashlib
import csv
from pathlib import Path
from tqdm import tqdm
import pandas as pd

# ---------- configurable "arguments" ----------
INPUT_CSV = Path("")                                           # CSV with 'cast' and 'filestem'
OUTPUT_CSV = Path("")                                          # where to store results
PARENT_FOLDER = Path("")                                       # folder where the PNGs live
CHUNK_SIZE = 8192                                              # bytes per read when hashing
CAST_COLUMN = "cast"                                           # column to filter on
FILESTEM_COLUMN = "filestem"                                   # column with name without .png
CAST_VALUE = 1                                                 # keep rows where cast == 1
EXTENSION = ".png"                                             # image extension to append
# ---------------------------------------------


def compute_md5(file_path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute MD5 hex digest of a file."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    df = pd.read_csv(INPUT_CSV)

    for col in (CAST_COLUMN, FILESTEM_COLUMN):
        if col not in df.columns:
            raise ValueError(f"CSV must contain '{col}' column")

    if df.empty:
        print(f"No rows with {CAST_COLUMN} == {CAST_VALUE}; nothing to hash.")
        return

    records = []

    for _, row in tqdm(
        df.iterrows(),
        total=df.shape[0],
        desc="Hashing filtered files"
    ):
        filestem = str(row[FILESTEM_COLUMN])
        file_path = PARENT_FOLDER / f"{filestem}{EXTENSION}"

        if not file_path.is_file():
            continue

        md5_hex = compute_md5(file_path)
        records.append(
            {
                "file_path": str(file_path.resolve()),
                "file_name": file_path.name,
                "md5": md5_hex,
            }
        )

    if not records:
        print("No valid files to hash after filtering / existence check.")
        return

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["file_path", "file_name", "md5"]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} hashes to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
