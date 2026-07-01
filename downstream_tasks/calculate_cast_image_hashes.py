import os
import hashlib
import csv
from pathlib import Path
from tqdm import tqdm

# ---------- configurable "arguments" ----------
ROOT_DIR = Path("")                                                     # folder to scan
NAME_SUBSTRING = "WRI"                                                  # only hash files whose name contains this
OUTPUT_CSV = Path("")                                                   # where to store results
RECURSIVE = True                                                        # set False to avoid walking subdirectories
CHUNK_SIZE = 8192                                                       # bytes per read when hashing
# --------------------------------------------


def compute_md5(file_path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute MD5 hex digest of a file."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def iter_files(root: Path, recursive: bool = True):
    """Yield file paths under root."""
    if recursive:
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                yield Path(dirpath) / name
    else:
        for entry in root.iterdir():
            if entry.is_file():
                yield entry


def main():
    all_files = [p for p in iter_files(ROOT_DIR, RECURSIVE)]
    records = []

    for path in tqdm(all_files, desc="Hashing files"):
        if NAME_SUBSTRING in path.name:
            md5_hex = compute_md5(path)
            records.append(
                {
                    "file_path": str(path.resolve()),
                    "file_name": path.name,
                    "md5": md5_hex,
                }
            )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["file_path", "file_name", "md5"]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
