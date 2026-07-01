from pathlib import Path
import pandas as pd

# ---------- configurable "arguments" ----------
HASH_MATCHES_CSV = Path("downstream_tasks/match_results/hash_matches.csv")              
OTHER_CSV_NAME  = Path("cast_test_dataset_without_grazpedwri")
OTHER_CSV = Path(f"downstream_tasks/removed_grazpedwri_dataset/{OTHER_CSV_NAME}.csv")
#OTHER_CSV = Path(f"dataset/{OTHER_CSV_NAME}.csv")
OUTPUT_CSV = Path("downstream_tasks/match_results/test.csv")        

# which columns to compare
# left: columns in hash_matches.csv
# right: column in OTHER_CSV
LEFT_PATH_COL = "cast_file_path"                 # e.g. from hash_matches
RIGHT_PATH_COL = "image_path"                    # e.g. from other CSV
# --------------------------------------------


def main():
    df_matches = pd.read_csv(HASH_MATCHES_CSV)
    df_other = pd.read_csv(OTHER_CSV)

    if LEFT_PATH_COL not in df_matches.columns:
        raise ValueError(f"{LEFT_PATH_COL!r} not in {HASH_MATCHES_CSV}")
    if RIGHT_PATH_COL not in df_other.columns:
        raise ValueError(f"{RIGHT_PATH_COL!r} not in {OTHER_CSV}")

    # Inner join on the path columns (different names)
    merged = df_matches.merge(
        df_other,
        how="inner",
        left_on=LEFT_PATH_COL,
        right_on=RIGHT_PATH_COL,
        suffixes=("_matches", "_other"),
    )

    if merged.empty:
        print("No matching file paths found.")
        return

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(merged)} path matches to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
