import pandas as pd
from pathlib import Path

# -------- paths --------
MASTER_CSV = Path("downstream_tasks/match_results/hash_matches.csv")  
SPLIT_CSV_NAME  = Path("nocast_test_dataset")
SPLIT_CSV  = Path(f"dataset/{SPLIT_CSV_NAME}.csv")                    
OUTPUT_CSV = Path(f"downstream_tasks/removed_data_leak_dataset/{SPLIT_CSV_NAME}_without_grazpedwri.csv")
# -----------------------


def main():
    # Load CSVs
    df_hash_matches_csv = pd.read_csv(MASTER_CSV)
    df_dataset_split  = pd.read_csv(SPLIT_CSV)

    # Ensure appropriate columns exists
    if "cast_file_path" not in df_hash_matches_csv.columns:
        raise ValueError("cast_file_path column missing in master CSV")
    if "image_path" not in df_dataset_split.columns:
        raise ValueError("image_path column missing in split CSV")

    # Convert split paths to a set for fast lookup
    master_paths = set(df_hash_matches_csv["cast_file_path"])

    # Keep only rows NOT present in train/val/test
    filtered = df_dataset_split[~df_dataset_split["image_path"].isin(master_paths)]

    # Save result
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(OUTPUT_CSV, index=False)

    print(f"Original rows : {len(df_dataset_split)}")
    print(f"Removed rows  : {len(df_dataset_split) - len(filtered)}")
    print(f"Remaining     : {len(filtered)}")
    print(f"Saved to      : {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
