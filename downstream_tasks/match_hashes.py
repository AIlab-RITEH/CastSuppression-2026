import pandas as pd
from pathlib import Path

CSV_1 = Path("downstream_tasks/hashes/cast_hashes.csv")
CSV_2 = Path("downstream_tasks/hashes/grazpedwri_hashes.csv")
OUTPUT_CSV = Path("downstream_tasks/match_results/hash_matches.csv")

def main():
    # Load CSVs
    df1 = pd.read_csv(CSV_1)
    df2 = pd.read_csv(CSV_2)

    # Inner merge on md5 -> only matching md5 rows remain
    # suffixes prevent column naming conflicts
    merged = df1.merge(df2, on="md5", how="inner", suffixes=("_1", "_2"))

    # Keep only needed columns (optional)
    merged = merged[[
        "md5",
        "file_path_1", "file_name_1",
        "file_path_2", "file_name_2"
    ]]

    if merged.empty:
        print("No matching hashes found.")
        return

    merged = merged.rename(columns={
        "file_path_1": "cast_file_path",
        "file_name_1": "cast_file_name",
        "file_path_2": "grazpedwri_file_path",
        "file_name_2": "grazpedwri_file_name",
        })

    # Save output
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_CSV, index=False)

    print(f"Saved {len(merged)} matches to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
