import json
import pandas as pd

# ==== CONFIGURATION (set these paths) ====
JSON_FILE_NAME = "test_better_latent_similarity_paired_data_k_500_l2_v2"
JSON_INPUT_PATH = f"dataset/{JSON_FILE_NAME}.json"      # your big JSON file
CSV_PATH = "downstream_tasks/match_results/hash_matches.csv"              # your CSV file
JSON_OUTPUT_PATH = f"downstream_tasks/sanitized_dataset/sanitized_{JSON_FILE_NAME}.json"   # where to save filtered JSON


def main():
    # Load CSV and collect all cast_file_path values
    df = pd.read_csv(CSV_PATH)
    cast_paths = set(df["cast_file_path"].astype(str))

    # Load JSON
    with open(JSON_INPUT_PATH, "r") as f:
        data = json.load(f)

    # Filter: keep only entries whose image_path is NOT in cast_file_path
    filtered = {
        key: obj
        for key, obj in data.items()
        if str(obj.get("image_path", "")) not in cast_paths
    }

    print(f"Found and excluded {len(data.keys()) - len(filtered.keys())} paths")

    # Save filtered JSON
    with open(JSON_OUTPUT_PATH, "w") as f:
        json.dump(filtered, f, indent=4)


if __name__ == "__main__":
    main()