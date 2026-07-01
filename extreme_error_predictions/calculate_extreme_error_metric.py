import pandas as pd
import os

# ---- constants ----
MODEL_NAME = "CFM"
INPUT_CSV_PATH = f"extreme_error_predictions/{MODEL_NAME}_predictions.csv"
OUTPUT_PER_ROW_CSV_PATH = f"extreme_error_predictions/extreme_error_metric/{MODEL_NAME}/{MODEL_NAME}_file_with_flags.csv"
OUTPUT_SUMMARY_CSV_PATH = f"extreme_error_predictions/extreme_error_metric/{MODEL_NAME}/{MODEL_NAME}_summary.csv"

GT_COL = "region_gt"
REAL_COL = "real_cast_pred_class_name"
FAKE_COL = "fake_nocast_pred_class_name"


def main() -> None:
    df = pd.read_csv(INPUT_CSV_PATH)

    os.makedirs(os.path.dirname(OUTPUT_PER_ROW_CSV_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(OUTPUT_SUMMARY_CSV_PATH), exist_ok=True)

    # Per-row flags
    df["real_matches_gt"] = df[REAL_COL] == df[GT_COL]
    df["fake_matches_real"] = df[FAKE_COL] == df[REAL_COL]
    df["all_three_match"] = df["real_matches_gt"] & df["fake_matches_real"]

    # Write per-row output
    df.to_csv(OUTPUT_PER_ROW_CSV_PATH, index=False)

    total_rows = len(df)

    if total_rows == 0:
        summary = pd.DataFrame([{
            "total_rows": 0,
            "real_matches_gt_count": 0,
            "real_matches_gt_pct": 0.0,
            "fake_matches_real_count": 0,
            "fake_matches_real_pct": 0.0,
            "all_three_match_count": 0,
            "all_three_match_pct": 0.0,
        }])
        summary.to_csv(OUTPUT_SUMMARY_CSV_PATH, index=False)
        print("Input CSV is empty.")
        return

    real_matches_gt_count = int(df["real_matches_gt"].sum())
    fake_matches_real_count = int(df["fake_matches_real"].sum())
    all_three_match_count = int(df["all_three_match"].sum())

    summary = pd.DataFrame([{
        "total_rows": total_rows,
        "real_matches_gt_count": real_matches_gt_count,
        "real_matches_gt_pct": (real_matches_gt_count / total_rows) * 100.0,
        "fake_matches_real_count": fake_matches_real_count,
        "fake_matches_real_pct": (fake_matches_real_count / total_rows) * 100.0,
        "all_three_match_count": all_three_match_count,
        "all_three_match_pct": (all_three_match_count / total_rows) * 100.0,
    }])

    summary.to_csv(OUTPUT_SUMMARY_CSV_PATH, index=False)

    print(f"Wrote per-row results to: {OUTPUT_PER_ROW_CSV_PATH}")
    print(f"Wrote summary to: {OUTPUT_SUMMARY_CSV_PATH}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()