import pathlib
import os
import numpy as np
import pandas as pd
from ultralytics import YOLO
from config.config import random_state, project_dir

TRAINING_RESULTS_DIR = pathlib.Path(os.path.join(project_dir, "downstream_tasks", "yolo_combined_training_results"))
TEST_RESULTS_DIR = pathlib.Path(os.path.join(project_dir, "downstream_tasks", "yolo_combined_split_test_results"))

CAST_SPLIT = "nocast"
# Paths (edit as needed)
DATA_YAML_PATH = pathlib.Path(
    f"downstream_tasks/grazpedwri_cast_combined_dataset/Pure_dataset/dataset_{CAST_SPLIT}_test.yaml"
)

# Point to a trained model checkpoint (best.pt)
WEIGHTS_PATH = pathlib.Path(os.path.join(TRAINING_RESULTS_DIR, "Tes100/weights/best.pt"))

MODEL_NAME = f"Tes100_{CAST_SPLIT}"
RESULTS_DIR = pathlib.Path(os.path.join(TEST_RESULTS_DIR, f"{MODEL_NAME}_Test"))

# Eval settings 
IMG_SIZE = 256
DEVICE = "1"
SPLIT = "test"  # assumes your dataset.yaml defines test:


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_YAML_PATH.exists():
        raise FileNotFoundError(f"Missing dataset YAML: {DATA_YAML_PATH}")

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Missing weights: {WEIGHTS_PATH}")

    data_yaml = str(DATA_YAML_PATH.resolve())

    # Load trained model
    model = YOLO(str(WEIGHTS_PATH))

    # Evaluate on requested split
    metrics = model.val(
        data=data_yaml,
        split=SPLIT,
        imgsz=IMG_SIZE,
        device=DEVICE,
        project=str(RESULTS_DIR),
        name=f"val_{SPLIT}",
        seed=random_state,
        verbose=True,
        plots=True,
    )

    rows = []

    metrics_box = metrics.box
    names = metrics.names

    cls_ids = metrics_box.ap_class_index
    cls_id_to_row = {cid: i for i, cid in enumerate(cls_ids)}

    # -------------------------
    # Per-class metrics
    # -------------------------
    for cls_id, cls_name in names.items():
        if cls_id in cls_id_to_row:
            i = cls_id_to_row[cls_id]

            precision = metrics_box.p[i]
            recall = metrics_box.r[i]
            map50 = metrics_box.ap50[i]     # per-class AP@0.5
            map5095 = metrics_box.ap[i]     # per-class AP@0.5:0.95
        else:
            precision = recall = map50 = map5095 = np.nan

        rows.append(
            {
                "class": cls_name,
                "precision": precision,
                "recall": recall,
                "mAP50": map50,
                "mAP50-95": map5095,
            }
        )

    # -------------------------
    # Overall metrics
    # -------------------------
    rows.append(
        {
            "class": "OVERALL",
            "precision": metrics_box.mp,
            "recall": metrics_box.mr,
            "mAP50": metrics_box.map50,
            "mAP50-95": metrics_box.map,
        }
    )


    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"{MODEL_NAME}_val_{SPLIT}_per_class_metrics.csv"
    df.to_csv(out_csv, index=False)

    # Optional: export to ONNX
    model.export(format="onnx")

    print(f"Saved CSV: {out_csv}")
    print(f"Results dir: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
