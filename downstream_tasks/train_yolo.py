import pathlib
from ultralytics import YOLO
from config.config import random_state, project_dir
import pandas as pd
import os
import numpy as np

# Constants
MODEL_ROOT_FOLDER = pathlib.Path("downstream_tasks/grazpedwri_cast_combined_dataset/CycleDiffusion/checkpoint_1_Tes=100")
DATASET_ROOT = MODEL_ROOT_FOLDER / "Tes100_yolo_dataset"
DATA_YAML_PATH = MODEL_ROOT_FOLDER / "dataset.yaml"
RESULTS_DIR = pathlib.Path(os.path.join(project_dir, "downstream_tasks", "yolo_combined_training_results"))

MODEL = "yolo11m"  # n=nano, s=small, m=medium, l=large, x=xl
EPOCHS = 50
IMG_SIZE = 256
BATCH_SIZE = 32
WORKERS = 8
RUN_NAME = "Tes100"
DEVICE = "2"

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_YAML_PATH.exists():
        raise FileNotFoundError(f"Missing dataset YAML: {DATA_YAML_PATH}")

    # Use absolute path to avoid any relative-path surprises
    data_yaml = str(DATA_YAML_PATH.resolve())

    # Load pretrained model
    model = YOLO(f"downstream_tasks/yolo_pretrained/{MODEL}.pt")

    # Train
    model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        project=str(RESULTS_DIR),
        name=RUN_NAME,
        save=True,
        plots=True,
        patience=20,
        device=DEVICE,
        seed=random_state,
        verbose=True,
    )

    # Evaluate on test split
    metrics = model.val(
        data=data_yaml,
        split="test",
        imgsz=IMG_SIZE,
        project=str(RESULTS_DIR),
        seed=random_state,
        verbose=True,
        plots=True,
    )

    rows = []
    cls_ids = metrics.box.ap_class_index
    names = metrics.names

    for cls_id, cls_name in names.items():
        if cls_id in cls_ids:
            j = list(cls_ids).index(cls_id)
            precision = metrics.box.p[j]
            recall = metrics.box.r[j]

            map50 = (
                metrics.box.map50[j]
                if hasattr(metrics.box.map50, "__len__")
                else metrics.box.map50
            )
            map5095 = (
                metrics.box.map[j]
                if hasattr(metrics.box.map, "__len__")
                else metrics.box.map
            )
        else:
            precision = recall = map50 = map5095 = np.nan

        rows.append({
            "class": cls_name,
            "precision": precision,
            "recall": recall,
            "mAP50": map50,
            "mAP50-95": map5095,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "val_per_class_metrics.csv"), index=False)

    # Export model
    model.export(format="onnx")

    print(f"Results saved to: {RESULTS_DIR / RUN_NAME}")
    print(f"Best model: {RESULTS_DIR / RUN_NAME / 'weights' / 'best.pt'}")

if __name__ == "__main__":
    main()
