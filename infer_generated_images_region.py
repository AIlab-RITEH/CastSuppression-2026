import re
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model.classifier_latent_encoder import ClassifierLatentEncoder
from config.config import region_classes
from data.image_loader import ImageLoader


RUN_DIR = Path("results/...")
GENERATED_IMGS_EPOCH = 1200
GENERATE_IMGS_CHECKPOINT = 1
CYCLEDIFFUSION_TES=100

CLASSIFIER_MODEL_DIR = Path("results/...")
CLASSIFIER_EPOCH = 52
CLASSIFIER_CHECKPOINT = 3
DEVICE = "cuda:0"

if "CycleDiffusion" not in str(RUN_DIR):
    IMAGES_ROOT = RUN_DIR / "generated_images" / f"epoch_{GENERATED_IMGS_EPOCH}" / f"checkpoint_{GENERATE_IMGS_CHECKPOINT}"
else:
    IMAGES_ROOT = RUN_DIR / "generated_images" / f"epoch_{GENERATED_IMGS_EPOCH}" / f"checkpoint_{GENERATE_IMGS_CHECKPOINT}_Tes={CYCLEDIFFUSION_TES}"

OUTPUT_CSV = Path("extreme_error_predictions/MODEL_predictions.csv")

BATCH_SIZE = 256
NUM_WORKERS = 8


def load_model(run_dir: Path, epoch: int, checkpoint: int, device: str):
    model = ClassifierLatentEncoder(
        config_json_path=str(run_dir / "model_config.json"),
        train=False,
        device=device,
    )
    model.load_models(
        str(run_dir),
        epoch,
        checkpoint,
    )
    model.eval_mode()
    return model


FILENAME_RE = re.compile(
    r"^(?P<sample_id>\d+)_(?P<variant>real_cast|fake_nocast)_(?P<region>.+)-(?P<projection>.+)\.png$"
)


def collect_image_metadata(root_folder: Path) -> pd.DataFrame:
    rows = []

    for path in root_folder.rglob("*.png"):
        match = FILENAME_RE.match(path.name)
        if match is None:
            continue

        rows.append(
            {
                "batch": path.parent.name,
                "sample_id": match.group("sample_id"),
                "variant": match.group("variant"),
                "region_gt": match.group("region"),
                "projection": match.group("projection"),
                "image_path": str(path),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No matching PNG files found under: {root_folder}")

    return df


def build_pairs_df(images_df: pd.DataFrame) -> pd.DataFrame:
    pairs = (
        images_df.pivot_table(
            index=["batch", "sample_id", "region_gt", "projection"],
            columns="variant",
            values="image_path",
            aggfunc="first",
        )
        .reset_index()
    )

    pairs = pairs.dropna(subset=["real_cast", "fake_nocast"]).reset_index(drop=True)
    return pairs


class ImageInferenceDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = list(image_paths)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = ImageLoader(image_path).get_image()
        return image, index


def run_inference():
    model = load_model(CLASSIFIER_MODEL_DIR, CLASSIFIER_EPOCH, CLASSIFIER_CHECKPOINT, DEVICE)

    idx_to_region = {i: region for i, region in enumerate(region_classes)}

    images_df = collect_image_metadata(IMAGES_ROOT)
    pairs_df = build_pairs_df(images_df)

    all_paths = pairs_df["real_cast"].tolist() + pairs_df["fake_nocast"].tolist()
    dataset = ImageInferenceDataset(all_paths)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    pred_class_ids = [None] * len(all_paths)
    pred_class_names = [None] * len(all_paths)
    pred_confidences = [None] * len(all_paths)

    with torch.no_grad():
        for images, indices in tqdm(loader, desc="Inference", unit="batch"):
            images = images.to(DEVICE, non_blocking=True)

            logits = model.classifier(images)
            probs = torch.softmax(logits, dim=1)

            batch_pred_ids = torch.argmax(probs, dim=1)
            batch_confidences, _ = torch.max(probs, dim=1)

            for i, pred_id, conf in zip(
                indices.tolist(),
                batch_pred_ids.cpu().tolist(),
                batch_confidences.cpu().tolist(),
            ):
                pred_class_ids[i] = pred_id
                pred_class_names[i] = idx_to_region[pred_id]
                pred_confidences[i] = conf

    pred_df = pd.DataFrame(
        {
            "image_path": all_paths,
            "pred_class_id": pred_class_ids,
            "pred_class_name": pred_class_names,
            "pred_confidence": pred_confidences,
        }
    )

    pred_lookup = pred_df.set_index("image_path").to_dict(orient="index")

    pairs_df["real_cast_pred_class_id"] = pairs_df["real_cast"].map(lambda p: pred_lookup[p]["pred_class_id"])
    pairs_df["real_cast_pred_class_name"] = pairs_df["real_cast"].map(lambda p: pred_lookup[p]["pred_class_name"])
    pairs_df["real_cast_pred_confidence"] = pairs_df["real_cast"].map(lambda p: pred_lookup[p]["pred_confidence"])

    pairs_df["fake_nocast_pred_class_id"] = pairs_df["fake_nocast"].map(lambda p: pred_lookup[p]["pred_class_id"])
    pairs_df["fake_nocast_pred_class_name"] = pairs_df["fake_nocast"].map(lambda p: pred_lookup[p]["pred_class_name"])
    pairs_df["fake_nocast_pred_confidence"] = pairs_df["fake_nocast"].map(lambda p: pred_lookup[p]["pred_confidence"])

    pairs_df = pairs_df.drop(columns=["real_cast", "fake_nocast"])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pairs_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved predictions to: {OUTPUT_CSV}")


if __name__ == "__main__":
    run_inference()