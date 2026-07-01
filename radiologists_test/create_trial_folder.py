import re
import os
import json
import hashlib
import shutil
import json
import random
from config.config import random_state
from pathlib import Path
from PIL import Image

from config.config import results_dir, project_dir

# ================= CONFIGURATION =================
ROOT_FOLDER = Path(results_dir)
OUTPUT_ROOT = Path(os.path.join(project_dir, "radiologists_test", "trial_images"))

# Exactly two models, in the fixed order that must map to choice1/2.
MODELS = [
    "CycleGAN_similarity_unet_layers=4_2025-03-21_18:09",
    "CycleDiffusion_no_similarity_2025-03-31_11:48",
]

input_paths = []

HASH_METHOD = "md5"

# Optional: normalize sizes (set to None to just copy bytes as-is)
NORMALIZE_TO_SIZE = None #(256, 256)  # or None

# ================= CORE FUNCTIONS =================
def calculate_hash(file_path: Path) -> str:
    hasher = hashlib.new(HASH_METHOD)
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()

def parse_filename(filename: str) -> dict:
    pattern = r"(\d+)_(real|fake)_(cast|nocast)_([A-Z]+)-(.+)\.png"
    m = re.match(pattern, filename)
    if not m:
        raise ValueError(f"Invalid filename format: {filename}")
    return {
        "number": m.group(1),
        "type": m.group(2),
        "cast": m.group(3),
        "region": m.group(4),
        "projection": m.group(5),
    }

def find_fake_for_model(real_path: Path, model_name: str) -> Path:
    """
    1) Find the matching *_real_cast_REGION-PROJ.png inside that model folder by hash.
    2) From the matched real filename number, derive the corresponding fake_nocast file in the same batch folder.
    """
    real_info = parse_filename(real_path.name)
    real_hash = calculate_hash(real_path)

    model_dir = ROOT_FOLDER / model_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    search_pattern = f"*_real_cast_{real_info['region']}-{real_info['projection']}.png"
    if "CycleDiffusion" in model_name:
        candidates = model_dir.glob(f"generated_images/epoch_*/checkpoint_*_Tes=50/batch*/{search_pattern}")
    else:
        candidates = model_dir.glob(f"generated_images/epoch_*/checkpoint_*/batch*/{search_pattern}")

    for candidate_real in candidates:
        if calculate_hash(candidate_real) != real_hash:
            continue

        candidate_info = parse_filename(candidate_real.name)
        fake_name = f"{candidate_info['number']}_fake_nocast_{real_info['region']}-{real_info['projection']}.png"
        fake_path = candidate_real.parent / fake_name
        if fake_path.exists():
            return fake_path

        raise FileNotFoundError(f"Hash matched but fake missing: {fake_path}")

    raise FileNotFoundError(
        f"No hash-matching real image found for model='{model_name}' and real='{real_path.name}'"
    )

def copy_or_normalize_png(src: Path, dst: Path, normalize_size):
    dst.parent.mkdir(parents=True, exist_ok=True)

    if normalize_size is None:
        shutil.copy2(src, dst)  # tries to preserve metadata where possible
        return

    img = Image.open(src)
    img = img.resize(normalize_size, Image.LANCZOS)
    img.save(dst)  # format inferred from .png suffix

def build_trials():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for idx, real_str in enumerate(input_paths, start=1):
        real_path = Path(real_str)
        if not real_path.exists():
            raise FileNotFoundError(f"Real image not found: {real_path}")

        trial_dir = OUTPUT_ROOT / f"trial{idx:02d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        # 1) Reference image
        copy_or_normalize_png(
            real_path,
            trial_dir / "reference_image.png",
            NORMALIZE_TO_SIZE,
        )

        # 2) Two fixed-order choices
        choices = []
        for j, model_name in enumerate(MODELS, start=1):
            fake_path = find_fake_for_model(real_path, model_name)
            out_choice = trial_dir / f"choice{j}.png"
            copy_or_normalize_png(fake_path, out_choice, NORMALIZE_TO_SIZE)

            choices.append(
                {
                    "choice": j,
                    "model": model_name,
                    "fake_source_path": str(fake_path),
                    "fake_output_path": str(out_choice),
                }
            )

        # 3) Minimal provenance record
        info = {
            "trial": idx,
            "reference_source_path": str(real_path),
            "reference_output_path": str(trial_dir / "reference_image.png"),
            "choices": choices,
        }
        with open(trial_dir / "source_info.json", "w") as f:
            json.dump(info, f, indent=2)

        print(f"Created {trial_dir}")

if __name__ == "__main__":
    with open(os.path.join(project_dir, "radiologists_test/images.json"), "r") as json_file:
        sampled_dict = json.load(json_file)
    
    for key in sampled_dict.keys():
        for path in sampled_dict[key]:
            input_paths.append(path)
    
    random.seed(random_state)
    random.shuffle(input_paths)
    build_trials()
