from tqdm import tqdm
from torchmetrics.image.fid import FrechetInceptionDistance
from config.dataset_paths import dataset_csv_path
import torch
import pandas as pd
import os
import cv2
from data.image_loader import ImageLoader


REGIONS = [
    "ALL",
    "WRI",
    "ANK",
    "CAL",
    "FIN",
    "FOA",
    "FOO",
    "FOP",
    "HAN",
    "HAP",
    "KNE",
    "LEG",
    "LOL",
    "NAV",
    "THI",
    "THU",
    "TOE",
    "UPA",
]

device = "cuda:0"
fid_models_folder_path = f"model/fid_models/fid_models"

dataframe = pd.read_csv(dataset_csv_path)
dataframe = dataframe[dataframe["cast"] == 0]

for region in REGIONS:
    print(f"Feeding region {region} to FID")

    fid_model = FrechetInceptionDistance(
        normalize=False,
    )
    fid_model = fid_model.to(device=device)

    if region != "ALL":
        region_df = dataframe[dataframe["region"] == region]
    else:
        region_df = dataframe

    loop = tqdm(range(len(region_df)), total=len(region_df), leave=False, unit="image", mininterval=0)
    for i in loop:
        image_path = region_df.iloc[i]["image_path"]
        rgb_image = ImageLoader(image_path, to_tensor=False).get_image()
        rgb_image = torch.tensor(rgb_image, dtype=torch.uint8)
        rgb_image = rgb_image.to(device).permute(2, 0, 1).unsqueeze(0)
        fid_model.update(rgb_image, real=True)

    torch.save(fid_model, os.path.join(fid_models_folder_path, f"fid_model_{region}.pt"))

