from tqdm import tqdm
from utils.test_utils import compute_histogram
import numpy as np
from config.dataset_paths import dataset_csv_path
from config.config import image_size
import pandas as pd
import os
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

avg_histograms_folder = f"model/avg_histograms/avg_histograms_img={image_size}"
os.mkdir(avg_histograms_folder)

dataframe = pd.read_csv(dataset_csv_path)
dataframe = dataframe[dataframe["cast"] == 0]

for region in REGIONS:
    print(f"Calculating avg histogram for region {region}")

    if region != "ALL":
        region_df = dataframe[dataframe["region"] == region]
    else:
        region_df = dataframe

    loop = tqdm(range(len(region_df)), total=len(region_df), leave=False, unit="image", mininterval=0)
    image_list = []
    for i in loop:
        image_path = region_df.iloc[i]["image_path"]
        image_list.append(ImageLoader(image_path, False, False).get_image())
    
    real_image_hists = compute_histogram(image_list)
    avg_real_image_hist = np.sum(real_image_hists, axis=0) / len(real_image_hists)

    np.save(os.path.join(avg_histograms_folder, f"avg_image_hist_{region}.npy"), avg_real_image_hist)