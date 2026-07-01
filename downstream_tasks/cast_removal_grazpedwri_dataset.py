from torch.utils.data import Dataset
from data.image_loader import ImageLoader
import torch
from config.config import random_state
import numpy as np
import pandas as pd


class CastRemovalGRAZPEDWRI(Dataset):

    def __init__(
        self, dataset_df: pd.DataFrame
    ):
        np.random.seed(random_state)
        self.data = dataset_df.to_dict("list")["image_path"]

    def _find_region(self, search_path:str):
        region_projection = search_path.split("/")[-1]
        return region_projection
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        image_path = self.data[index]

        image = ImageLoader(image_path).get_image()

        return image, torch.zeros_like(image), self._find_region(image_path)