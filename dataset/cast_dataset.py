from torch.utils.data import Dataset
from data.image_loader import ImageLoader
from data.cache import Cache
import pandas as pd
import numpy as np


class CastDataset(Dataset):

    def __init__(self, dataset_csv_path: str, region_classes: np.ndarray, do_cache: bool = False):
        self._unpack_data(dataset_csv_path)

        self.do_cache = do_cache
        self.region_classes = region_classes

        if self.do_cache:
            self.cache = Cache("region_dataset")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        if self.do_cache:
            image = self.cache.get_cache_data_file(image_path)
        else:
            image = ImageLoader(image_path).get_image()

        is_cast = self.labels[index]
        region = self.image_region[index]

        region = self._create_onehot(region)

        return image, region, is_cast

    def _unpack_data(self, dataset_csv_path):
        data = pd.read_csv(dataset_csv_path)
        self.image_paths = data["image_path"].values
        self.labels = data["cast"].values
        self.image_region = data["region"].values
        del data
    
    def _create_onehot(self, region):
        onehot_vector = np.zeros(len(self.region_classes), dtype=int)
        index = self.region_classes.index(region)    
        onehot_vector[index] = 1
        
        return onehot_vector



