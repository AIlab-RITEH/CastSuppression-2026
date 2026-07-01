from torch.utils.data import Dataset
from data.image_loader import ImageLoader
from data.cache import Cache
from config.config import image_size, train_val_regions, train_epoch_data_pair_count, max_test_data_count, random_state
import numpy as np
import pandas as pd
import copy


class ImageDataset(Dataset):

    def __init__(
        self, dataset_df, is_train: bool, is_cast: bool = True, do_cache=False
    ):
        self.data_dict = self._unpack_data(dataset_df)
        self.is_train = is_train
        self.train_epoch_pair_count = train_epoch_data_pair_count
        self.dataset_len = self._get_dataset_length()

        self.do_cache = do_cache
        if image_size == 256:
            suffix = ""
        elif image_size == 128:
            suffix = "_128"

        if is_cast:
            cache_foldername = f"cast{suffix}"
        else:
            cache_foldername = f"no_cast{suffix}"

        if self.do_cache:
            self.cache = Cache(cache_foldername)

        self.shuffle_new_epoch_dataset()

    def _oversample_array(self, array, target_len):
        while len(array) < target_len:
            array_copy = copy.deepcopy(array)
            np.random.shuffle(array_copy)
            array = np.concatenate([array, array_copy])
        return array[:target_len]

    def _get_dataset_length(self):
        if self.is_train:
            if len(train_val_regions) == 0:
                return self.train_epoch_pair_count * len(self.data_dict.keys())
            else:
                return self.train_epoch_pair_count * len(train_val_regions)
        else:
            total_len = 0
            for key in self.data_dict.keys():
                total_len += min(max_test_data_count,len(self.data_dict[key]))
            return total_len

    def __len__(self):
        return self.dataset_len

    def shuffle_new_epoch_dataset(self):
        self.epoch_dataset = []

        for key in self.data_dict.keys():
            if self.is_train:
                desired_len = self.train_epoch_pair_count
            else:
                desired_len = min(max_test_data_count,len(self.data_dict[key]))
            
            if len(self.data_dict[key]) < desired_len and self.is_train:
                data_array = self._oversample_array(
                    copy.deepcopy(self.data_dict[key]), desired_len
                )
            else:
                data_array = self.data_dict[key]
            
            if self.is_train:
                np.random.seed(random_state)
                np.random.shuffle(data_array)

            self.epoch_dataset.extend(data_array[: desired_len])
        
    def __getitem__(self, index):
        image_path = self.epoch_dataset[index]

        if self.do_cache:
            image = self.cache.get_cache_data_file(image_path)
        else:
            image = ImageLoader(image_path).get_image()

        return image

    def _unpack_data(self, dataframe: pd.DataFrame):
        data_dict = {}

        if len(train_val_regions) != 0:
            dataframe = dataframe[dataframe["region"].isin(train_val_regions)]

        grouped_data = dataframe.groupby("region")["image_path"].apply(list)
        data_dict = grouped_data.to_dict()

        return data_dict
