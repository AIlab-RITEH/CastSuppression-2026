from torch.utils.data import Dataset
from data.image_loader import ImageLoader
from data.cache import Cache
import pandas as pd
import numpy as np
import copy
import torch
from data.image_augmentor import Augmentor
from config.config import train_val_regions, max_test_data_count, image_size, random_state, val_data_count, use_augmentations
from torchvision.utils import save_image


class PairedImagesDataset(Dataset):

    def __init__(
        self,
        cast_dataset_df,
        nocast_dataset_df,
        dataset_type: str,
        train_epoch_pairs_count: int = 0,
        do_cache=False,
        region_pairing = True,
    ):
        np.random.seed(random_state)
        self.torch_seed = random_state
        self.dataset_type = dataset_type
        self.region_pairing = region_pairing

        self.augmentor = Augmentor()
        self.use_augmentations = use_augmentations
        if self.dataset_type == "train":
            assert train_epoch_pairs_count != 0
            self.train_epoch_pair_count = train_epoch_pairs_count

            if self.use_augmentations:
                self.transform = self.augmentor.compose_all_transforms()

        self.cast_data = self._unpack_data(cast_dataset_df)
        self.nocast_data = self._unpack_data(nocast_dataset_df)
        assert set(list(self.cast_data.keys())) == set(list(self.nocast_data.keys()))

        self.do_cache = do_cache
        if image_size == 256:
            suffix = ""
        elif image_size == 128:
            suffix = "_128"
        elif image_size == 512:
            suffix = "_512"

        if self.do_cache:
            self.cast_cache = Cache(f"cast{suffix}")
            self.nocast_cache = Cache(f"no_cast{suffix}")

        self.dataset_length = self._get_dataset_length()
        self.shuffle_new_epoch_dataset()

    def _get_dataset_length(self):
        if self.dataset_type == "train":
            if len(train_val_regions) == 0:
                return self.train_epoch_pair_count * len(self.cast_data.keys())
            else:
                return self.train_epoch_pair_count * len(train_val_regions)
        elif self.dataset_type == "val":
            total_len = 0
            for key in self.cast_data.keys():
                total_len += min(
                    val_data_count,
                    (
                        len(self.cast_data[key])
                        if len(self.cast_data[key]) < len(self.nocast_data[key])
                        else len(self.nocast_data[key])
                    ),
                )
            return total_len
        else:
            total_len = 0
            for key in self.cast_data.keys():
                total_len += min(max_test_data_count, len(self.cast_data[key]))
            return total_len

    def __len__(self):
        return self.dataset_length

    def _oversample_array(self, array, target_len):
        while len(array) < target_len:
            array_copy = copy.deepcopy(array)
            np.random.shuffle(array_copy)
            array = np.concatenate([array, array_copy])
        return array[:target_len]

    def shuffle_new_epoch_dataset(self):
        # Should be called after every training epoch for the training dataset
        # Won't do anything if called externally for validation or test
        self.epoch_dataset = {"cast": [], "nocast": []}

        for key in self.cast_data.keys():
            if self.dataset_type == "train":
                desired_len = self.train_epoch_pair_count
            elif self.dataset_type == "val":
                desired_len = min(
                    val_data_count,
                    (
                        len(self.cast_data[key])
                        if len(self.cast_data[key]) < len(self.nocast_data[key])
                        else len(self.nocast_data[key])
                    ),
                )
            else:
                desired_len = min(max_test_data_count, len(self.cast_data[key]))

            # Oversample if needed
            if len(self.cast_data[key]) < desired_len and self.dataset_type != "val":
                cast_data_array = self._oversample_array(
                    copy.deepcopy(self.cast_data[key]), desired_len
                )
            else:
                cast_data_array = self.cast_data[key]

            if len(self.nocast_data[key]) < desired_len and self.dataset_type != "val":
                nocast_data_array = self._oversample_array(
                    copy.deepcopy(self.nocast_data[key]), desired_len
                )
            else:
                nocast_data_array = self.nocast_data[key]

            # shuffling is only used for the training pairs
            if self.dataset_type == "train":
                np.random.shuffle(cast_data_array)
                np.random.shuffle(nocast_data_array)

            cast_region_epoch_data = cast_data_array[:desired_len]
            nocast_region_epoch_data = nocast_data_array[:desired_len]

            self.epoch_dataset["cast"].extend(cast_region_epoch_data)
            self.epoch_dataset["nocast"].extend(nocast_region_epoch_data)

        if self.dataset_type == "train" and not self.region_pairing:
            # shuffle nocast to get random pairs if region pairing is not used
            np.random.shuffle(self.epoch_dataset["nocast"])

    def __getitem__(self, index):
        # load img from path self.image[index]
        cast_image_path = self.epoch_dataset["cast"][index]
        nocast_image_path = self.epoch_dataset["nocast"][index]

        if self.do_cache:
            cast_image = self.cast_cache.get_cache_data_file(cast_image_path)
            nocast_image = self.nocast_cache.get_cache_data_file(nocast_image_path)
        else:
            cast_image = ImageLoader(cast_image_path).get_image()
            nocast_image = ImageLoader(nocast_image_path).get_image()

        if self.dataset_type == "train" and self.use_augmentations:
            torch.manual_seed(self.torch_seed)
            cast_image = self.transform(cast_image)
            torch.manual_seed(self.torch_seed)
            nocast_image = self.transform(nocast_image)
            self.torch_seed = torch.seed()

        if self.dataset_type == "test":
            return cast_image, nocast_image, self._find_region(cast_image_path)
        else: 
            return cast_image, nocast_image
        
    def _find_region(self, search_path:str):
        region_projection = search_path.split("/")[-1].split("_")[3]
        return region_projection

    def _unpack_data(self, dataframe: pd.DataFrame):
        data_dict = {}

        if self.dataset_type in ["train", "val"] and len(train_val_regions) != 0:
            dataframe = dataframe[dataframe["region"].isin(train_val_regions)]

        grouped_data = dataframe.groupby("region")["image_path"].apply(list)
        data_dict = grouped_data.to_dict()

        return data_dict


if __name__ == "__main__":
    import pandas as pd
    from config.config import train_val_regions
    from utils.load_datasets import get_paired_training_dataset

    dataset = get_paired_training_dataset(
        do_cache=False,
        similarity_data=False,
        region_pairing=True,
    )

    cast_image, nocast_image = dataset.__getitem__(0)
    