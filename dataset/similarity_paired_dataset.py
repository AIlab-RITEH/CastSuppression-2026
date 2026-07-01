from torch.utils.data import Dataset
from data.image_loader import ImageLoader
from data.cache import Cache
from config.config import train_val_regions, train_epoch_data_pair_count, max_test_data_count, val_data_count, random_state, region_classes, image_size, use_augmentations
import numpy as np
from data.image_augmentor import Augmentor
import copy
import torch
import json

class SimilarityPairedDataset(Dataset):

    def __init__(self, similarity_pairs_json_path: str, dataset_type: str, do_cache: bool = False):
        np.random.seed(random_state)  
        self.torch_seed = random_state
        self.train_epoch_data_pair_count = train_epoch_data_pair_count
        self.max_test_data_count = max_test_data_count
        if dataset_type == "test":
            self.regions = region_classes
        else:
            self.regions = train_val_regions
        self.dataset_type = dataset_type
        self.val_data_count = val_data_count

        self._unpack_data(similarity_pairs_json_path)

        self.augmentor = Augmentor()
        self.use_augmentations = use_augmentations
        if self.dataset_type == "train" and self.use_augmentations:
            self.transform = self.augmentor.compose_all_transforms()

        self.do_cache = do_cache
        if image_size == 256:
            suffix = ""
        elif image_size == 512:
            suffix = "_512"
        elif image_size == 128:
            suffix = "_128"

        self.do_cache = do_cache
        if self.do_cache:
            self.cache = Cache(f"similarity_paired_dataset{suffix}")

        self.create_epoch_data()
    
    def _decide_val_len(self) -> int:
        min = np.inf
        for region in self.regions:
            if len(self.data[region]) < min:
                min = len(self.data[region])
        
        return min

    def __len__(self):
        if self.dataset_type == "train":
            return len(self.regions) * self.train_epoch_data_pair_count
        elif self.dataset_type == "val":
            return len(self.epoch_data["cast"]) #len(self.regions) * self.val_data_count  
        else:
            return len(self.epoch_data["cast"]) #len(self.regions) * self.max_test_data_count

    def __getitem__(self, index):
        cast_image_path = self.epoch_data["cast"][index]
        nocast_image_path = self.epoch_data["nocast"][index]

        if self.do_cache:
            cast_image = self.cache.get_cache_data_file(cast_image_path)
            nocast_image = self.cache.get_cache_data_file(nocast_image_path)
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
    
    def _unpack_data(self, similarity_pairs_json_path: str):
        with open(similarity_pairs_json_path, "r") as file:
            pairs = json.load(file)

        self.data = {}
        for region in self.regions:
            region_data = []
            for id, value in pairs.items():
                if value["region"] == region:
                    region_data.append(value)
            self.data[region] = region_data


    def create_random_pairs(self, region_data, size):
        """
        Create random pairs of cast and nocast data from region_data.

        Parameters:
            region_data (list): A list of dictionaries with keys 'image_path' and 'paths'.
            size (int): The number of random pairs to generate.

        Returns:
            cast_data (list): A list of randomly chosen 'image_path' values.
            nocast_data (list): A list of randomly chosen 'paths' values corresponding to the chosen 'image_path'.
        """
        # Initialize the result lists
        cast_data = []
        nocast_data = []

        for entry in region_data[:size]:
            cast_data.append(entry['image_path'])
            if entry['paths']:
                random_path = np.random.choice(entry['paths'])
                nocast_data.append(random_path)

        return cast_data, nocast_data

    def _oversample_array(self, array, target_len):
            while len(array) < target_len:
                array_copy = copy.deepcopy(array)
                np.random.shuffle(array_copy)
                array = np.concatenate([array, array_copy])
            return array[:target_len]

    def oversample_random_pairs(self, region_data, size):
        # Initialize the result lists
        cast_data = []
        nocast_data = []

        # Step 1: Use all entries from the original region_data first
        for entry in region_data:
            cast_data.append(entry['image_path'])
            if entry['paths']:
                random_path = np.random.choice(entry['paths'])
                nocast_data.append(random_path)

        # Step 2: If more entries are needed, sample randomly from the original data
        remaining_size = size - len(region_data)
        if remaining_size > 0:
            #indices = np.random.randint(0, len(region_data), size=remaining_size)
            
            indices = np.arange(len(region_data))
            if len(indices) >= remaining_size:
                indices = np.random.choice(indices, size=remaining_size, replace=False)
            else:
                indices = self._oversample_array(indices, remaining_size)
            
            for idx in indices:
                image_data = region_data[idx]
                cast_data.append(image_data['image_path'])

                if image_data['paths']:
                    random_path = np.random.choice(image_data['paths'])
                    nocast_data.append(random_path)

        return cast_data, nocast_data
    
    def create_epoch_data(self) -> None:
        self.epoch_data = {"cast": [], "nocast": []}        

        for region in self.regions:
            if self.dataset_type == "train":
                desired_length = self.train_epoch_data_pair_count
            elif self.dataset_type == "val":
                desired_length = min(len(self.data[region]), self.val_data_count)
            else:
                desired_length = min(len(self.data[region]), self.max_test_data_count)            

            if len(self.data[region]) < desired_length and self.dataset_type == "train":
                cast_data, nocast_data = self.oversample_random_pairs(self.data[region], desired_length)
            elif len(self.data[region]) >= desired_length:
                cast_data, nocast_data = self.create_random_pairs(self.data[region], desired_length)
            
            self.epoch_data["cast"].extend(cast_data)
            self.epoch_data["nocast"].extend(nocast_data)

        if self.dataset_type == "train":            
            indices = np.arange(len(self.epoch_data["cast"]))
            np.random.shuffle(indices)
            
            cast_data = np.array(self.epoch_data["cast"])
            nocast_data =  np.array(self.epoch_data["nocast"])

            self.epoch_data["cast"] = cast_data[indices].tolist()
            self.epoch_data["nocast"] = nocast_data[indices].tolist()

    def _find_region(self, search_path:str):
        region_projection = search_path.split("/")[-1].split("_")[3]
        return region_projection



        



            





