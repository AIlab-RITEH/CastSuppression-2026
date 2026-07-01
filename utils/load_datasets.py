import pandas as pd
import os
from config.config import project_dir
from dataset.paired_images_dataset import PairedImagesDataset
from dataset.similarity_paired_dataset import SimilarityPairedDataset
from config.dataset_paths import (
    cast_train_dataset_csv_path,
    nocast_train_dataset_csv_path,
    cast_validation_dataset_csv_path,
    nocast_validation_dataset_csv_path,
    cast_test_dataset_csv_path,
    nocast_test_dataset_csv_path,
    json_similarity_train_data,
    json_similarity_val_data,
    json_similarity_test_data
)
from config.config import train_epoch_data_pair_count

def limit_single_validation_data(validation_df: pd.DataFrame, data_limit):
    limited_df = pd.DataFrame()
    leftover_df = pd.DataFrame()

    regions = validation_df["region"].unique()

    for region in regions:
        region_df = validation_df[validation_df["region"] == region]
        region_data_limit = data_limit

        region_count = len(region_df)
        min_count = min(region_count, region_data_limit)

        limited_df = pd.concat([limited_df, region_df.iloc[:min_count]], ignore_index=True)
        leftover_df = pd.concat([leftover_df, region_df.iloc[min_count:]], ignore_index=True)

    return limited_df, leftover_df


def get_paired_training_dataset(do_cache, similarity_data, region_pairing):

    if similarity_data:
        return SimilarityPairedDataset(
            json_similarity_train_data,
            "train",
            do_cache=do_cache
        )
    else:
        cast_training_df = pd.read_csv(cast_train_dataset_csv_path)
        nocast_training_df = pd.read_csv(nocast_train_dataset_csv_path)

        return PairedImagesDataset(
            cast_training_df,
            nocast_training_df,
            "train",
            train_epoch_data_pair_count,
            do_cache,
            region_pairing
        )


def get_paired_test_dataset(do_cache, similarity_data = True, region_pairing = True):
    if similarity_data:
        return SimilarityPairedDataset(
            json_similarity_test_data,
            "test",
            do_cache=do_cache
        )
    else:
        cast_test_df = pd.read_csv(cast_test_dataset_csv_path)
        nocast_test_df = pd.read_csv(nocast_test_dataset_csv_path)

        return PairedImagesDataset(cast_test_df, nocast_test_df, "test", do_cache, region_pairing)
    

def get_paired_validation_test_datasets(do_cache, similarity_data, region_pairing):

    if similarity_data:
        return (
            SimilarityPairedDataset(
                json_similarity_val_data,
                "val",
                do_cache=do_cache
            ),
            get_paired_test_dataset(do_cache, similarity_data)
        )
        
    else:
        cast_validation_df = pd.read_csv(cast_validation_dataset_csv_path)
        nocast_validation_df = pd.read_csv(nocast_validation_dataset_csv_path)
        cast_test_df = pd.read_csv(cast_test_dataset_csv_path)
        nocast_test_df = pd.read_csv(nocast_test_dataset_csv_path)

        return (
            PairedImagesDataset(cast_validation_df, nocast_validation_df, "val", do_cache, region_pairing),
            PairedImagesDataset(cast_test_df, nocast_test_df, "test", do_cache, region_pairing),
    )