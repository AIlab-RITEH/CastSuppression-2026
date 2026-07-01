import pandas as pd
from dataset.paired_images_dataset import PairedImagesDataset
from dataset.similarity_paired_dataset import SimilarityPairedDataset
from config.dataset_paths import (
    sanitized_cast_train_dataset_csv_path,
    sanitized_nocast_train_dataset_csv_path,
    sanitized_cast_validation_dataset_csv_path,
    sanitized_nocast_validation_dataset_csv_path,
    sanitized_cast_test_dataset_csv_path,
    sanitized_nocast_test_dataset_csv_path,
    sanitized_json_similarity_train_data,
    sanitized_json_similarity_val_data,
    sanitized_json_similarity_test_data,
)
from config.config import train_epoch_data_pair_count

def get_sanitized_paired_training_dataset(do_cache, similarity_data, region_pairing):

    if similarity_data:
        return SimilarityPairedDataset(
            sanitized_json_similarity_train_data,
            "train",
            do_cache=do_cache
        )
    else:
        cast_training_df = pd.read_csv(sanitized_cast_train_dataset_csv_path)
        nocast_training_df = pd.read_csv(sanitized_nocast_train_dataset_csv_path)

        return PairedImagesDataset(
            cast_training_df,
            nocast_training_df,
            "train",
            train_epoch_data_pair_count,
            do_cache,
            region_pairing
        )


def get_sanitized_paired_test_dataset(do_cache, similarity_data = True, region_pairing = True):
    if similarity_data:
        return SimilarityPairedDataset(
            sanitized_json_similarity_test_data,
            "test",
            do_cache=do_cache
        )
    else:
        cast_test_df = pd.read_csv(sanitized_cast_test_dataset_csv_path)
        nocast_test_df = pd.read_csv(sanitized_nocast_test_dataset_csv_path)

        return PairedImagesDataset(cast_test_df, nocast_test_df, "test", do_cache, region_pairing)

def get_sanitized_paired_validation_test_datasets(do_cache, similarity_data, region_pairing):

    if similarity_data:
        return (
            SimilarityPairedDataset(
                sanitized_json_similarity_val_data,
                "val",
                do_cache=do_cache
            ),
            get_sanitized_paired_test_dataset(do_cache, similarity_data)
        )
        
    else:
        cast_validation_df = pd.read_csv(sanitized_cast_validation_dataset_csv_path)
        nocast_validation_df = pd.read_csv(sanitized_nocast_validation_dataset_csv_path)
        cast_test_df = pd.read_csv(sanitized_cast_test_dataset_csv_path)
        nocast_test_df = pd.read_csv(sanitized_nocast_test_dataset_csv_path)

        return (
            PairedImagesDataset(cast_validation_df, nocast_validation_df, "val", do_cache, region_pairing),
            PairedImagesDataset(cast_test_df, nocast_test_df, "test", do_cache, region_pairing),
        )
