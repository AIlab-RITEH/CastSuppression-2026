import os
from config.config import project_dir

dataset_path = ""
dataset_csv_path = os.path.join(project_dir, "dataset", "dataset.csv")

cast_train_dataset_csv_path = os.path.join(project_dir, "dataset", "cast_train_dataset.csv")
nocast_train_dataset_csv_path = os.path.join(project_dir, "dataset", "nocast_train_dataset.csv")
cast_validation_dataset_csv_path = os.path.join(project_dir, "dataset", "cast_validation_dataset.csv")
nocast_validation_dataset_csv_path = os.path.join(project_dir, "dataset", "nocast_validation_dataset.csv")
cast_test_dataset_csv_path = os.path.join(project_dir, "dataset", "cast_test_dataset.csv")
nocast_test_dataset_csv_path = os.path.join(project_dir, "dataset", "nocast_test_dataset.csv")

region_train_dataset_csv_path = os.path.join(project_dir, "dataset", "region_train_dataset.csv")
region_validation_dataset_csv_path = os.path.join(project_dir, "dataset", "region_validation_dataset.csv")
region_test_dataset_csv_path = os.path.join(project_dir, "dataset", "region_test_dataset.csv")

json_similarity_train_data = ""
json_similarity_val_data = ""
json_similarity_test_data = ""

sanitized_cast_train_dataset_csv_path = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_cast_train_dataset.csv")
sanitized_nocast_train_dataset_csv_path = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_nocast_train_dataset.csv")
sanitized_cast_validation_dataset_csv_path = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_cast_validation_dataset.csv")
sanitized_nocast_validation_dataset_csv_path = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_nocast_validation_dataset.csv")
sanitized_cast_test_dataset_csv_path = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_cast_test_dataset.csv")
sanitized_nocast_test_dataset_csv_path = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_nocast_test_dataset.csv")

sanitized_json_similarity_train_data = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_train_better_latent_similarity_paired_data_k_500_l2_v2.json")
sanitized_json_similarity_val_data  = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_val_better_latent_similarity_paired_data_k_500_l2_v2.json")
sanitized_json_similarity_test_data = os.path.join(project_dir, "downstream_tasks", "sanitized_dataset", "sanitized_test_better_latent_similarity_paired_data_k_500_l2_v2.json")