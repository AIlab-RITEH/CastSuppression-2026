import faiss
import pandas as pd
import numpy as np
import os
import io
import json

from dataset.latent_dataset import LatentDataset
from config.config import region_classes, project_dir, random_state
from torch.utils.data import DataLoader
from tqdm import tqdm

def load_dataset_csv(path: str) -> pd.DataFrame:
   return pd.read_csv(path)

def load_faiss_index(index_path):
    index = faiss.read_index(index_path)
    return index

def check_validity(dataset_df, current_id, idx, columns_to_check=['cast', 'region']):

    for column in columns_to_check:
        same = dataset_df.iloc[current_id][column] == dataset_df.iloc[idx][column]
        if column == 'cast':
            if same:
                return False
        else:
            if not same:
                return False
            
    return True

def get_similar_vectors(indices, distances, dataset_df, current_id) -> tuple[list, list]:
    selected_indices = []
    selected_distances = []
    for idx, dist in zip(indices, distances):
        
        if not check_validity(dataset_df, current_id, idx):
            continue

        selected_indices.append(int(idx))
        selected_distances.append(float(dist))
    
    return selected_indices, selected_distances

def main():
    np.random.seed(random_state)
    csv_path = os.path.join(project_dir, "dataset", "latent_dataset.csv")
    output_path = os.path.join(project_dir, "faiss_index_l2.index")
    result_json_path = os.path.join(project_dir, "dataset", "latent_similarity_paired_data_k_500_l2.json")
    top_k = 500
    retain_k = 25
    randomize = False

    latent_dataset_df = load_dataset_csv(csv_path)

    cast_dataset_df = latent_dataset_df[latent_dataset_df["cast"] == 1]
    
    buffer = io.StringIO()
    cast_dataset_df.to_csv(buffer)
    buffer.seek(0)

    cast_dataset = LatentDataset(buffer, region_classes)
    dataloader = DataLoader(cast_dataset, batch_size=2048, shuffle=False, num_workers=8)
    index = load_faiss_index(output_path)

    loop = tqdm(dataloader, leave=True, unit="batch", mininterval=0, total=len(dataloader))

    current_id = 0
    similar_data = {}
    for i, batch in enumerate(loop):
        latent_vectors, region, is_cast = batch
        latent_data = latent_vectors.numpy()

        
        for j, vector in enumerate(latent_data):
            v = np.expand_dims(vector, axis=0)
            distances, indices = index.search(v, top_k)
            distances = distances[0]
            indices = indices[0]

            if randomize:
                # Generate a permutation of indices
                permutation = np.random.permutation(len(distances))

                # Shuffle the arrays using the permutation
                shuffled_distances = distances[permutation]
                shuffled_indices = indices[permutation]
            else:
                shuffled_distances = distances
                shuffled_indices = indices

            selected_indices, selected_distances = get_similar_vectors(
                shuffled_indices,
                shuffled_distances,
                latent_dataset_df,
                current_id
            )

            selected_indices = selected_indices[:retain_k]
            selected_distances = selected_distances[:retain_k]

            similar_data.update({
                f"{current_id}":{
                    "indices": selected_indices,
                    "distances": selected_distances
                }
            })

            current_id += 1
    
    with open(result_json_path, 'w') as f:
        json.dump(similar_data, f, indent=4)

if __name__ == "__main__":
    main()