import faiss
import pandas as pd
import numpy as np
import os

from dataset.latent_dataset import LatentDataset
from config.config import region_classes, project_dir
from torch.utils.data import DataLoader


def create_latent_dataset(csv_path: str):
   return LatentDataset(csv_path, region_classes)

def create_faiss_index(dim):

   index = faiss.IndexFlatL2(dim)
   index = faiss.IndexIDMap(index)
   
   return index

def main():
   csv_path = os.path.join(project_dir, "dataset", "latent_dataset.csv")
   output_path = os.path.join(project_dir, "faiss_index_l2.index")
   latent_dataset = LatentDataset(csv_path, region_classes)
   dataloader = DataLoader(latent_dataset, batch_size=2048, shuffle=False, num_workers=8)
   
   index = create_faiss_index(
      dim=latent_dataset[0][0].shape[0]
      )
   
   current_start_id = 0
   for i, batch in enumerate(dataloader):
      latent_vector, region, is_cast = batch
      latent_data = latent_vector.numpy()

      batch_size = latent_data.shape[0]  # Actual size of the current batch
      ids = np.arange(current_start_id, current_start_id + batch_size)
      
      index.add_with_ids(latent_data, ids)
      current_start_id += batch_size

   faiss.write_index(index, output_path)
   print(f"Index created and saved to {output_path}")



if __name__ == "__main__":
   main()