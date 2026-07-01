import os
import torch
import pandas as pd

from model.classifier_latent_encoder import ClassifierLatentEncoder
from dataset.cast_dataset import CastDataset
from config.config import region_classes, project_dir
from torch.utils.data import DataLoader
from tqdm import tqdm

def load_model(run_dir, epoch, checkpoint, device):
    clf = ClassifierLatentEncoder(
        config_json_path=os.path.join(run_dir, 'model_config.json'),
        train=False,
        device=device
        )
    clf.load_models(
        os.path.join(run_dir, 'epochs'),
        epoch,
        checkpoint
        )
    
    clf.eval_mode()

    return clf

def create_dataset(csv_path, region_classes):
    return CastDataset(csv_path, region_classes)

def create_latent_vectors_df(model: ClassifierLatentEncoder, dl: DataLoader, df: pd.DataFrame, save_path: str):
    os.makedirs(save_path, exist_ok=True)
    
    loop = tqdm(dl, leave=True, unit="batch", mininterval=0, total=len(dl))

    df_index = 0
    paths = ['' for _ in range(len(df))]
    for batch in loop:
        model.process_batch(batch)
        model.forward()

        batch_latent_vector = model.predictions.detach()
        
        for latent_vector in batch_latent_vector:
            image_name = str(df.iloc[df_index]['image_path']).split("/")[-1].split(".")[0]
            latent_vector_path = os.path.join(save_path, f"{image_name}.pt")
            
            torch.save(latent_vector, latent_vector_path)
            paths[df_index] = latent_vector_path
            df_index +=1

    df['latent_vector_path'] = paths

    return df

if __name__ == "__main__":
    run_dir=os.path.join(project_dir, "results", "ClassiferLatentEncoder_15-12-24_21:26")
    epoch=52
    checkpoint=3
    device="cuda:0"
    
    csv_path = os.path.join(project_dir, "dataset", "dataset.csv")
    save_path = os.path.join(project_dir, "dataset", "latent_dataset")
    new_csv_path= os.path.join(project_dir, "dataset", "latent_dataset.csv")

    clf = load_model(run_dir, epoch, checkpoint, device)
    dataset = create_dataset(csv_path, region_classes)
    dl = DataLoader(dataset, batch_size=1536, shuffle=False, pin_memory=True, num_workers=8)
    dataset_df = pd.read_csv(csv_path)

    new_df = create_latent_vectors_df(clf, dl, dataset_df, save_path)

    new_df.to_csv(new_csv_path, index=False)

# 52,3 results/ClassiferLatentEncoder_15-12-24_21:26 0.949
