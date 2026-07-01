import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import torch
import numpy as np
from config.config import results_dir, test_batch_size, num_workers
from utils.load_datasets import get_paired_test_dataset
from model.base import CommonModel
from utils.evaluator import Evaluator

class Tester:
    def __init__(self, device: str, model_dir: str, epoch: int, checkpoint: int, diffusion_steps=300):
        self.device = device
        self.model_dir = model_dir
        self.epoch = epoch
        self.checkpoint = checkpoint
        self.diffusion_steps = diffusion_steps

        self.results_base_path = os.path.join(results_dir, self.model_dir)
        self.model: CommonModel = None  # to be set in subclass
        self.dataloader: DataLoader = None
        self.test_regions = ["ALL", ]#"ANK", "CAL", "FIN", "FOA", "FOO", "FOP", "HAN", "HAP", "KNE", "LEG",
                             #"LOL", "NAV", "THI", "THU", "TOE", "UPA", "WRI"]

    def load_dataset(self):
        # Default paired test dataset loader, override if needed
        self.test_dataset = get_paired_test_dataset(do_cache=True, similarity_data=False)
        self.dataloader = DataLoader(self.test_dataset, test_batch_size, num_workers=num_workers,
                                     pin_memory=True, shuffle=False)

    def load_model(self):
        # Subclass must implement model instantiation and loading weights
        raise NotImplementedError

    def eval_mode(self):
        self.model.eval_mode()

    def generate_images(self, batch, diffusion_steps):
        # Subclass must implement generation logic and return generated images
        raise NotImplementedError

    def evaluate_metrics(self) -> dict:
        folder_path = os.path.join(results_dir, self.model_dir, "generated_images", f"epoch_{self.epoch}", f"checkpoint_{self.checkpoint}")

        if not os.path.isdir(folder_path):
            print(f"Generated images folder not found: {folder_path}")
            return {}

        def list_png_files(folder):
            png_files = []
            for sub_folder in os.listdir(folder):
                full_sub_folder = os.path.join(folder, sub_folder)
                if os.path.isdir(full_sub_folder):
                    png_files.extend(
                        os.path.join(full_sub_folder, f)
                        for f in os.listdir(full_sub_folder)
                        if f.endswith(".png")
                    )
            return png_files

        png_files = list_png_files(folder_path)

        FID_MODELS_FOLDER_PATH = "model/fid_models"
        AVG_HISTOGRAMS_FOLDER = f"model/avg_histograms/avg_histograms_img=256"
        metrics_result = {}
        list_keys = [
            "correlations", "chisquared_dists", "hellinger_dists", "intersections", "kldivs"
        ]
        exclude_keys = [
            "correlation_mean_std", "chisquared_mean_std", "hellinger_mean_std", "intersect_mean_std", "kldiv_mean_std"
        ]

        for region in self.test_regions:
            print(f"Calculating metrics for {region}")
            gen_nocast_paths = []
            for png_file in png_files:
                png_filename = png_file.split("/")[-1]
                if "fake_nocast" in png_filename:
                    if region == "ALL":
                        gen_nocast_paths.append(png_file)
                    elif region in png_filename:
                        gen_nocast_paths.append(png_file)

            if len(gen_nocast_paths) == 0:
                print(f"Region {region} has no generated images")
                continue

            evaluator = Evaluator(gen_nocast_paths, device=self.device)

            try:
                region_data = evaluator.calculate_metrics(
                    os.path.join(FID_MODELS_FOLDER_PATH, f"fid_model_{region}.pt"),
                    os.path.join(AVG_HISTOGRAMS_FOLDER, f"avg_image_hist_{region}.npy")
                )
            except Exception as e:
                print(f"Error evaluating metrics for region {region}: {e}")
                continue

            # Filter keys for output dictionary
            filtered_data = {key: region_data.get(key) for key in region_data.keys() if key not in exclude_keys}
            for key in filtered_data.keys():
                if key in list_keys:
                    filtered_data[key] = np.mean(filtered_data[key])
            metrics_result[region] = filtered_data

        return metrics_result


    def run(self, model: CommonModel = None, dataloader: DataLoader = None, evaluate_metrics: bool = False):
        if dataloader is not None:
            self.dataloader = dataloader
        else:
            self.load_dataset()

        if model is not None:
            self.model = model
        else:
            self.load_model()

        self.eval_mode()

        total = len(self.dataloader)
        loop = tqdm(self.dataloader, leave=False, unit="batch", mininterval=0, total=total)
        loop.set_description("Testing")

        with torch.no_grad():
            batch_idx = 0
            for cast_images, nocast_images, region_projections in loop:
                cast_images = cast_images.to(self.device)
                save_path = os.path.join(
                    self.results_base_path,
                    "generated_images",
                    f"epoch_{self.epoch}",
                    f"checkpoint_{self.checkpoint}",
                    f"batch_{batch_idx}",
                )
                os.makedirs(save_path, exist_ok=True)

                # Save real images
                for i, (image, region_id) in enumerate(zip(nocast_images, region_projections)):
                    filename = f"{i}_real_nocast_{region_id}.png"
                    save_image(image, os.path.join(save_path, filename))
                for i, (image, region_id) in enumerate(zip(cast_images, region_projections)):
                    filename = f"{i}_real_cast_{region_id}.png"
                    save_image(image, os.path.join(save_path, filename))

                torch.manual_seed(1234)  # For reproducibility
                generated_images = self.generate_images(cast_images, self.diffusion_steps)

                for i, (image, region_id) in enumerate(zip(generated_images, region_projections)):
                    filename = f"{i}_fake_nocast_{region_id}.png"
                    save_image(image, os.path.join(save_path, filename))

                batch_idx += 1

        if model is not None:
            self.model.train_mode()

        if evaluate_metrics:
            metrics = self.evaluate_metrics()
            return metrics
        else:
            return {}
