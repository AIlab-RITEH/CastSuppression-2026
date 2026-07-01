from model.nfbm import NFBM
from utils.afhq_load_datasets import get_afhq_test_dataset
from testers.tester import Tester
import os
from utils.load_datasets import get_paired_test_dataset
from torch.utils.data import DataLoader
import torch
from torch import Tensor
from config.config import results_dir, test_batch_size, num_workers

class NFBMTester(Tester):
    def __init__(self, device: str, model_dir: str, epoch: int, checkpoint: int, diffusion_steps=50):
        super().__init__(device, model_dir, epoch, checkpoint, diffusion_steps)

    def load_dataset(self):
        if self.model_dir.startswith("AFHQ"):
            self.test_dataset = get_afhq_test_dataset(do_cache=True)
        else:
            self.test_dataset = get_paired_test_dataset(do_cache=True, similarity_data=False)
        self.dataloader = DataLoader(self.test_dataset, test_batch_size, num_workers=num_workers,
                                     pin_memory=True, shuffle=False)

    def load_model(self):
        nfbm_config_path = os.path.join(results_dir, self.model_dir, "model_config.json")
        self.model: NFBM = NFBM(config_json_path=nfbm_config_path, train=False, device=self.device)
        self.model.load_models(
            os.path.join(results_dir, self.model_dir),
            self.epoch,
            self.checkpoint,
        )

    def generate_images(self, cast_images: Tensor, diffusion_steps: int):
        z = cast_images + torch.randn(cast_images.shape, device=self.device)
        generated_images, _ = self.model.solve_sde(
            z,
            cast_images,
            ts=1,
            tf=0.0,
            n_steps=diffusion_steps,
        )
        return generated_images
    

if __name__ == "__main__":
    device = "cuda:2"
    nfbm_dir = ""
    nfbm_epoch = 1200
    nfbm_checkpoint = 1
    nfbm_config_path = os.path.join(results_dir, nfbm_dir, "model_config.json")
    print(nfbm_config_path)
    tester = NFBMTester(device, nfbm_dir, nfbm_epoch, nfbm_checkpoint, diffusion_steps=50)
    tester.run()