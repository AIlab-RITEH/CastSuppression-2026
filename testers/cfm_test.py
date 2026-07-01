from model.cfm import CFM
from torchdiffeq import odeint
import os
from torch.utils.data import DataLoader
import torch
from torch import Tensor
from config.config import results_dir, test_batch_size, num_workers
from utils.load_datasets import get_paired_test_dataset
from testers.tester import Tester

class CFMTester(Tester):
    def __init__(self, device: str, model_dir: str, epoch: int, checkpoint: int, diffusion_steps=50):
        super().__init__(device, model_dir, epoch, checkpoint, diffusion_steps)

    def load_dataset(self):
        # Same as base but reaffirm
        self.test_dataset = get_paired_test_dataset(do_cache=True, similarity_data=False)
        self.dataloader = DataLoader(self.test_dataset, test_batch_size, num_workers=num_workers,
                                     pin_memory=True, shuffle=False)

    def load_model(self):
        cfm_config_path = os.path.join(results_dir, self.model_dir, "model_config.json")
        self.model = CFM(config_json_path=cfm_config_path, train=False, device=self.device)
        self.model.load_models(
            os.path.join(results_dir, self.model_dir),
            self.epoch,
            self.checkpoint,
        )

    def generate_images(self, cast_images: Tensor, diffusion_steps: int):
        # Define ode_func used in generation
        def ode_func(t: torch.Tensor, y: torch.Tensor):
            t_repeat = t.expand([y.shape[0]])
            velocity_field = self.model.models["diff_unet"](y, t_repeat)
            full_velocity = torch.cat([velocity_field, cast_images], dim=1)
            return full_velocity

        self.ode_func = ode_func

        z = torch.randn(cast_images.shape, device=self.device)
        z = torch.cat([z, cast_images], dim=1)
        time_points = torch.tensor([0.0, 1.0], device=self.device)
        generated_batches = odeint(self.ode_func, z, time_points, method="rk4", options={"step_size": 1 / diffusion_steps})
        generated_images = generated_batches[-1][:, :3, :, :]
        return generated_images
    
if __name__ == "__main__":
    device = "cuda:3"
    cfm_dir = ""
    cfm_epoch = 1200
    cfm_checkpoint = 1
    cfm_config_path = os.path.join(results_dir, cfm_dir, "model_config.json")
    tester = CFMTester(device, cfm_dir, cfm_epoch, cfm_checkpoint, diffusion_steps=35)
    tester.run()