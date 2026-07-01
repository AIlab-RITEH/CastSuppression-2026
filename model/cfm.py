from model.base import CommonModel
from torch import optim, nn, Tensor
from config.config import device, default_cfm_config_path
from utils.define_networks import define_diffusion_unet
from typing import Callable, Optional
from tqdm import tqdm
import torch


class CFM(CommonModel):

    def __init__(
            self, 
            config_json_path: str = default_cfm_config_path,
            train: bool = True, 
            device: str = device
    ) -> None:
        super().__init__(config_json_path, train, device)
        self._define_networks()

        if self.train:
            self.sigma_min = self.config_dict["sigma_min"]
            self.optimizer = self._define_optimizer(self.models["diff_unet"], self.config_dict["optimizer"])

    def _define_networks(self) -> None:
        model = define_diffusion_unet(
            self.config_dict,
            device=self.device
        )

        self.models["diff_unet"] = model

    def _define_optimizer(self, model: nn.Module, optimizer: str) -> optim.Optimizer:
        if optimizer == "adamw":
            return optim.AdamW(
                list(model.parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["optimizer_beta"], 0.999),
            )
        elif optimizer == "adam":
            return optim.Adam(
                list(model.parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["optimizer_beta"], 0.999),
            )
        else:
            raise NotImplementedError(
                f"{optimizer} not implemented. Try adamw, adam."
            )

    def update_lr(self, current_epoch) -> None:
        if self.config_dict["use_lr_scheduler"]:
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.sample_predictor_optimizer)

    def process_batch(self, batch):
        (cast_image_batch, nocast_image_batch) = batch
        self.cast_image_batch: Tensor = cast_image_batch.to(self.device)
        self.nocast_image_batch: Tensor = nocast_image_batch.to(self.device)

    def forward(self) -> None:
        B, _, _, _ = self.cast_image_batch.shape
        noised_img = torch.randn_like(self.cast_image_batch, device=self.device)
        t = torch.rand(B, 1, 1, 1, device = self.device)
        interpolated_img = (1 - (1 - self.sigma_min) * t) * noised_img + t * self.nocast_image_batch
        self.true_direction = self.nocast_image_batch - (1 - self.sigma_min) * noised_img
        interpolated_img = torch.cat([interpolated_img, self.cast_image_batch], dim=1)
        self.model_out = self.models["diff_unet"](interpolated_img, t[:, 0, 0, 0])

        self.calculate_losses()

    def optimize_parameters(self) -> None:
        self.forward()

        self.optimizer.zero_grad()
        self.loss.backward()
        self.optimizer.step()

    def calculate_losses(self) -> None:
        self.loss = torch.mean((self.model_out - self.true_direction)**2)

    def get_losses(self) -> dict:
        loss = {}
        loss["CFM_loss"] = self.loss.detach().item()
        return loss