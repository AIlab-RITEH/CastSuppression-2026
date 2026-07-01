from config.config import device
from model.base import CommonModel
from torch import optim, nn
from utils.image_pool import ImagePool
from utils.define_networks import define_diffusion_unet
from utils.diffusion_utils import extract
from config.config import default_ddim_config_path
import torch


class CycleDiffusionModel(CommonModel):

    def __init__(
        self,
        config_json_path: str = default_ddim_config_path,
        train: bool = True,
        device: str = device,
    ) -> None:
        super().__init__(config_json_path, train, device)
        self._define_model()

        # Define optimizers for both models
        self.cast_optimizer = self._define_optimizer(
            self.models["cast_ddim"], self.config_dict["optimizer"]
        )
        self.nocast_optimizer = self._define_optimizer(
            self.models["nocast_ddim"], self.config_dict["optimizer"]
        )

        self._define_loss()

        self.betas = torch.linspace(
            *torch.tensor(self.config_dict["betas"]),
            self.config_dict["train_timesteps"],
            dtype=torch.float32,
        )
        self.alphas = 1.0 - self.betas
        self.alpha_t_bars = torch.cumprod(self.alphas, dim=0)
        self.signal_rates = torch.sqrt(self.alpha_t_bars)
        self.noise_rates = torch.sqrt(1.0 - self.alpha_t_bars)

        if self.train:
            self.image_pool = ImagePool(self.config_dict["image_pool_size"])

    def _define_loss(self):
        if self.config_dict["loss_type"] == "mse":
            self.loss_fn = nn.MSELoss()

    def _define_model(self):
        # Define both models
        cast_ddim = define_diffusion_unet(self.config_dict, self.device)
        nocast_ddim = define_diffusion_unet(self.config_dict, self.device)
        self.models["cast_ddim"] = cast_ddim
        self.models["nocast_ddim"] = nocast_ddim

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
                f"{optimizer} not implemented. Try adamw or adam."
            )

    def process_batch(self, batch) -> dict:
        (cast_image_batch, nocast_image_batch) = batch
        self.cast_image_batch = cast_image_batch.to(self.device)
        self.nocast_image_batch = nocast_image_batch.to(self.device)

    def update_lr(self, current_epoch) -> None:
        if self.config_dict["use_lr_scheduler"]:
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.cast_optimizer)
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.nocast_optimizer)

    def forward(self) -> None:
        noise = torch.randn_like(self.cast_image_batch)
        noise = noise.to(self.device)

        timesteps = torch.randint(
            0,
            self.config_dict["train_timesteps"],
            (self.cast_image_batch.shape[0],),
            device=self.device,
        ).long()

        cast_noised_image = (
            extract(self.signal_rates, timesteps, self.cast_image_batch.shape) * self.cast_image_batch
            + extract(self.noise_rates, timesteps, self.cast_image_batch.shape) * noise
        )

        nocast_noised_image = (
            extract(self.signal_rates, timesteps, self.nocast_image_batch.shape) * self.nocast_image_batch
            + extract(self.noise_rates, timesteps, self.nocast_image_batch.shape) * noise
        )

        # Forward pass through both models
        cast_predicted_noise = self.models["cast_ddim"](cast_noised_image, timesteps)
        nocast_predicted_noise = self.models["nocast_ddim"](nocast_noised_image, timesteps)

        self.cast_batch_loss = self.loss_fn(cast_predicted_noise, noise)
        self.nocast_batch_loss = self.loss_fn(nocast_predicted_noise, noise)

    def optimize_parameters(self) -> None:
        self.forward()

        # Optimize cast model
        self.cast_optimizer.zero_grad()
        self.cast_batch_loss.backward()
        self.cast_optimizer.step()

        # Optimize nocast model
        self.nocast_optimizer.zero_grad()
        self.nocast_batch_loss.backward()
        self.nocast_optimizer.step()

    def calculate_losses(self) -> None:
        # Not needed in DDIM
        pass

    def get_losses(self) -> dict:
        losses = {}
        losses["cast_mse_loss"] = self.cast_batch_loss.detach().item()
        losses["nocast_mse_loss"] = self.nocast_batch_loss.detach().item()
        return losses
