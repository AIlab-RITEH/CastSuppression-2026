from config.config import device
from model.base import CommonModel
from torch import optim, nn
from utils.image_pool import ImagePool
from utils.define_networks import define_diffusion_unet
from utils.diffusion_utils import extract
from config.config import default_ddim_config_path
import torch


class DDIM(CommonModel):

    def __init__(
        self,
        is_cast_model: bool,
        config_json_path: str = default_ddim_config_path,
        train: bool = True,
        device: str = device,
    ) -> None:
        super().__init__(config_json_path, train, device)
        self._define_model()
        self.optimizer = self._define_optimizer(
            self.ddim_model, self.config_dict["optimizer"]
        )
        self._define_loss()

        self.is_cast_model = is_cast_model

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
        self.ddim_model = define_diffusion_unet(
            in_channels=self.config_dict["in_channels"],
            model_features=self.config_dict["model_features"],
            out_channels=self.config_dict["out_channels"],
            n_resnet_blocks=self.config_dict["n_resnet_blocks"],
            attention_resolutions=self.config_dict["attention_resolutions"],
            dropout=self.config_dict["dropout"],
            channel_mult=self.config_dict["channel_mult"],
            do_conv_resample=self.config_dict["do_conv_resample"],
            dims=self.config_dict["dims"],
            num_heads=self.config_dict["num_heads"],
            num_head_channels=self.config_dict["num_head_channels"],
            num_heads_upsample=self.config_dict["num_heads_upsample"],
            use_scale_shift_norm=self.config_dict["use_scale_shift_norm"],
            use_resblock_updown=self.config_dict["use_resblock_updown"],
            use_new_attention_order=self.config_dict["use_new_attention_order"],
            device=self.device
        )

        self.models["ddim_model"] = self.ddim_model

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

    def process_batch(self, batch) -> None:
        self.images = batch.to(self.device)

    def update_lr(self, current_epoch) -> None:
        if self.config_dict["use_lr_scheduler"] == True:
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.optimizer)

    def forward(self) -> None:
        noise = torch.randn_like(self.images)
        noise = noise.to(self.device)

        timesteps = torch.randint(
            0,
            self.config_dict["train_timesteps"],
            (self.images.shape[0],),
            device=self.device,
        ).long()

        noised_image = (
            extract(self.signal_rates, timesteps, self.images.shape) * self.images
            + extract(self.noise_rates, timesteps, self.images.shape) * noise
        )

        predicted_noise = self.ddim_model(noised_image, timesteps)

        self.batch_loss = self.loss_fn(predicted_noise, noise)

    def optimize_parameters(self) -> None:
        self.forward()

        self.optimizer.zero_grad()
        self.batch_loss.backward()
        self.optimizer.step()

    def calculate_losses(self) -> None:
        # Not needed in DDIM
        pass

    def get_losses(self) -> dict:
        losses = {}
        losses["mse_loss"] = self.batch_loss.detach().item()
        return losses
