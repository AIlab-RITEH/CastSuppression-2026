import torch
from model.base import CommonModel
from torch import optim, nn
from utils.image_pool import ImagePool
from utils.define_networks import define_generator, define_discriminator
from config.config import device, default_cycle_gan_config_path


class CycleGAN(CommonModel):  

    def __init__(
        self,
        config_json_path: str = default_cycle_gan_config_path,
        train: bool = True,
        device: str = device,
    ) -> None:
        CommonModel.__init__(self, config_json_path, train, device)
        self._define_networks()

        self.generator_optimizer = self._define_optimizer(
            self.G_A, self.G_B, self.config_dict["generator_optimizer"]
        )

        if self.train:
            self.discriminator_optimizer = self._define_optimizer(
                self.D_A, self.D_B, self.config_dict["discriminator_optimizer"]
            )

            self.fake_A_pool = ImagePool(self.config_dict["image_pool_size"])
            self.fake_B_pool = ImagePool(self.config_dict["image_pool_size"])

            self._define_gan_loss()
            self.cycle_loss = nn.L1Loss()
            self.identity_loss = nn.L1Loss()

    def _define_networks(self) -> None:
        if self.train:
            self.D_A = define_discriminator(self.config_dict, self.device)
            self.D_B = define_discriminator(self.config_dict, self.device)
            self.models["D_A"] = self.D_A
            self.models["D_B"] = self.D_B

        self.G_A = define_generator(self.config_dict, self.device)
        self.G_B = define_generator(self.config_dict, self.device)
        self.models["G_A"] = self.G_A
        self.models["G_B"] = self.G_B

    def _define_optimizer(
        self, network_A: nn.Module, network_B: nn.Module, optimizer: str
    ) -> optim.Optimizer:
        if optimizer == "adamw":
            return optim.AdamW(
                list(network_A.parameters()) + list(network_B.parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["beta1"], 0.999),
            )
        elif optimizer == "adam":
            return optim.Adam(
                list(network_A.parameters()) + list(network_B.parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["beta1"], 0.999),
            )
        else:
            raise NotImplementedError(
                f"{optimizer} not implemented. Try adamw or adam."
            )

    def _define_gan_loss(self) -> None:
        if self.config_dict["gan_loss_type"] == "lsgan":
            self.gan_loss = nn.MSELoss()
        elif self.config_dict["gan_loss_type"] == "vanilla":
            self.gan_loss = nn.BCEWithLogitsLoss()  # applies sigmoid before BCE
        else:
            raise NotImplementedError(
                f"{self.config_dict['gan_loss_type']} not implemented. Try lsgan or vanilla."
            )

    def _calculate_gan_loss(self, prediction: torch.Tensor, real: bool) -> torch.Tensor:
        if real:
            target = torch.ones_like(prediction, device=self.device)
        else:
            target = torch.zeros_like(prediction, device=self.device)

        return self.gan_loss(prediction, target)

    def process_batch(self, batch):
        (cast_image_batch, nocast_image_batch) = batch
        cast_image_batch = cast_image_batch.to(self.device)
        nocast_image_batch = nocast_image_batch.to(self.device)
        self.real_A = cast_image_batch
        self.real_B = nocast_image_batch
    
    def update_lr(self, current_epoch) -> None:
        if self.config_dict["use_lr_scheduler"] == True:
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.generator_optimizer)
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.discriminator_optimizer)

    def forward(self) -> None:
        """
        Generate images.
        """
        self.fake_B = self.G_A(self.real_A)  # Ga(A)
        self.reconstructed_A = self.G_B(self.fake_B)  # Gb(Ga(A))
        self.fake_A = self.G_B(self.real_B)  # Gb(b)
        self.reconstructed_B = self.G_A(self.fake_A)  # Ga(Gb(B))

    def backward_G(self, calculate_gradients: bool = True) -> None:
        """
        Losses for G_A & G_B.
        """

        lambda_identity = self.config_dict["lambda_identity"]
        lambda_A = self.config_dict["lambda_a"]
        lambda_B = self.config_dict["lambda_b"]

        # optional: identity loss
        if lambda_identity > 0:
            # ||G_A(B) - B||
            self.loss_identity_A = (
                self.identity_loss(self.G_A(self.real_B), self.real_B)
                * lambda_B
                * lambda_identity
            )

            # ||G_B(A) - A||
            self.loss_identity_B = (
                self.identity_loss(self.G_B(self.real_A), self.real_A)
                * lambda_A
                * lambda_identity
            )
        else:
            self.loss_identity_A = 0
            self.loss_identity_B = 0

        # gan loss: D_A(G_A(A))
        self.gan_loss_G_A = self._calculate_gan_loss(self.D_A(self.fake_B), True)

        # gan loss: D_B(G_B(B))
        self.gan_loss_G_B = self._calculate_gan_loss(self.D_B(self.fake_A), True)

        # forward cycle loss: ||G_B(G_A(A)) - A||
        self.cycle_loss_A = (
            self.cycle_loss(self.reconstructed_A, self.real_A) * lambda_A
        )

        # backward cycle loss: ||G_A(G_B(B)) - B||
        self.cycle_loss_B = (
            self.cycle_loss(self.reconstructed_B, self.real_B) * lambda_B
        )

        # sum all losses and propagate them through generator
        self.loss_generator = (
            self.gan_loss_G_A
            + self.gan_loss_G_B
            + self.cycle_loss_A
            + self.cycle_loss_B
            + self.loss_identity_A
            + self.loss_identity_B
        )

        if calculate_gradients:
            self.loss_generator.backward()

    def backward_D(
        self, D_mode: str, D: nn.Module, calculate_gradients: bool = True
    ) -> torch.Tensor:

        if D_mode == "A":
            fake = (
                self.fake_B_pool.get(self.fake_B)
                if calculate_gradients
                else self.fake_B
            )
            real = self.real_B
        elif D_mode == "B":
            fake = (
                self.fake_A_pool.get(self.fake_A)
                if calculate_gradients
                else self.fake_A
            )
            real = self.real_A

        prediction_real = D(real)
        loss_discriminator_real = self._calculate_gan_loss(prediction_real, True)

        prediction_fake = D(fake.detach())
        loss_discriminator_fake = self._calculate_gan_loss(prediction_fake, False)

        loss_discriminator = (loss_discriminator_real + loss_discriminator_fake) * 0.5

        if calculate_gradients:
            loss_discriminator.backward()

        return loss_discriminator

    def optimize_parameters(self) -> None:
        # generate fake images
        self.forward()

        # calculate gradients for generators
        self.set_requires_grad([self.D_A, self.D_B], False)
        self.generator_optimizer.zero_grad()
        self.backward_G()
        self.generator_optimizer.step()

        # calculate gradients for discriminators
        self.set_requires_grad([self.D_A, self.D_B], True)
        self.discriminator_optimizer.zero_grad()
        self.loss_D_A = self.backward_D("A", self.D_A)
        self.loss_D_B = self.backward_D("B", self.D_B)
        self.discriminator_optimizer.step()

    def calculate_losses(self) -> None:
        """
        Use only during inference or validation if you want to calculate losses.
        """

        # calculate gradients for generators
        self.set_requires_grad([self.D_A, self.D_B], False)
        self.generator_optimizer.zero_grad()
        self.backward_G(False)

        # calculate gradients for discriminators
        self.set_requires_grad([self.D_A, self.D_B], True)
        self.discriminator_optimizer.zero_grad()
        self.loss_D_A = self.backward_D("A", self.D_A, False)
        self.loss_D_B = self.backward_D("B", self.D_B, False)

    def get_losses(self) -> dict:

        losses = {}
        if self.config_dict["lambda_identity"] > 0:
            losses["loss_identity_A"] = self.loss_identity_A.detach().item()
            losses["loss_identity_B"] = self.loss_identity_A.detach().item()
        losses["loss_D_A"] = self.loss_D_A.detach().item()
        losses["loss_D_B"] = self.loss_D_B.detach().item()
        losses["gan_loss_G_A"] = self.gan_loss_G_A.detach().item()
        losses["gan_loss_G_B"] = self.gan_loss_G_B.detach().item()
        losses["cycle_loss_A"] = self.cycle_loss_A.detach().item()
        losses["cycle_loss_B"] = self.cycle_loss_B.detach().item()
        losses["loss_generator"] = self.loss_generator.detach().item()

        return losses
    
    def get_input_images(self) -> dict:
        return_images = {}

        return_images["A"] = self.real_A.detach()
        return_images["B"] = self.real_B.detach()

        return return_images

    def get_generated_images(self) -> dict:
        return_images = {}

        return_images["fake_B"] = self.fake_B.detach()
        return_images["reconstructed_A"] = self.reconstructed_A.detach()
        return_images["fake_A"] = self.fake_A.detach()
        return_images["reconstructed_B"] = self.reconstructed_B.detach()

        return return_images
