import torch
from config.config import default_harmonic_gan_config_path, device
from model.cycle_gan import CycleGAN
from itertools import combinations
import torch.nn.functional as F

class HarmonicGAN(CycleGAN):

    def __init__(
        self,
        config_json_path: str = default_harmonic_gan_config_path,
        train: bool = True,
        device: str = device,
    ) -> None:
        super().__init__(config_json_path, train, device)
        self.sigma = self.config_dict["sigma"]
        self.harmonic_lambda = self.config_dict["harmonic_lambda"]
        self.image_patch_size = self.config_dict["image_patch_size"]
                
    def _soft_histogram(
        self, image_patches: torch.Tensor, bins=16, value_range=(0.0, 1.0)
    ):
        batch_size, num_patches, channels, width, height = image_patches.shape
        
        bin_width = (value_range[1] - value_range[0]) / bins
        bin_centers = torch.linspace(
            start=value_range[0] + bin_width / 2,
            end=value_range[1] - bin_width / 2,
            steps=bins,
            device=image_patches.device,
        )

        # Calculate Histogram for each patch in each batch
        flattened_patches = image_patches.view(batch_size, num_patches, channels, -1)
        distances = torch.abs(
            flattened_patches.unsqueeze(4)
            - bin_centers.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        )
        weights = torch.clamp(1 - distances / bin_width, min=0)
        hist = torch.sum(weights, dim=3)

        # Normalize histogram for each patch in each batch
        max_hist_value = width * height
        hist /= max_hist_value

        # Return shape: (batch, patch, channels, bins)
        return hist

    def _extract_patches(self, images_tensor: torch.Tensor, patch_size: int):
        # images_tensor shape: [B, C, W, H]
        batch_size, channels, width, height = images_tensor.shape

        patches = F.unfold(
            images_tensor,
            kernel_size=patch_size,
            stride=patch_size
        )  # shape: [B, C * patch_size * patch_size, num_patches]

        # Rearrange to [B, num_patches, C, patch_size, patch_size]
        num_patches = patches.shape[-1]
        patches = patches.transpose(1, 2)  # [B, num_patches, C * ps * ps]
        patches = patches.reshape(batch_size, num_patches, channels, patch_size, patch_size)

        return patches

    def _compute_affinity(
        self, patch_histogram1: torch.Tensor, patch_histogram2: torch.Tensor
    ):
        # torch tensors are of shape (patch, channel, bin)
        dist = torch.sum(torch.abs(patch_histogram1 - patch_histogram2), dim=2)
        total_dist = torch.sum(dist, dim=1)  # Sum across the channels
        affinity = torch.exp(-total_dist / (self.sigma**2))

        return affinity

    def _compute_smoothness_term(
        self, affinity_histograms: torch.Tensor, target_histograms: torch.Tensor
    ):
        # Both tensors are shape: [batch, num_patches, channels, bins]
        B, P, C, bins = target_histograms.shape

        # Compute pairwise distances between target histograms
        # Resulting shape: [B, P, P, C]
        diff = torch.abs(
            target_histograms.unsqueeze(2) - target_histograms.unsqueeze(1)
        ).sum(dim=-1)

        # Sum over channels to get total distance per pair
        total_dist = diff.sum(dim=-1)  # [B, P, P]

        # Compute pairwise affinities between affinity histograms
        affinity_diff = torch.abs(
            affinity_histograms.unsqueeze(2) - affinity_histograms.unsqueeze(1)
        ).sum(dim=-1).sum(dim=-1)  # [B, P, P]
        affinity = torch.exp(-affinity_diff / (self.sigma**2))  # [B, P, P]

        # Exclude diagonal (i == j)
        mask = ~torch.eye(P, dtype=torch.bool, device=target_histograms.device)
        total_dist = total_dist * mask
        affinity = affinity * mask

        # Smoothness term: sum over all unique pairs
        smoothness_term = torch.sum(affinity * total_dist)

        return smoothness_term

    def _calculate_harmonic_loss_G_A(self):
        harmonic_loss = 0.0

        # G_A harmonic loss
        real_A_histograms = self._soft_histogram(
            self._extract_patches(self.real_A, self.image_patch_size)
        )
        fake_B_histograms = self._soft_histogram(
            self._extract_patches(self.fake_B, self.image_patch_size)
        )

        harmonic_loss += self._compute_smoothness_term(
            real_A_histograms, fake_B_histograms
        )

        reconstructed_A_histograms = self._soft_histogram(
            self._extract_patches(self.reconstructed_A, self.image_patch_size)
        )

        harmonic_loss += self._compute_smoothness_term(
            fake_B_histograms, reconstructed_A_histograms
        )

        return harmonic_loss * self.harmonic_lambda

    def _calculate_harmonic_loss_G_B(self):
        harmonic_loss = 0.0

        # G_B harmonic loss
        real_B_histograms = self._soft_histogram(
            self._extract_patches(self.real_B, self.image_patch_size)
        )
        fake_A_histograms = self._soft_histogram(
            self._extract_patches(self.fake_A, self.image_patch_size)
        )

        harmonic_loss += self._compute_smoothness_term(
            real_B_histograms, fake_A_histograms
        )

        reconstructed_B_histograms = self._soft_histogram(
            self._extract_patches(self.reconstructed_B, self.image_patch_size)
        )

        harmonic_loss += self._compute_smoothness_term(
            fake_A_histograms, reconstructed_B_histograms
        )

        return harmonic_loss * self.harmonic_lambda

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

        self.harmonic_loss_G_A = self._calculate_harmonic_loss_G_A()
        self.harmonic_loss_G_B = self._calculate_harmonic_loss_G_B()

        # sum all losses and propagate them through generator
        self.loss_generator = (
            self.gan_loss_G_A
            + self.gan_loss_G_B
            + self.cycle_loss_A
            + self.cycle_loss_B
            + self.loss_identity_A
            + self.loss_identity_B
            + self.harmonic_loss_G_A
            + self.harmonic_loss_G_B
        )

        if calculate_gradients:
            self.loss_generator.backward()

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
        losses["harmonic_loss_G_A"] = self.harmonic_loss_G_A.detach().item()
        losses["harmonic_loss_G_B"] = self.harmonic_loss_G_B.detach().item()

        return losses
