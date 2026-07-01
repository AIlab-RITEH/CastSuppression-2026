from abc import ABC, abstractmethod
from torch import nn, Tensor
from typing import Optional
import torch

class FMDModel(nn.Module, ABC):
    """
    Base class for FMD neural wrappers.

    Stores an underlying nn.Module and defines a common interface forward(x0, x1, t),
    leaving the time wiring (channel vs explicit scalar) to subclasses.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    @abstractmethod
    def forward(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        raise NotImplementedError("The forward function needs to be implemented for the FMDModel class")


class FMDModelUnet(FMDModel):
    """
    FMD model used for the base UNet model.
    """
    def __init__(self, model):
        super().__init__(model)

    def forward(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """
        Concatenate x0, x1, and t along channel dimension and run the underlying UNet.

        Returns:
          Model output tensor with spatial shape of inputs.
        """
        x = self.model(torch.cat([x0, x1, t], dim=1))

        return x

class FMDModelDiffusionUnet(FMDModel):
    """
    FMD model used for the Diffusion UNet model.
    """
    def __init__(self, model):
        super().__init__(model)

    def forward(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """
        Pass concatenated images and scalar time with shape (B,) to the underlying model.

        Returns:
          Model output tensor with spatial shape of inputs.
        """
        x = self.model(torch.cat([x0, x1], dim=1), t[:, 0, 0, 0])

        return x