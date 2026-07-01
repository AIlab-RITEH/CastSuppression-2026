from abc import ABC, abstractmethod
from torch import nn, Tensor
from typing import Optional
import torch

class SamplePredictor(nn.Module, ABC):
    """
    Base class wrapper for sample predictor models:
      - nocast_predictor_model: predicts x̂0 (source).
      - cast_predictor_model:  predicts x̂1 (target) when in dual mode.
    """

    def __init__(self, nocast_predictor_model: nn.Module, cast_predictor_model: Optional[nn.Module] = None):
        super().__init__()
        self.nocast_predictor_model = nocast_predictor_model
        self.cast_predictor_model = cast_predictor_model

    def update_sample(self, z: Tensor, t: Tensor, x: Tensor) -> Tensor:
        """
        Stabilized mixing of current latent and raw prediction. Used in the official implementation.
        """
        return (1 - t) * z + (t + 0.01) * x

    @abstractmethod
    def forward(self) -> Tensor:
        raise NotImplementedError("The forward function needs to be implemented for the SamplePredictor class")
    

class SamplePredictorSingle(SamplePredictor):
    """
    Implements the reverse process parameterization that predicts only x̂₀,
    conditioned on x₁ (see Eq. (62) in Appendix C.2 of the NFDM paper).
    """

    def __init__(self, model: nn.Module):
        super().__init__(nocast_predictor_model=model)

    def forward(self, z: Tensor, t: Tensor, x1: Tensor, is_diff_unet: bool = False) -> Tensor:
        """
        Predict x̂0 then apply stabilized update. 

        Args:
          z: Current latent z_t. 
          t: Time tensor (B,1,H,W) for concat; scalar reduced when is_diff_unet=True. 
          x1: Known endpoint.
          is_diff_unet: If True, call model with explicit scalar time; else concat t as channel. 

        Returns:
          x0_hat: Stabilized prediction. 
        """
        if is_diff_unet:
            x0 = self.nocast_predictor_model(torch.cat([z, x1], dim=1), t[:, 0, 0, 0])
        else:
            x0 = self.nocast_predictor_model(torch.cat([z, t, x1], dim=1))
        
        x0 = self.update_sample(z, t, x0) #Update sample function taken from the official implementation

        return x0
    

class SamplePredictorDual(SamplePredictor):
    """
    Implements the reverse process parameterization that predicts both x̂₀ and x̂₁,
    i.e. (x̂₀,₁), as in Eq. (60) in Appendix C.2 of the NFDM paper.
    """

    def __init__(self, nocast_model: nn.Module, cast_model: nn.Module):
        super().__init__(
            nocast_predictor_model=nocast_model,
            cast_predictor_model=cast_model
        )

    def forward(self, z: Tensor, t: Tensor, is_diff_unet: bool = False) -> tuple[Tensor, Tensor]:
        """
        Predict both x̂0 and x̂1, then apply stabilized updates. 

        Args:
          z: Current latent z_t. 
          t: Time tensor (B,1,H,W) for concat; scalar reduced when is_diff_unet=True. 
          is_diff_unet: If True, call models with explicit scalar time; else concat t as channel. 

        Returns:
          x0_hat, x1_hat: Stabilized endpoint predictions. 
        """
        if is_diff_unet:
            x0 = self.nocast_predictor_model(z, t[:, 0, 0, 0])
            x1 = self.cast_predictor_model(z, t[:, 0, 0, 0])
        else:            
            x0 = self.nocast_predictor_model(torch.cat([z, t], dim=1))
            x1 = self.cast_predictor_model(torch.cat([z, t], dim=1))
    
        x0 = self.update_sample(z, t, x0) #Update sample function taken from the official implementation
        x1 = self.update_sample(z, t, x1) #Update sample function taken from the official implementation
        
        return x0, x1