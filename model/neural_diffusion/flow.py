from model.neural_diffusion.fwd_marginal_distribution import ForwardMarginalDistribution
from model.neural_diffusion.volatility_function import VolatilityFunction
from abc import ABC, abstractmethod
import torch
from torch import Tensor, nn


class Flow(nn.Module, ABC):
    """
    Abstract flow wrapper exposing:
      - fwd_marginal_distr: A forward marginal distribution function.
      - volatility_func: A volatility function.

    Subclasses implement forward/inverse to pair the transform with score-based drift.
    """

    def __init__(self, fwd_marginal_distr: ForwardMarginalDistribution, volatility_function: VolatilityFunction):
        """
        Args:
          fwd_marginal_distr: Parameterization of m(t,x0,x1), s(t,x0,x1) and their t-derivatives. 
          volatility_function: Scalar volatility g(t) for the reverse SDE/ODE. 
        """
        super().__init__()
        self.fwd_marginal_distr = fwd_marginal_distr
        self.volatility_func = volatility_function

    def _score_based_sde_drift(self, dz: Tensor, score: Tensor, g2: Tensor) -> Tensor:
        """
        Construct reverse-time score-based drift:
            f(z,t) = dz/dt - 0.5 * g(t)^2 * score(z,t) 

        Args:
          dz: Time derivative of z_t from the forward transform. 
          score: Conditional score ∇_z log q_phi(z_t | x0,x1). 
          g2: Volatility squared g(t)^2. 

        Returns:
          Reverse-time drift tensor. 
        """
        return dz - 0.5 * g2 * score
    
    @abstractmethod
    def forward(self, t: Tensor, x0: Tensor, x1: Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError
    
    @abstractmethod
    def inverse(self, z: Tensor, t: Tensor, x0: Tensor, x1: Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError
    

class AffineFlow(Flow):
    """
    Type of flow where the underlying ForwardMarginalDistribution is affine in eps:
        z_t = m(t,x0,x1) + s(t,x0,x1) * eps  

    Both forward and inverse paths assemble the score-based drift using g(t)^2. 
    """
    def __init__(self, fwd_marginal_distr: ForwardMarginalDistribution, volatility_function: VolatilityFunction):
        super().__init__(fwd_marginal_distr, volatility_function)
        
    def forward(self, t: Tensor, x0: Tensor, x1: Tensor) -> tuple[Tensor, Tensor]:
        """
        Sample eps, transform to z_t, and return drift and z_t for training. 

        Returns:
          drift: dz/dt - 0.5 g^2 score at (z_t,t). 
          z: z_t sample. 
        """
        eps = torch.randn_like(x0)

        z, dz, score = self.fwd_marginal_distr(eps, t, x0, x1)
        drift = self._score_based_sde_drift(dz, score, self.volatility_func(t)**2)

        return drift, z
    
    def inverse(self, z: Tensor, t: Tensor, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Given z_t, compute dz/dt and score by inverting the transform, then form drift. 

        Returns:
          drift: dz/dt - 0.5 g^2 score at (z,t). 
          dz: Time derivative used to form the drift. 
        """

        _, dz, score = self.fwd_marginal_distr.inverse(z, t, x0, x1)

        drift = self._score_based_sde_drift(dz, score, self.volatility_func(t)**2)

        return drift, dz

