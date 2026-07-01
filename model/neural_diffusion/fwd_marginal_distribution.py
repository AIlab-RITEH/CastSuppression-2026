from abc import ABC, abstractmethod
import torch
from torch import nn, Tensor
from typing import Callable
import torch
from model.neural_diffusion.fmd_model import FMDModel
from torch.autograd.functional import jvp
import numpy as np

class ForwardMarginalDistribution(nn.Module, ABC):
    """
    Base class for FMDs that produce z_t and analytic derivatives needed for score-based methods. 
    """

    def __init__(self):
        super().__init__()

    def jvp(self, f: Callable, x: tuple[Tensor, Tensor], v: Tensor) -> tuple[Tensor, ...]:
        """
        Compute Jacobian-vector product wrt time for (mean(t), std(t)) via torch.autograd.functional.jvp. 

        Args:
          f: Function mapping t -> (mean,std). 
          x: Input t wrapped as required by jvp. 
          v: Direction vector (typically ones_like(t)) to obtain d/dt. 

        Returns:
          (mean,std), (dmean/dt, dstd/dt).
        """
        return jvp(f, x, v, create_graph=torch.is_grad_enabled())

    @abstractmethod
    def get_t_dir(self, x0: Tensor, x1: Tensor, t: Tensor):
        """
        Wrapper method for jvp that wraps the multi-input mu_sigma function such that it only takes in t.
        """
        raise NotImplementedError

    def forward(self, eps: Tensor, t: Tensor, x0: Tensor, x1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """
        Compute z, dz/dt, and score given eps ~ N(0, I). 

        Returns:
          z: m + s * eps. 
          dz: dm/dt + ds/dt * eps. 
          score: - eps / s. 
        """
        (m, s), (dm, ds) = self.get_t_dir(x0, x1, t)

        z = m + s * eps
        dz = dm + ds * eps
        score = - eps / s

        return z, dz, score

    def inverse(self, z: Tensor, t: Tensor, x0: Tensor, x1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """
        Invert affine transform to get eps and recompute dz/dt and score at provided z. 

        Returns:
          eps: (z - m)/s. 
          dz: dm/dt + (ds/dt)/s * (z - m). 
          score: (m - z) / s^2. 
        """
        (m, s), (dm, ds) = self.get_t_dir(x0, x1, t)

        eps = (z - m) / s
        dz = dm + ds / s * (z - m)
        score = (m - z) / s ** 2
        
        return eps, dz, score
    

class AffineFMD(ForwardMarginalDistribution):
    """
    FMD of the form F(eps, t, x) = mu() + eps * sigma(),
    where mu() and sigma() are parametrized by neural nets
    """

    def __init__(self, mu_bar: FMDModel, sigma_bar: FMDModel, delta: float = 1e-2):
        """
        Args:
          mu_bar: Parametrization for the mean calculation. 
          sigma_bar: Parametrization for the sigma calculation. 
          delta: Base noise scale at the endpoints (small positive).
        """
        super().__init__()

        self.mu_bar = mu_bar
        self.sigma_bar = sigma_bar
        self.delta = delta

    def _mu(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        return (1 - t)*x0 + t*x1 + t*(1 - t)*self.mu_bar(x0, x1, t) #Eq. 57
    
    #def _sigma(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
    #    return self.delta * torch.pow(self.sigma_bar(x0, x1, t) + 1e-9, t*(1 - t)) #Eq. 58. produces nans without an epsilon and a loss of 10^15 with an epsilon of 1e-9

    def _sigma(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        return torch.exp((1 - t) * np.log(self.delta) + t * (1 - t) * self.sigma_bar(x0, x1, t)) #Equation used in the official NFDM_from_scratch implementation
    
    def get_mu_sigma(self, x0: Tensor, x1: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """
        Convenience accessor for mu and sigma at (x0,x1,t) used for implementing get_t_dir.
        """
        return self._mu(x0, x1, t), self._sigma(x0, x1, t)
    
    def get_t_dir(self, x0: Tensor, x1: Tensor, t: Tensor):
        """
        Return (m,s) and their time-derivatives via a JVP with respect to t. 

        The inner function mu_sigma_t wraps around the get_mu_sigma method so that it only depends on t. 
        mu_sigma_t is then used to calculate the jvp.
        """
        def mu_sigma_t(t_in: Tensor):
            return self.get_mu_sigma(x0, x1, t_in)
        return self.jvp(mu_sigma_t, t, torch.ones_like(t))


class OptimalTransportFMD(ForwardMarginalDistribution):

    def __init__(self):
        super().__init__()

    def get_mu_sigma(self, x0: Tensor, x1: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        return (1 - t)*x0 + t*x1, t + (1 - t)*0.01 #Equations used in the official NFDM_from_scratch implementation
    
    def get_t_dir(self, x0: Tensor, x1: Tensor, t: Tensor):
        """
        Return (m,s) and their time-derivatives via a JVP with respect to t. 

        The inner function mu_sigma_t wraps around the get_mu_sigma method so that it only depends on t. 
        mu_sigma_t is then used to calculate the jvp.
        """
        def get_mu_sigma_t(t_in: Tensor):
            return self.get_mu_sigma(x0, x1, t_in)
        return self.jvp(get_mu_sigma_t, t, torch.ones_like(t))