from abc import ABC, abstractmethod
import torch
from torch import nn, Tensor


class VolatilityFunction(nn.Module, ABC):
    """
    Base class for time-only volatility schedules g(t).
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, t: Tensor) -> Tensor:
        raise NotImplementedError("The forward function needs to be implemented for the VolatilityFunction class")
    

class VolatilityLinSNR(VolatilityFunction):
    """
    Smooth logistic schedule shaped to mimic a linear SNR. 
    """
    def __init__(self):
        super().__init__()

    def forward(self, t: Tensor) -> Tensor:
        """
        Evaluate g(t) for given time tensor t in [0,1]. 
        """
        return (20 * torch.sigmoid(-10 + 20 * t)) ** 0.5