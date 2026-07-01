import dataclasses
from typing import Tuple, Union

@dataclasses.dataclass
class AugmentorConfig:
    # Normalization parameters
    do_normalize: bool = False
    mean: Tuple[float, float, float] = (0.15232372, 0.15232372, 0.15232372)
    std: Tuple[float, float, float] = (0.22015716, 0.22015716, 0.22015716)
    
    # Rotation parameters
    rotation_prob: float = 0.0
    rotation_degrees: int = 15
    
    # Vertical flip parameters
    vflip_prob: float = 0.0
    
    # Color jitter parameters
    color_jitter_prob: float = 0.0
    brightness: Union[float, Tuple[float, float]] = (0.8, 1.2)
    contrast: Union[float, Tuple[float, float]] = (0.8 ,1.3)
    saturation: Union[float, Tuple[float, float]] = 0.5
    hue: Union[float, Tuple[float, float]] = 0.5