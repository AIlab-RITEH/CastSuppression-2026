import json
import dataclasses
from datetime import datetime
from pathlib import Path
from torchvision import transforms
from typing import Union, Optional
from config.augmentor_config import AugmentorConfig
from config.config import image_size

class Augmentor:
    def __init__(self, config: Optional[AugmentorConfig] = None):
        self.config = config if config else AugmentorConfig()
        self._last_save_path = None

    def normalize(self) -> transforms.Normalize:
        return transforms.Normalize(mean=self.config.mean, std=self.config.std)

    def random_rotation(self) -> transforms.RandomApply:
        return transforms.RandomApply(
            [transforms.RandomRotation(self.config.rotation_degrees, expand=True)],
            p=self.config.rotation_prob
        )

    def random_vertical_flip(self) -> transforms.RandomVerticalFlip:
        return transforms.RandomVerticalFlip(p=self.config.vflip_prob)

    def color_jitter(self) -> transforms.RandomApply:
        return transforms.RandomApply(
            [transforms.ColorJitter(
                brightness=self.config.brightness,
                contrast=self.config.contrast,
                saturation=self.config.saturation,
                hue=self.config.hue
            )],
            p=self.config.color_jitter_prob
        )

    def resize(self, image_size) -> transforms.Resize:
        """Return a transform that resizes the image to the given size (H, W)."""
        return transforms.Resize((image_size, image_size))

    def compose_all_transforms(self, to_tensor=False) -> transforms.Compose:        
        transform_list = [
            self.random_vertical_flip(),
            self.color_jitter(),
            self.random_rotation(),
            self.resize(image_size)
        ]

        if self.config.do_normalize:
            transform_list.append(self.normalize())

        if to_tensor:
            transform_list.insert(0, transforms.ToTensor())
            
        return transforms.Compose(transform_list)

    def save_config(self, path: Union[str, Path]) -> None:
        """Save current configuration to JSON with metadata"""
        path = Path(path)
        config_dict = dataclasses.asdict(self.config)
        
        config_dict["_metadata"] = {
            "save_time": datetime.now().isoformat(),
        }

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, 'w') as f:
                json.dump(config_dict, f, indent=2, default=self._json_serializer)
            
            self._last_save_path = path.resolve()
            
        except (TypeError, OverflowError) as e:
            raise ValueError(f"Config serialization failed: {str(e)}") from e
        except IOError as e:
            raise RuntimeError(f"Failed to write config to {path}: {str(e)}") from e

    def _json_serializer(self, obj):
        """Handle non-standard JSON types"""
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        raise TypeError(f"Type {type(obj)} not serializable")

    @property
    def last_saved_config_path(self) -> Optional[Path]:
        """Get path of last successfully saved config"""
        return self._last_save_path