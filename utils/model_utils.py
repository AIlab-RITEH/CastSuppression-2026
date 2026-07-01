import torch
from model.cycle_gan import CycleGAN
from config.config import results_dir, device
import os

def _get_model(model_type, config_class):
    if model_type == "cycle_gan":
        return CycleGAN(config_class)


def load_models(model_type, run_name, epoch, checkpoint) -> None:
    filename = f"{model_type}_epoch{epoch}_checkpoint{checkpoint}.pt"
    path = os.path.join(results_dir, run_name, epoch, checkpoint, filename)

    model_dict = torch.load(path, map_location=str(device))
    config_class = model_dict["config_class"]
    model = _get_model(model_type, config_class)

    model[model_type].load_state_dict(model_dict["model_state"])

    return model