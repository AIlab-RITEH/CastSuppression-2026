import torch
import os
import json
from config.config import device
from abc import ABC, abstractmethod
from utils.lr_scheduler import LrScheduler


class CommonModel(ABC):

    def __init__(
        self, config_json_path: str, train: bool, device: str = device
    ) -> None:
        self.device = device
        self.train = train
        self.models: dict = {}

        with open(config_json_path) as json_file:
            self.config_dict = json.load(json_file)

        if self.config_dict["use_lr_scheduler"] == True:
            self.lr_scheduler = LrScheduler(self.config_dict["lr_scheduler_start_epoch"], 
                                            self.config_dict["lr_scheduler_last_epoch"],
                                            self.config_dict["learning_rate"])
        

    @abstractmethod
    def process_batch(self, batch):
        pass

    @abstractmethod
    def forward(self) -> None:
        pass

    @abstractmethod
    def optimize_parameters(self) -> None:
        pass

    @abstractmethod
    def calculate_losses(self) -> None:
        """Calculate losses but don't update gradients"""
        pass

    @abstractmethod
    def get_losses(self) -> dict:
        pass

    @abstractmethod
    def update_lr(self, current_epoch) -> None:
        pass

    def test(self, losses=False) -> None:
        with torch.no_grad():
            self.forward()
            if losses:
                self.calculate_losses()

    def eval_mode(self) -> None:
        for model in self.models.values():
            model.eval()

    def train_mode(self) -> None:
        for model in self.models.values():
            model.train()

    def set_requires_grad(self, models, requires_grad) -> None:
        if type(models) == list:
            for model in models:
                if model is None:
                    raise ModuleNotFoundError("Model is none")
                else:
                    for model_param in model.parameters():
                        model_param.requires_grad = requires_grad
        else:
            for model_param in models.parameters():
                model_param.requires_grad = requires_grad

    def save_config(self, save_directory):
        with open(os.path.join(save_directory, "model_config.json"), "w") as json_file:
            json.dump(self.config_dict, json_file, indent=4)

    def save_models(self, save_directory, epoch, checkpoint) -> None:
        for model_name in self.models.keys():
            filename = f"{model_name}_epoch{epoch}_checkpoint{checkpoint}.pt"
            save_path = os.path.join(save_directory, filename)

            torch.save(self.models[model_name].state_dict(), save_path)

    def load_models(self, run_dir, epoch, checkpoint) -> None:
        for model_name in self.models.keys():
            filename = f"{model_name}_epoch{epoch}_checkpoint{checkpoint}.pt"
            path = os.path.join(run_dir, "epochs", f"epoch_{epoch}", f"checkpoint_{checkpoint}", filename)

            state_dict = torch.load(path, map_location=str(self.device))

            if hasattr(state_dict, "_metadata"):
                del state_dict._metadata

            self.models[model_name].load_state_dict(state_dict)
