import torch
from torch import nn, optim
from model.base import CommonModel
from config.config import device, default_classifier_latent_encoder_config_path
from utils.define_networks import define_classifier

class ClassifierLatentEncoder(CommonModel):
    def __init__(
        self,
        config_json_path: str = default_classifier_latent_encoder_config_path,
        train: bool = True,
        device: str = device,
    ) -> None:
        CommonModel.__init__(self, config_json_path, train, device)
        self._define_networks()

        if self.train:
            self.optimizer = self._define_optimizer(self.config_dict["optimizer"])
            self.loss_function = self._define_loss_function()
        
    def _define_networks(self):
        
        self.classifier = define_classifier(
            self.config_dict["model_name"],
            self.config_dict["num_classes"],
            self.config_dict["backbone_out_features"],
            False if self.train else True,
            False,
            self.device
        )

        self.models["classifier"] = self.classifier
        

    def _define_optimizer(self, optimizer: str) -> optim.Optimizer:
        if optimizer == "adamw":
            return optim.AdamW(
                list(self.models["classifier"].parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["beta1"], 0.999),
            )
        elif optimizer == "adam":
            return optim.AdamW(
                list(self.models["classifier"].parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["beta1"], 0.999),
            )
        else:
            raise NotImplementedError(
                f"{optimizer} not implemented. Try adamw or adam."
            )

    def _define_loss_function(self):
        if self.config_dict["loss_type"] == "crossentropy":
            return nn.CrossEntropyLoss()
        else:
            raise NotImplementedError

    def process_batch(self, batch):
        image_batch, region_batch, is_cast_batch = batch
        self.image_batch = image_batch.to(self.device)
        self.region_batch = region_batch.to(self.device).float()
        is_cast_batch = is_cast_batch.to(self.device)

    def forward(self):
        self.predictions = self.classifier(self.image_batch)
    
    def calculate_losses(self):
        self.loss = self.loss_function(self.predictions, self.region_batch)

    def backward(self, calculate_gradients: bool = True):
        self.calculate_losses()

        if calculate_gradients:
            self.loss.backward()

    def optimize_parameters(self):
        self.forward()

        self.optimizer.zero_grad()
        self.backward()
        self.optimizer.step()
    
    def update_lr(self, current_epoch) -> None:
        if self.config_dict["use_lr_scheduler"] == True:
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.optimizer)

    def get_losses(self) -> dict:
        
        losses = {}

        losses[f"{self.config_dict['loss_type']}"] = self.loss.detach().item()

        return losses