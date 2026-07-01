from utils.load_datasets import (
    get_paired_training_dataset,
    get_paired_validation_test_datasets,
    get_paired_test_dataset
)
from config.config import (
    train_batch_size,
    test_batch_size,
    num_workers,
    epochs,
    checkpoint_percentage,
    results_dir,
    train_epoch_data_pair_count,
    train_val_regions,
    val_data_count,
    image_size,
    do_evaluate_metrics,
    evaluate_metrics_interval,
    device
)
from utils.file_util import create_directories_if_not_exist
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
from model.base import CommonModel
from model.cycle_gan import CycleGAN
from model.harmonic_gan import HarmonicGAN
from model.cycle_diffusion import CycleDiffusionModel
from model.nfbm import NFBM
from model.cfm import CFM
from testers.nfbm_test import NFBMTester
from testers.cfm_test import CFMTester
import wandb
import os
import torch
import numpy as np


class Trainer:

    def __init__(
        self,
        model,
        run_folder_name: str,
        is_train_mode: bool = True,
        do_wandb: bool = True,
        similarity_data: bool = True,
        region_pairing: bool = True
    ):
        self.model: CommonModel  = model
        self.do_wandb = do_wandb
        self.is_train_mode = is_train_mode
        self.architecture_type = self._get_model_architecture(type(self.model))
        if self.architecture_type == "CycleDiffusionModel" and not self.is_train_mode:
            raise Exception("Trainer cannot be used to generate CycleDiffusionModel images. Use cycle_diffusion_test.py")
        self.similarity_data = similarity_data
        self.region_pairing = region_pairing
        if self.is_train_mode:
            self.batch_size = train_batch_size
        else:
            self.batch_size = test_batch_size
        self.evaluate_metrics = do_evaluate_metrics
        self.evaluate_metrics_interval = evaluate_metrics_interval

        self._create_all_datasets()
        self._create_all_dataloaders()

        # Create run directory
        self.run_directory = os.path.join(results_dir, run_folder_name)
        if self.is_train_mode and os.path.exists(self.run_directory):
            raise Exception(f"Error: run dir should not exist if in training mode. Run dir: {self.run_directory}")
        elif (not self.is_train_mode) and (not os.path.exists(self.run_directory)):
            raise Exception(f"Error: if not in training mode, run dir should already exist. Run dir: {self.run_directory}")
        create_directories_if_not_exist(self.run_directory)

        if self.is_train_mode:
            # Calculating checkpoint indices
            self.train_ds_len = len(self.train_dataloader)
            self.train_epoch_checkpoints = self._get_percent_indices(self.train_ds_len, checkpoint_percentage)

            # Create log file and save model config
            self.log_file_path = os.path.join(self.run_directory, f"{self.architecture_type}_{run_folder_name}.log")
            with open(self.log_file_path, "w") as f:
                f.write(f"architecture: {self.architecture_type}, name: {run_folder_name}\n")
                f.write(f"training regions: {train_val_regions} ")
                f.write(f"image size: {image_size}\n")
                f.write(f"used similarity data: {self.similarity_data}, ")
                f.write(f"used region pairing: {self.region_pairing} ")
            self.model.save_config(self.run_directory)
            self.train_dataset.augmentor.save_config(os.path.join(self.run_directory, "augmentation_config.json"))

            # Init WANDB
            if self.do_wandb:
                wandb.init(
                    project="Cast-Generative-Manipulation",
                    name=run_folder_name,
                    config={
                        "learning_rate": model.config_dict["learning_rate"],
                        "architecture": self.architecture_type,
                        "epochs": epochs,
                        "regions": train_val_regions,
                        "val_data_count": val_data_count,
                        "train_data_count": train_epoch_data_pair_count,
                        "used_similarity_data": self.similarity_data,
                        "used_region_pairing": self.region_pairing,
                    },
                )

    def _get_model_architecture(self, model_type) -> str:
        if model_type == CycleGAN:
            return "CycleGAN"
        elif model_type == HarmonicGAN:
            return "HarmonicGAN"
        elif model_type == CycleDiffusionModel:
            return "CycleDiffusionModel"
        elif model_type == NFBM:
            return "NFBM"
        elif model_type == CFM:
            return "CFM"
        else:
            raise TypeError("Unknown model architecture")

    def _create_all_datasets(self):
        if self.is_train_mode:
            self.train_dataset = get_paired_training_dataset(True, self.similarity_data, self.region_pairing)
            self.validation_dataset, self.test_dataset = (get_paired_validation_test_datasets(True, self.similarity_data, self.region_pairing))
        else:
            self.test_dataset = get_paired_test_dataset(True, self.similarity_data)
            print(len(self.test_dataset))

    def _create_all_dataloaders(self):
        if self.is_train_mode:
            self.train_dataloader = self._create_dataloader(self.train_dataset, shuffle=True)
            self.validation_dataloader = self._create_dataloader(
                self.validation_dataset
            )

        self.test_dataloader = self._create_dataloader(self.test_dataset)

    def _create_dataloader(self, dataset, shuffle=False):
        return DataLoader(dataset, self.batch_size, num_workers=num_workers, pin_memory=True, shuffle=shuffle)

    def _get_percent_indices(self, length: int, percent: int):
        percent_indices = [
            int(length * (i * percent)) for i in range(1, int(1 // percent) + 1)
        ]
        return percent_indices

    def _log_to_wandb(self, log_dict: dict, prefix: str = ""):
        if self.do_wandb:
            log_dict = dict(zip([f"{prefix}_{key}" for key in log_dict.keys()], log_dict.values()))
            wandb.log(log_dict)

    def _save_losses_to_dict(self, losses_dict: dict, current_epoch_losses_dict: dict) -> None:
        for loss_key in current_epoch_losses_dict.keys():
            if loss_key not in losses_dict.keys():
                losses_dict[loss_key] = [current_epoch_losses_dict[loss_key]]
            else:
                losses_dict[loss_key].append(current_epoch_losses_dict[loss_key])

    def _average_losses(self, losses_dict) -> dict:
        averaged_losses = {}
        for loss_key in losses_dict.keys():
            averaged_losses[loss_key] = np.mean(losses_dict[loss_key])

        return averaged_losses

    def _print_to_console(self, dictionary: dict) -> None:
        print("_" * 25)
        for loss_key in dictionary.keys():
            print(f"{loss_key} = {dictionary[loss_key]}")
        print("_" * 25)

    def _log_losses_to_file(self, epoch, losses_dict, checkpoint):
        with open(self.log_file_path, "a") as f:
            f.write("\n")
            f.write("_" * 25)
            f.write(f"\nEpoch {epoch} {'Checkpoint ' + str(checkpoint) if checkpoint else ''}")
            for loss_key in losses_dict.keys():
                f.write(f"\n\t{loss_key} = {losses_dict[loss_key]}")
            f.write("\n")
            f.write("_" * 25)

    def _save_generated_images(
        self,
        images_batch: torch.Tensor,
        images_type: str,
        batch_number: int,
        epoch: int,
        checkpoint: int,
        regions: str,
    ) -> None:
        folder_path = os.path.join(
            self.run_directory,
            "generated_images",
            f"epoch_{epoch}",
            f"checkpoint_{checkpoint}",
            f"batch_{batch_number}",
        )
        create_directories_if_not_exist(folder_path)

        if images_type == "A":
            images_type = images_type.replace("A", "real_cast")
        elif images_type == "B":
            images_type = images_type.replace("B", "real_nocast")
        else:
            images_type = images_type.replace("_A", "_cast")
            images_type = images_type.replace("_B", "_nocast")

        for i, (image, region) in enumerate(zip(images_batch, regions)):
            filename = f"{i}_{images_type}_{region}.png"
            save_image(image, os.path.join(folder_path, filename))

    def _train_epoch(self, epoch_num):
        data = self.train_dataloader
        data_length = self.train_ds_len
        loop = tqdm(
            data,
            leave=True,
            unit="batch",
            mininterval=0,
            total=data_length,
        )
        loop.set_description(f"Epoch {epoch_num}")

        self.model.train_mode()
        train_losses = {}
        checkpoint = 1
        for i, batch in enumerate(loop):
            
            self.model.process_batch(batch)
            self.model.optimize_parameters()

            losses = self.model.get_losses()

            loop.set_postfix(losses)
            self._save_losses_to_dict(train_losses, losses)

            if i in self.train_epoch_checkpoints:
                self.current_checkpoint_directory = os.path.join(
                    self.current_epoch_directory, f"checkpoint_{checkpoint}"
                )
                create_directories_if_not_exist(self.current_checkpoint_directory)

                avg_val_losses = self._evaluate_epoch(epoch_num, checkpoint)
                self._log_losses_to_file(epoch_num, avg_val_losses, checkpoint)

                self.model.save_models(
                    self.current_checkpoint_directory, epoch_num, checkpoint
                )

                self.model.train_mode()
                checkpoint += 1

        #Evaluation after training epoch
        self.current_checkpoint_directory = os.path.join(
            self.current_epoch_directory, f"checkpoint_{checkpoint}"
        )
        create_directories_if_not_exist(self.current_checkpoint_directory)

        avg_val_losses = self._evaluate_epoch(epoch_num, checkpoint)
        self._log_losses_to_file(epoch_num, avg_val_losses, checkpoint)

        self.model.save_models(
            self.current_checkpoint_directory, epoch_num, checkpoint
        )

        avg_train_losses = self._average_losses(train_losses)
        self._print_to_console(avg_train_losses)
        self._log_losses_to_file(epoch_num, avg_train_losses, False)
        self._log_to_wandb(avg_train_losses, "train")

        if self.similarity_data:
            self.train_dataset.create_epoch_data()
        else:
            self.train_dataset.shuffle_new_epoch_dataset()
        
        return avg_train_losses

    def _evaluate_epoch(self, epoch_num, checkpoint):
        data = self.validation_dataloader
        total = len(self.validation_dataloader)

        loop = tqdm(data, leave=False, unit="batch", mininterval=0, total=total)
        loop.set_description(f"Validation {epoch_num}")

        self.model.eval_mode()

        with torch.no_grad():
            validation_losses = {}
            for batch in loop:
                self.model.process_batch(batch)
                self.model.test(losses=True)

                losses = self.model.get_losses()

                loop.set_postfix(losses)
                self._save_losses_to_dict(validation_losses, losses)

        avg_val_losses = self._average_losses(validation_losses)
        self._log_to_wandb(avg_val_losses, "validation")
        self._print_to_console(avg_val_losses)

        if self.evaluate_metrics and epoch_num % self.evaluate_metrics_interval == 0 and checkpoint == len(self.train_epoch_checkpoints):
            if self.architecture_type == "NFBM":
                tester = NFBMTester(device, self.run_directory, epoch_num, checkpoint)
            elif self.architecture_type == "CFM":
                tester = CFMTester(device, self.run_directory, epoch_num, checkpoint)
            else:
                raise NotImplementedError(f"A tester for the {self.architecture_type} model does not exist.")
            
            metrics_dict = tester.run(self.model, self.test_dataloader, evaluate_metrics=True)
            metrics_dict = metrics_dict["ALL"] #Only the metric calculated over all test classes is taken into account
            self._log_to_wandb(metrics_dict, "metrics")
            self._print_to_console(metrics_dict)

        return avg_val_losses

    def test_model(self, test_model_epoch: int, test_model_checkpoint: int) -> None:
        """
        Tests the model. This function should be called externally.

        Args:
            test_model_epoch: epoch of the tested model
            test_model_checkpoint: checkpoint of the tested model
        """
        data = self.test_dataloader
        total = len(self.test_dataloader)

        loop = tqdm(data, leave=False, unit="batch", mininterval=0, total=total)
        loop.set_description("Test")

        self.model.eval_mode()

        with torch.no_grad():
            for i, (cast_batch, nocast_batch, region_projections) in enumerate(loop):
                self.model.process_batch((cast_batch, nocast_batch))
                self.model.test(losses=False)
                image_dict = self.model.get_input_images()

                for images_key in image_dict.keys():
                    self._save_generated_images(
                        image_dict[images_key],
                        images_key,
                        i,
                        test_model_epoch,
                        test_model_checkpoint,
                        region_projections
                    )

                images = self.model.get_generated_images()

                for images_key in images.keys():
                    self._save_generated_images(
                        images[images_key],
                        images_key,
                        i,
                        test_model_epoch,
                        test_model_checkpoint,
                        region_projections
                    )

    def train(self):
        for epoch in range(1, epochs + 1):
            self.current_epoch_directory = os.path.join(
                self.run_directory, f"epochs", f"epoch_{epoch}"
            )
            create_directories_if_not_exist(self.current_epoch_directory)

            print("*" * 25)
            _ = self._train_epoch(epoch)
            print("*" * 25)

            self.model.update_lr(epoch)
