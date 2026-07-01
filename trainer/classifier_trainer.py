from config.config import (
    train_batch_size,
    num_workers,
    epochs,
    checkpoint_percentage,
    results_dir,
    train_epoch_data_pair_count,
    train_val_regions,
    val_data_count,
    image_size,
    region_classes
)
from config.dataset_paths import (
    region_train_dataset_csv_path,
    region_validation_dataset_csv_path,
    region_test_dataset_csv_path
)
from utils.file_util import create_directories_if_not_exist
from torch.utils.data import DataLoader
from tqdm import tqdm
from model.classifier_latent_encoder import ClassifierLatentEncoder
from dataset.cast_dataset import CastDataset
import wandb
import os
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)


class ClassifierTrainer:

    def __init__(
        self,
        model,
        run_folder_name: str,
        is_train_mode: bool = True,
        do_wandb: bool = True,
    ):
        self.model = model
        self.do_wandb = do_wandb
        self.is_train_mode = is_train_mode
        self.architecture_type = self._get_model_architecture(type(self.model))
        self._create_all_datasets()
        self._create_all_dataloaders()

        # Create run directory
        self.run_directory = os.path.join(results_dir, run_folder_name)
        if self.is_train_mode and os.path.exists(self.run_directory):
            raise Exception(
                f"Error: run dir should not exist if in training mode. Run dir: {self.run_directory}"
            )
        elif (not self.is_train_mode) and (not os.path.exists(self.run_directory)):
            raise Exception(
                f"Error: if not in training mode, run dir should already exist. Run dir: {self.run_directory}"
            )
        create_directories_if_not_exist(self.run_directory)

        if self.is_train_mode:
            # Calculating checkpoint indices
            self.train_ds_len = len(self.train_dataloader)
            self.train_epoch_checkpoints = self._get_percent_indices(
                self.train_ds_len, checkpoint_percentage
            )

            # Create log file and save model config
            self.log_file_path = os.path.join(
                self.run_directory, f"{self.architecture_type}_{run_folder_name}.log"
            )
            with open(self.log_file_path, "w") as f:
                f.write(
                    f"architecture: {self.architecture_type}, name: {run_folder_name}\n"
                )
                f.write(f"training regions: {train_val_regions} ")
                f.write(f"image size: {image_size} ")

            self.model.save_config(self.run_directory)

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
                    },
                )

    def _get_model_architecture(self, model_type) -> str:
        if model_type == ClassifierLatentEncoder:
            return "ClassifierLatentEncoder"

    def _create_all_datasets(self):
        self.train_dataset = CastDataset(region_train_dataset_csv_path, region_classes, False)
        self.validation_dataset = CastDataset(region_validation_dataset_csv_path, region_classes, False)
        self.test_dataset = CastDataset(region_test_dataset_csv_path, region_classes, False)

    def _create_all_dataloaders(self):
        self.train_dataloader = self._create_dataloader(self.train_dataset, True)
        self.validation_dataloader = self._create_dataloader(self.validation_dataset)
        self.test_dataset = self._create_dataloader(self.test_dataset)

    def _create_dataloader(self, dataset, shuffle=False):
        return DataLoader(dataset, train_batch_size, num_workers=num_workers, pin_memory=True, shuffle=shuffle)

    def _get_percent_indices(self, length: int, percent: int):
        percent_indices = [
            int(length * (i * percent)) for i in range(1, int(1 // percent) + 1)
        ]

        return percent_indices

    def _log_to_wandb(self, log_dict: dict, prefix: str = ""):
        if self.do_wandb:
            log_dict = dict(
                zip([f"{prefix}_{key}" for key in log_dict.keys()], log_dict.values())
            )
            wandb.log(log_dict)

    def _save_losses_to_dict(
        self, losses_dict: dict, current_epoch_losses_dict: dict
    ) -> None:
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

    def _print_losses(self, losses_dict) -> None:
        print("_" * 25)
        for loss_key in losses_dict.keys():
            print(f"{loss_key} = {losses_dict[loss_key]}")
        print("_" * 25)

    def _log_losses_to_file(self, epoch, losses_dict, checkpoint):
        with open(self.log_file_path, "a") as f:
            f.write("\n")
            f.write("_" * 25)
            f.write(
                f"\nEpoch {epoch} {'Checkpoint ' + str(checkpoint) if checkpoint else ''}"
            )
            for loss_key in losses_dict.keys():
                f.write(f"\n\t{loss_key} = {losses_dict[loss_key]}")
            f.write("\n")
            f.write("_" * 25)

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

                avg_val_losses = self._evaluate_epoch(epoch_num)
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

        avg_val_losses = self._evaluate_epoch(epoch_num)
        self._log_losses_to_file(epoch_num, avg_val_losses, checkpoint)

        self.model.save_models(
            self.current_checkpoint_directory, epoch_num, checkpoint
        )

        avg_train_losses = self._average_losses(train_losses)
        self._print_losses(avg_train_losses)
        self._log_losses_to_file(epoch_num, avg_train_losses, False)
        self._log_to_wandb(avg_train_losses, "train")

        return avg_train_losses

    def _evaluate_epoch(self, epoch_num):
        data = self.validation_dataloader
        total = len(self.validation_dataloader)

        loop = tqdm(data, leave=False, unit="batch", mininterval=0, total=total)
        loop.set_description(f"Validation {epoch_num}")

        self.model.eval_mode()
        softmax = torch.nn.LogSoftmax(dim=1)

        all_preds = []
        all_labels = []
        with torch.no_grad():
            validation_losses = {}
            for batch in loop:
                self.model.process_batch(batch)
                self.model.test(losses=True)
                predictions = self.model.predictions
                predictions = torch.argmax(softmax(self.model.predictions), dim=1).cpu().numpy()
                labels = torch.argmax(self.model.region_batch, dim=1).cpu().numpy()

                all_preds.extend(predictions)
                all_labels.extend(labels)

                losses = self.model.get_losses()

                loop.set_postfix(losses)
                self._save_losses_to_dict(validation_losses, losses)

        avg_val_losses = self._average_losses(validation_losses)
        self._log_to_wandb(avg_val_losses, "validation")
        accuracy, precision, recall, f1, class_report, confusion_mat = self._compute_metrics(all_preds, all_labels)
        
        with open(self.log_file_path, "a") as f:
            f.write(f"----- Validation Metrics epoch {epoch_num}-----\n")
            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"Precision: {precision}\n")
            f.write(f"Recall: {recall}\n")
            f.write(f"F1 Score: {f1}\n")
            f.write("\nClassification Report:")
            f.write(class_report)
            f.write("\nConfusion Matrix:")
            f.write(str(confusion_mat))
            f.write("\n")

        if self.do_wandb:
            wandb.log({
                f"validation_accuracy": accuracy,
                f"validation_precision": precision,
                f"validation_recall": recall,
                f"validation_F1_Score": f1,
                f"confusion_matrix": confusion_mat.tolist()
            })
        self._print_losses(avg_val_losses)

        return avg_val_losses
    
    def _compute_metrics(self, preds, labels):
        """Computes accuracy, precision, recall, F1 score, and confusion matrix."""
        accuracy = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
        class_report = classification_report(labels, preds, labels=list(range(0, 17)), target_names=region_classes)
        confusion_mat = confusion_matrix(labels, preds)

        return accuracy, precision, recall, f1, class_report, confusion_mat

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
