from trainer.trainer import Trainer
from utils.sanitized_load_datasets import * 

class SanitizedTrainer(Trainer):
    def __init__(self, model, run_folder_name, is_train_mode = True, do_wandb = True, similarity_data = True, region_pairing = True):
        super().__init__(model, run_folder_name, is_train_mode, do_wandb, similarity_data, region_pairing)

    def _create_all_datasets(self):
        """
        Overrides the original method to use a special dataset creation function.
        """
        if self.is_train_mode:
            self.train_dataset = get_sanitized_paired_training_dataset(True, self.similarity_data, self.region_pairing)
            self.validation_dataset, self.test_dataset = (get_sanitized_paired_validation_test_datasets(True, self.similarity_data, self.region_pairing))
        else:
            self.test_dataset = get_sanitized_paired_test_dataset(True, self.similarity_data)
