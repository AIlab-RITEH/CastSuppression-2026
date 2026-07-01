from trainer.sanitized_trainer import SanitizedTrainer
from model.cycle_gan import CycleGAN
from model.cycle_diffusion import CycleDiffusionModel
from datetime import datetime

#model = CycleDiffusionModel()
model = CycleGAN()

run_dir = f"MODEL_NAME"
trainer = SanitizedTrainer(model, run_dir, is_train_mode=True, do_wandb=True, similarity_data=True, region_pairing=True)
trainer.train()