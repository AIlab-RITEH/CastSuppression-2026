from model.cycle_gan import CycleGAN
from model.harmonic_gan import HarmonicGAN
from trainer.trainer import Trainer
from config.config import results_dir
import os


run_dir = ""
epoch = 200
checkpoint = 1 #Reminder: some models have 2 checkpoints per epoch some have 4
device = "cuda:1"

model_config_path = os.path.join(results_dir, run_dir, "model_config.json")

#model = CycleGAN(model_config_path, False, device)
model = HarmonicGAN(model_config_path, False, device)
model.load_models(os.path.join(results_dir, run_dir), epoch, checkpoint)

trainer = Trainer(model, run_dir, is_train_mode=False, do_wandb=False, similarity_data=False)
trainer.test_model(epoch, checkpoint)
