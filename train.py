from trainer.trainer import Trainer
from model.cycle_gan import CycleGAN
from model.cycle_diffusion import CycleDiffusionModel
from model.harmonic_gan import HarmonicGAN
from model.nfbm import NFBM
from model.cfm import CFM
from datetime import datetime

#model = CycleGAN()
#model = HarmonicGAN()
#model = CycleDiffusionModel()  
model = NFBM()
#model = CFM()

run_dir = f"MODEL_NAME"
trainer = Trainer(model, run_dir, is_train_mode=True, do_wandb=False, similarity_data=False, region_pairing=True)
trainer.train()