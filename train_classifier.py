from trainer.classifier_trainer import ClassifierTrainer
from model.classifier_latent_encoder import ClassifierLatentEncoder
from datetime import datetime

model = ClassifierLatentEncoder()
run_dir = f"ClassiferLatentEncoder_{datetime.now().strftime('%d-%m-%y_%H:%M')}"
trainer = ClassifierTrainer(model, run_dir, is_train_mode=True, do_wandb=True)
trainer.train()