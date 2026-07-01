import os

project_dir = ""

# default config paths
default_cycle_gan_config_path = os.path.join(
    project_dir, "config", "cycle_gan_config.json"
)
default_harmonic_gan_config_path = os.path.join(
    project_dir, "config", "harmonic_gan_config.json"
)
default_ddim_config_path = os.path.join(project_dir, "config", "ddim_config.json")
default_classifier_latent_encoder_config_path = os.path.join(project_dir, "config", "classifier_config.json")
default_nfbm_config_path = os.path.join(project_dir, "config", "nfbm_config.json")
default_cfm_config_path = os.path.join(project_dir, "config", "cfm_config.json")

# data configs
random_state = 7357
data_split = {"train": 0.8, "val": 0.1, "test": 0.1}
image_size = 256
test_regions = ["CAL", "LEG"]
val_data_count = 50
train_epoch_data_pair_count = 500
train_val_regions = (
    ['WRI', 'THU', 'FOA', 'KNE', 'LOL', 'ANK', 'THI', 'TOE', 'FOP', 'UPA', 'FOO', 'FIN', 'HAP', 'HAN', 'NAV']
)
max_test_data_count = 1000
test_batch_size = 20

# runtime config
device = "cuda:3"
results_dir = os.path.join(project_dir, "results")
train_batch_size = 14
num_workers = 8
checkpoint_percentage = 1
epochs = 1200
use_augmentations = False
do_evaluate_metrics = False #If to evaluate FID and other metrics during training
evaluate_metrics_interval = 25 #Interval of metric evaluation. For example: if set to 50 then the evaluation will trigger on the 50th epoch, 100th, 150th, ... 

# Lr scheduler config
lr_scheduler_start_epoch = 100  # Effective possible value range: [1:epochs+1]
lr_scheduler_end_epoch = epochs + 1

region_classes = ['WRI', 'THU', 'FOA', 'KNE', 'LOL', 'ANK', 'THI', 'TOE', 'FOP', 'UPA', 'FOO', 'FIN',
 'HAP', 'HAN', 'CAL', 'NAV', 'LEG']