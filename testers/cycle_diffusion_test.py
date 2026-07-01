import os
from model.cycle_diffusion_generator import CycleDiffusionGenerator
from model.cycle_diffusion import CycleDiffusionModel
from config.config import results_dir, test_batch_size, num_workers
from tqdm import tqdm
from torch.utils.data import DataLoader
from utils.load_datasets import get_paired_test_dataset
from torchvision.utils import save_image
import torch


device = "cuda:2"
CycleDiffusionModel_dir = "CycleDiffusion_sanitized_2025-12-16_18:53"
CycleDiffusionModel_epoch = 200
CycleDiffusionModel_checkpoint = 1
CycleDiffusionModel_config_path = os.path.join(results_dir, CycleDiffusionModel_dir, "model_config.json")
CycleDiffusionModel_model = CycleDiffusionModel(config_json_path=CycleDiffusionModel_config_path, train=False, device=device)
CycleDiffusionModel_model.load_models(
    os.path.join(results_dir, CycleDiffusionModel_dir),
    CycleDiffusionModel_epoch,
    CycleDiffusionModel_checkpoint,
)

test_dataset = get_paired_test_dataset(do_cache=True, similarity_data=False)
test_dataloader = DataLoader(test_dataset, test_batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
print(len(test_dataset))

total = len(test_dataloader)
loop = tqdm(test_dataloader, leave=False, unit="batch", mininterval=0, total=total)
loop.set_description("Test")
es_steps = 100

cycle_diff_generator = CycleDiffusionGenerator(
    CycleDiffusionModel_model,
    es_steps=es_steps,
    denoising_steps=500,
    refining_steps=20,
)

batch = 0
for i, (cast_images, nocast_images, region_projections) in enumerate(loop):
    cast_images = cast_images.to(device)

    save_path = os.path.join(
        results_dir, CycleDiffusionModel_dir, "generated_images", f"epoch_{CycleDiffusionModel_epoch}", f"checkpoint_{CycleDiffusionModel_checkpoint}_Tes={es_steps}", f"batch_{batch}"
    )
    os.makedirs(save_path, exist_ok=False)

    for j, (image, region_projection) in enumerate(zip(nocast_images, region_projections)):
        filename = f"{j}_real_nocast_{region_projection}.png"
        save_image(image, os.path.join(save_path, filename))

    for j, (image, region_projection) in enumerate(zip(cast_images, region_projections)):
        filename = f"{j}_real_cast_{region_projection}.png"
        save_image(image, os.path.join(save_path, filename))

    generated_image_batch = cycle_diff_generator(cast_images)

    for j, (image, region_projection) in enumerate(zip(generated_image_batch, region_projections)):
        filename = f"{j}_fake_nocast_{region_projection}.png"
        save_image(image, os.path.join(save_path, filename))

    batch += 1
