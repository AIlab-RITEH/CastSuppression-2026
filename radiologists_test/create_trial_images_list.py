import os
import random
import json
from config.config import project_dir, random_state

region_classes = ['WRI', 'THU', 'FOA', 'KNE', 'LOL', 'ANK', 'THI', 'TOE', 'FOP', 'UPA', 'FOO', 'FIN', 'HAP', 'HAN', 'CAL', 'NAV', 'LEG']

def get_real_png_paths(root_folder):
    """
    Return a list of paths (from root_folder) to all PNG files
    whose names contain '_real_' in all batch_* subfolders.
    """
    real_paths = []

    # List entries in the root folder
    for entry in os.listdir(root_folder):
        batch_path = os.path.join(root_folder, entry)

        # Only consider directories that look like "batch_*"
        if os.path.isdir(batch_path) and entry.startswith("batch_"):
            # List files inside this batch directory
            for filename in os.listdir(batch_path):
                # We only want .png files that are "real"
                if filename.endswith(".png") and "real_cast" in filename:
                    full_path = os.path.join(batch_path, filename)
                    real_paths.append(full_path)

    return real_paths

def split_paths_by_region(paths):
    """
    paths: list of full file paths (strings)
    returns: dict { region_class: [paths_with_that_class] }
    """
    # Initialize dictionary with empty lists
    region_dict = {region: [] for region in region_classes}

    for p in paths:
        for region in region_classes:
            if region in p:
                region_dict[region].append(p)
                break  # assume each path belongs to exactly one region

    return region_dict

def pick_three_per_region(region_dict):
    """
    region_dict: dict {region: [list of image paths]}
    seed: int random seed for reproducibility
    returns: dict {region: [3 randomly selected image paths]}
    """
    random.seed(random_state)
    sampled = {}

    for region, paths in region_dict.items():
        if len(paths) < 3:
            raise ValueError(f"Region {region} has only {len(paths)} paths, need at least 3.")
        sampled[region] = random.sample(paths, 3)

    return sampled


if __name__ == "__main__":
    path_list = get_real_png_paths(os.path.join(project_dir, "results/CycleGAN_similarity_unet_layers=4_2025-03-21_18:09/generated_images/epoch_200/checkpoint_2"))
    region_dict = split_paths_by_region(path_list)
    sampled_dict = pick_three_per_region(region_dict)
    print(sampled_dict.keys())
    print([f"{region_classes[i]}: {len(sampled_dict[region_classes[i]])}" for i in range(len(region_classes))])

    with open(os.path.join(project_dir, "radiologists_test/images.json"), "w") as json_file:
        json.dump(sampled_dict, json_file, indent=4)