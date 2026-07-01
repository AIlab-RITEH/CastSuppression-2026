from utils.evaluator import Evaluator
import os
from config.config import results_dir, project_dir
import pandas as pd
import pickle

REGIONS = [
    "ANK",
    "CAL",
    "FIN",
    "FOA",
    "FOO",
    "FOP",
    "HAN",
    "HAP",
    "KNE",
    "LEG",
    "LOL",
    "NAV",
    "THI",
    "THU",
    "TOE",
    "UPA",
    "WRI",
    "ALL",
]

def list_png_files(folder_path):
    png_files = []
    for folder in os.listdir(folder_path):
        for file in os.listdir(os.path.join(folder_path, folder)):
            if ".png" in file:
                png_files.append(os.path.join(folder_path, folder, file))
    return png_files


def evaluate_metrics(run_dir, epoch, checkpoint, file_name, device, img_size=256, checkpoint_suffix = ""):
    folder_path = os.path.join(
        results_dir, run_dir, "generated_images", f"epoch_{epoch}", f"checkpoint_{checkpoint}{checkpoint_suffix}"
    )

    metrics_save_dir = os.path.join(project_dir, "evaluation_results", run_dir)
    os.makedirs(metrics_save_dir, exist_ok=False)

    png_files = list_png_files(folder_path)
    FID_MODELS_FOLDER_PATH = "model/fid_models"
    AVG_HISTOGRAMS_FOLDER = f"model/avg_histograms/avg_histograms_img={img_size}"

    csv_data_list = []
    pickle_data = {}

    list_keys = [
        "correlations", "chisquared_dists", "hellinger_dists", "intersections", "kldivs"
    ]

    for region in REGIONS:
        print(f"Calculating metrics for {region}")
        gen_nocast_paths = []
        for png_file in png_files:
            png_filename = png_file.split("/")[-1]
            if "fake_nocast" in png_filename:
                if region == "ALL":
                    gen_nocast_paths.append(png_file)
                elif region in png_filename:
                    gen_nocast_paths.append(png_file)

        if len(gen_nocast_paths) == 0:
            print(f"Region {region} has no generated images")
            continue

        evaluator = Evaluator(gen_nocast_paths, device=device)
        region_data = evaluator.calculate_metrics(
            os.path.join(FID_MODELS_FOLDER_PATH, f"fid_model_{region}.pt"),
            os.path.join(AVG_HISTOGRAMS_FOLDER, f"avg_image_hist_{region}.npy")
        )
        region_data["region"] = region

        pickle_data[region_data["region"]] = {key: region_data[key] for key in list_keys}

        csv_data = {key: region_data[key] for key in region_data if key not in list_keys}
        csv_data_list.append(csv_data)

    pickle_file_path = os.path.join(metrics_save_dir, f"{file_name}.pkl")
    with open(pickle_file_path, "wb") as f:
        pickle.dump(pickle_data, f)

    csv_file_path = os.path.join(metrics_save_dir, f"{file_name}.csv")
    df = pd.DataFrame(csv_data_list, columns=["region",
                                              "fid",
                                              "correlation_mean_std",
                                              "chisquared_mean_std",
                                              "hellinger_mean_std",
                                              "intersect_mean_std",
                                              "kldiv_mean_std"])
    df.to_csv(csv_file_path, index=False)


if __name__ == "__main__":
    device = "cuda:2"
    models_to_evaluate_dict = [
        
    ]


    for model in models_to_evaluate_dict:
        print(f"-------------------------------------------")
        print(f"Calculating metrics for {model['run_dir']}:")
        evaluate_metrics(model["run_dir"], model["epoch"], model["checkpoint"], model["file_name"], model["device"], model["img_size"], model["checkpoint_suffix"])
        print(f"-------------------------------------------")
