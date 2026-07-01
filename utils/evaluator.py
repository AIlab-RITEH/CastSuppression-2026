from tqdm import tqdm
from torchmetrics.image.fid import FrechetInceptionDistance
from utils.test_utils import *
from config.config import image_size
import torch
import numpy as np
import cv2


class Evaluator:

    def __init__(self, fake_image_paths: list[str], device):
        self.device = device
        
        self.fake_images = []
        for image_path in fake_image_paths:
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image.shape[0] != image_size:
                image = self.resize_image(image)
            self.fake_images.append(image)

    def resize_image(self, image):
        """
        Function for resizing the image to the desired dimensions
        First the image is resized then it is zero-padded to the desired
        size given in the argument
        """
        # Grab the old_size
        _old_size = image.shape[:2]  # old_size is in (height, width) format
        # Calculate new size
        _ratio = float(image_size) / max(_old_size)
        _new_size = tuple([int(_x * _ratio) for _x in _old_size])

        # new_size should be in (width, height) format
        image = cv2.resize(image, (_new_size[1], _new_size[0]))

        # Calculate padding
        _delta_w = image_size - _new_size[1]
        _delta_h = image_size - _new_size[0]
        _top, _bottom = _delta_h // 2, _delta_h - (_delta_h // 2)
        _left, _right = _delta_w // 2, _delta_w - (_delta_w // 2)

        # Pad
        color = [0, 0, 0]

        image = cv2.copyMakeBorder(
            image, _top, _bottom, _left, _right, cv2.BORDER_CONSTANT, value=color
        )
        
        return image
    
    def _load_fid_model(self, model_path):
        fid_model = torch.load(model_path, map_location=torch.device('cpu'))
        fid_model = fid_model.to(device=self.device)

        return fid_model

    def evaluate_fid(self, fid_model):
        loop = tqdm(self.fake_images, leave=False, unit="image", mininterval=0)
        for image in loop:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            rgb_image = torch.tensor(rgb_image, dtype=torch.uint8)
            rgb_image = rgb_image.to(self.device).permute(2, 0, 1).unsqueeze(0)
            fid_model.update(rgb_image, real=False)

        return fid_model.compute()
    
    def _calculate_hist_metrics(self, avg_real_image_hist_path):    
        fake_image_hists = compute_histogram(self.fake_images)    
        avg_real_image_hist = np.load(avg_real_image_hist_path)

        correlations = []
        chisquared_dists = []
        hellinger_dists = []
        intersections = []
        kldivs = []

        for fake_image_hist in fake_image_hists:            
            correlations.append(compare_hist_correlation(fake_image_hist, avg_real_image_hist))
            chisquared_dists.append(compare_hist_chisquared(fake_image_hist, avg_real_image_hist))
            hellinger_dists.append(compare_hist_hellinger(fake_image_hist, avg_real_image_hist))
            intersections.append(compare_hist_intersect(fake_image_hist, avg_real_image_hist))
            kldivs.append(compare_hist_kldiv(fake_image_hist, avg_real_image_hist))

        hist_metrics_dict = {
            "correlations": correlations,
            "chisquared_dists": chisquared_dists,
            "hellinger_dists": hellinger_dists,
            "intersections": intersections,
            "kldivs": kldivs
        }

        return hist_metrics_dict

    def format_metrics_dict(self, metrics_dict: dict):
        """Formats metrics into mean±std strings"""
        def mean_std_str(values):
            return f"{np.mean(values):.4f}±{np.std(values):.4f}"

        return {
            "fid": metrics_dict.get("fid", None),
            "correlation_mean_std": mean_std_str(metrics_dict["correlations"]),
            "correlations": metrics_dict["correlations"],
            "chisquared_mean_std": mean_std_str(metrics_dict["chisquared_dists"]),
            "chisquared_dists": metrics_dict["chisquared_dists"],
            "hellinger_mean_std": mean_std_str(metrics_dict["hellinger_dists"]),
            "hellinger_dists": metrics_dict["hellinger_dists"],
            "intersect_mean_std": mean_std_str(metrics_dict["intersections"]),
            "intersections": metrics_dict["intersections"],
            "kldiv_mean_std": mean_std_str(metrics_dict["kldivs"]),
            "kldivs": metrics_dict["kldivs"],
        }

    def calculate_metrics(self, fid_model_path, avg_real_image_hist_path):
        metrics_dict = self._calculate_hist_metrics(avg_real_image_hist_path)
        fid_model = self._load_fid_model(fid_model_path)
        fid_score = self.evaluate_fid(fid_model)

        metrics_dict["fid"] = fid_score.detach().cpu().item()

        return self.format_metrics_dict(metrics_dict)