import cv2
import numpy as np
from typing import Union
from data.image_loader import ImageLoader
import matplotlib.pyplot as plt


def compare_hist_correlation(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)


def compare_hist_chisquared(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_CHISQR)


def compare_hist_hellinger(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_HELLINGER)


def compare_hist_intersect(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_INTERSECT)


def compare_hist_bhattacharyya(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)


def compare_hist_kldiv(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_KL_DIV)


def opencv_hist(img: Union[np.ndarray, list[np.ndarray]]):
    if type(img) is np.ndarray:
        img = [img]
    elif not type(img) is list:
        raise TypeError("img must be either list[numpy.ndarray] or numpy.ndarray")

    hist = cv2.calcHist(img, [0], None, [256], [0, 256])
    #hist = cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return hist

def compute_histogram(images):
    """
    Compute normalized 3D RGB histograms from a list of image paths or a single image path.
    Returns a single histogram for one image, or a list of histograms for multiple images.
    """
    if isinstance(images, str):
        images = [images]
    
    histograms = []
    
    for image in images:
        hist = cv2.calcHist(
            [image], 
            [0], # Grayscale channel
            None, 
            [256],  # bins per channel
            [0, 256]
        )
        #hist_normalized = cv2.normalize(hist, hist, norm_type=cv2.NORM_L1).flatten()
        histograms.append(hist)
    
    return histograms[0] if len(histograms) == 1 else histograms

