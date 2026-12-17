"""
features.py
===========
Step 7 of the pipeline: feature extraction.

For every image the following groups of features are computed:

    * brightness / contrast  -> mean, standard deviation, entropy
    * sharpness / structure  -> variance of the Laplacian, edge density
    * texture                -> Gray Level Co-occurrence Matrix (GLCM)
                                contrast, dissimilarity, homogeneity,
                                energy, correlation
    * region of interest     -> statistics inside the segmented lens region
    * colour                 -> mean and standard deviation of B, G, R

A clinically relevant observation is used here: a cataract makes the lens
look cloudy / milky, which increases the brightness inside the segmented
region while reducing the local contrast and texture detail.
"""

from __future__ import annotations

import cv2
import numpy as np

import config
from preprocessing import ProcessedImage

# Order matters: the model is trained on this exact order.
FEATURE_NAMES = [
    "brightness_mean",
    "brightness_std",
    "entropy",
    "laplacian_variance",
    "edge_density",
    "roi_brightness_mean",
    "roi_brightness_std",
    "roi_entropy",
    "roi_brightness_ratio",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "colour_mean_b",
    "colour_mean_g",
    "colour_mean_r",
    "colour_std_b",
    "colour_std_g",
    "colour_std_r",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _entropy(pixels: np.ndarray) -> float:
    """Shannon entropy (in bits) of an 8-bit intensity distribution."""
    if pixels.size == 0:
        return 0.0
    counts = np.bincount(pixels.ravel().astype(np.int64), minlength=256).astype(np.float64)
    probabilities = counts / counts.sum()
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _edge_density(gray: np.ndarray) -> float:
    """Fraction of pixels that Canny marks as an edge."""
    edges = cv2.Canny(gray, 50, 150)
    return float(np.count_nonzero(edges) / edges.size)


def _shifted_pairs(quantised: np.ndarray, dy: int, dx: int):
    """Return the pixel pairs (a, b) that are `dy, dx` apart (no wraparound)."""
    height, width = quantised.shape
    if dy >= 0:
        rows_a, rows_b = slice(dy, height), slice(0, height - dy)
    else:
        rows_a, rows_b = slice(0, height + dy), slice(-dy, height)
    if dx >= 0:
        cols_a, cols_b = slice(dx, width), slice(0, width - dx)
    else:
        cols_a, cols_b = slice(0, width + dx), slice(-dx, width)
    return quantised[rows_a, cols_a].ravel(), quantised[rows_b, cols_b].ravel()


def _glcm_matrix(gray: np.ndarray, levels: int = config.GLCM_LEVELS) -> np.ndarray:
    """Normalised, symmetric Gray Level Co-occurrence Matrix.

    The image is quantised to `levels` gray levels and the co-occurrence
    matrix is averaged over the four classic directions
    (0, 45, 90 and 135 degrees) with a distance of one pixel.
    """
    quantised = np.clip(gray.astype(np.float32) * (levels / 256.0),
                        0, levels - 1).astype(np.uint8)

    matrix = np.zeros((levels, levels), dtype=np.float64)
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1)):
        first, second = _shifted_pairs(quantised, dy, dx)
        if first.size == 0:
            continue
        linear_index = first.astype(np.int64) * levels + second.astype(np.int64)
        counts = np.bincount(linear_index, minlength=levels * levels)
        matrix += counts.reshape(levels, levels)

    matrix = matrix + matrix.T          # symmetrise
    total = matrix.sum()
    if total <= 0:
        return matrix
    return matrix / total


def _glcm_features(matrix: np.ndarray) -> dict[str, float]:
    """The five classic Haralick features derived from the GLCM."""
    levels = matrix.shape[0]
    i, j = np.indices((levels, levels), dtype=np.float64)
    difference = i - j

    mu_i = float(np.sum(i * matrix))
    mu_j = float(np.sum(j * matrix))
    sigma_i = float(np.sqrt(np.sum(matrix * (i - mu_i) ** 2)))
    sigma_j = float(np.sqrt(np.sum(matrix * (j - mu_j) ** 2)))

    if sigma_i * sigma_j > 1e-9:
        correlation = float(np.sum(matrix * (i - mu_i) * (j - mu_j)) / (sigma_i * sigma_j))
    else:
        correlation = 0.0

    return {
        "glcm_contrast": float(np.sum(matrix * difference ** 2)),
        "glcm_dissimilarity": float(np.sum(matrix * np.abs(difference))),
        "glcm_homogeneity": float(np.sum(matrix / (1.0 + np.abs(difference)))),
        "glcm_energy": float(np.sum(matrix ** 2)),
        "glcm_correlation": correlation,
    }


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def extract_feature_dict(processed: ProcessedImage) -> dict[str, float]:
    """Compute every feature of one processed image as a named dictionary."""
    enhanced = processed.enhanced
    roi_pixels = processed.roi_pixels

    global_mean = float(enhanced.mean())
    roi_mean = float(roi_pixels.mean()) if roi_pixels.size else global_mean
    roi_std = float(roi_pixels.std()) if roi_pixels.size else 0.0

    features: dict[str, float] = {
        # --- brightness / contrast -----------------------------------------
        "brightness_mean": global_mean,
        "brightness_std": float(enhanced.std()),
        "entropy": _entropy(enhanced),
        # --- sharpness / structure -----------------------------------------
        "laplacian_variance": float(cv2.Laplacian(enhanced, cv2.CV_64F).var()),
        "edge_density": _edge_density(enhanced),
        # --- segmented region of interest ----------------------------------
        "roi_brightness_mean": roi_mean,
        "roi_brightness_std": roi_std,
        "roi_entropy": _entropy(roi_pixels),
        "roi_brightness_ratio": roi_mean / global_mean if global_mean > 1e-6 else 0.0,
    }

    # --- texture (GLCM) -----------------------------------------------------
    features.update(_glcm_features(_glcm_matrix(enhanced)))

    # --- colour information -------------------------------------------------
    colour_means: dict[str, float] = {}
    colour_stds: dict[str, float] = {}
    for channel, name in enumerate("bgr"):
        channel_values = processed.original[:, :, channel].astype(np.float64)
        colour_means[f"colour_mean_{name}"] = float(channel_values.mean())
        colour_stds[f"colour_std_{name}"] = float(channel_values.std())
    features.update(colour_means)
    features.update(colour_stds)

    return features


def extract_features(processed: ProcessedImage) -> np.ndarray:
    """Return the feature vector in the exact order of FEATURE_NAMES."""
    values = extract_feature_dict(processed)
    return np.array([values[name] for name in FEATURE_NAMES], dtype=np.float64)
