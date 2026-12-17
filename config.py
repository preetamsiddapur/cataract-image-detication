"""
config.py
=========
Central configuration for the mini project
"Cataract Detection from Eye Images Using Digital Image Processing".

Every other module imports the paths / parameters from here, so the whole
project can be re-configured from a single place.
"""

from pathlib import Path

# --------------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
NORMAL_DIR = DATASET_DIR / "normal"
CATARACT_DIR = DATASET_DIR / "cataract"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "cataract_model.joblib"
REPORT_TEXT_PATH = MODELS_DIR / "training_report.txt"
REPORT_IMAGE_PATH = MODELS_DIR / "training_report.png"

# ------------------------------------------------------- image processing
IMAGE_SIZE = (256, 256)        # (width, height) used by the resizing step
GAUSSIAN_KERNEL = (5, 5)       # Gaussian blur kernel (noise removal)
MEDIAN_KERNEL = 5              # Median filter kernel (noise removal)
CLAHE_CLIP_LIMIT = 2.0         # CLAHE contrast limit (enhancement)
CLAHE_TILE_GRID = (8, 8)       # CLAHE tile grid size
GLCM_LEVELS = 16               # gray levels used to build the GLCM texture matrix

# ---------------------------------------------------------------- classes
CLASS_NORMAL = 0
CLASS_CATARACT = 1
CLASS_LABELS = {
    CLASS_NORMAL: "NORMAL EYE",
    CLASS_CATARACT: "CATARACT DETECTED",
}
CLASS_FOLDERS = {
    CLASS_NORMAL: NORMAL_DIR,
    CLASS_CATARACT: CATARACT_DIR,
}

# --------------------------------------------------------------- training
RANDOM_STATE = 42
TEST_SIZE = 0.25               # 25 % of the images are held out for testing
CV_FOLDS = 5                   # stratified cross validation folds
MIN_IMAGES_PER_CLASS = 20      # refuse to train with less data than this per class

# Accepted image file extensions for the dataset folder and the upload dialog
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
