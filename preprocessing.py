"""
preprocessing.py
================
Steps 1 to 6 of the Digital Image Processing pipeline.

    1. Image acquisition      -> load_image()
    2. Image resizing         -> resize_image()
    3. Grayscale conversion   -> to_grayscale()
    4. Noise removal          -> remove_noise()
    5. Image enhancement      -> enhance_image()
    6. Image segmentation     -> segment_eye()

run_pipeline() executes all of them in order and returns a ProcessedImage
object that is consumed by features.py and by the GUI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import config


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class ImageValidationError(Exception):
    """Raised when the selected file cannot be used as an eye image."""


# --------------------------------------------------------------------------- #
# Small containers
# --------------------------------------------------------------------------- #
@dataclass
class SegmentedEye:
    """Result of the segmentation step (the lens / pupil region of interest)."""

    method: str                 # human readable name of the segmentation strategy
    center: tuple[int, int]     # (x, y) of the region centre
    radius: int                 # radius of the circular region
    mask: np.ndarray            # uint8 mask, 255 inside the region of interest


@dataclass
class ProcessedImage:
    """All intermediate results produced by the pipeline for one image."""

    path: str
    original: np.ndarray        # resized colour image (step 2)
    grayscale: np.ndarray       # step 3
    denoised: np.ndarray        # step 4
    enhanced: np.ndarray        # step 5
    segmentation: SegmentedEye  # step 6
    roi_pixels: np.ndarray      # 1-D pixel values inside the segmented region
    steps: dict = field(default_factory=dict)   # extra images used by the GUI


# --------------------------------------------------------------------------- #
# 1. Image acquisition
# --------------------------------------------------------------------------- #
def load_image(path: str | Path) -> np.ndarray:
    """Read an image from disk as a BGR OpenCV array."""
    file_path = Path(path)

    if not file_path.is_file():
        raise ImageValidationError(f"The file does not exist:\n{file_path}")

    if file_path.suffix.lower() not in config.VALID_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported file type: "
            f"{file_path.suffix or '(none)'}\n"
            "Please choose a JPG, PNG, BMP, TIF or WEBP image."
        )

    # np.fromfile + imdecode also works with non-English file names on Windows
    buffer = np.fromfile(str(file_path), dtype=np.uint8)
    if buffer.size == 0:
        raise ImageValidationError("The selected file is empty (0 bytes).")

    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageValidationError(
            "The selected file could not be decoded as an image.\n"
            "It may be corrupted or it is not a real image file."
        )
    return image


def validate_eye_image(image: np.ndarray) -> None:
    """Basic suitability checks so that a wrong upload gives a clear message."""
    height, width = image.shape[:2]

    if min(height, width) < 48:
        raise ImageValidationError(
            f"Image is too small ({width} x {height}).\n"
            "Please upload an eye image of at least 48 x 48 pixels."
        )

    if max(height, width) / min(height, width) > 6.0:
        raise ImageValidationError(
            "The image is extremely elongated, so it does not look like a "
            "normal eye photograph.\nPlease upload a regular eye image."
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_intensity = float(gray.mean())
    std_intensity = float(gray.std())

    if std_intensity < 4.0:
        raise ImageValidationError(
            "The image is almost uniform (no visible detail), so no eye "
            "features can be extracted.\nPlease upload a clear eye photograph."
        )

    if mean_intensity < 5.0 or mean_intensity > 250.0:
        raise ImageValidationError(
            "The image is almost completely black or white, so it cannot be "
            "analysed.\nPlease upload a properly exposed eye photograph."
        )


# --------------------------------------------------------------------------- #
# 2. Image resizing
# --------------------------------------------------------------------------- #
def resize_image(image: np.ndarray, size: tuple[int, int] = config.IMAGE_SIZE) -> np.ndarray:
    """Resize to a fixed size while keeping the aspect ratio (letterbox padding).

    Keeping the aspect ratio is important: a simple squeeze to 256 x 256 would
    distort the shape of the eye.
    """
    target_width, target_height = int(size[0]), int(size[1])
    height, width = image.shape[:2]

    scale = min(target_width / width, target_height / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)

    if image.ndim == 2:
        canvas = np.zeros((target_height, target_width), dtype=image.dtype)
    else:
        canvas = np.zeros((target_height, target_width, image.shape[2]), dtype=image.dtype)

    top = (target_height - new_height) // 2
    left = (target_width - new_width) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


# --------------------------------------------------------------------------- #
# 3. Grayscale conversion
# --------------------------------------------------------------------------- #
def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to 8-bit grayscale (luminance)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------------------------------- #
# 4. Noise removal
# --------------------------------------------------------------------------- #
def remove_noise(gray: np.ndarray) -> np.ndarray:
    """Gaussian blur (smooth random noise) followed by a median filter
    (remove salt-and-pepper noise) - both keep the edges reasonably sharp."""
    gaussian = cv2.GaussianBlur(gray, config.GAUSSIAN_KERNEL, sigmaX=0)
    return cv2.medianBlur(gaussian, config.MEDIAN_KERNEL)


# --------------------------------------------------------------------------- #
# 5. Image enhancement
# --------------------------------------------------------------------------- #
def histogram_equalisation(gray: np.ndarray) -> np.ndarray:
    """Global histogram equalisation (classic enhancement technique)."""
    return cv2.equalizeHist(gray)


def clahe_equalisation(gray: np.ndarray) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation.

    CLAHE is preferred here because it enhances local contrast (useful for the
    cloudy lens area) without amplifying the noise of flat regions.
    """
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP_LIMIT,
                            tileGridSize=config.CLAHE_TILE_GRID)
    return clahe.apply(gray)


def enhance_image(gray: np.ndarray, method: str = "clahe") -> np.ndarray:
    """Enhancement step - CLAHE by default, global equalisation on request."""
    if method == "hist":
        return histogram_equalisation(gray)
    return clahe_equalisation(gray)


# --------------------------------------------------------------------------- #
# 6. Image segmentation
# --------------------------------------------------------------------------- #
def segment_eye(gray: np.ndarray) -> SegmentedEye:
    """Segment the eye / lens region of interest.

    Three strategies are tried in order, so the function always returns a
    usable region even for difficult photographs:

        1. Hough circle transform   -> iris / pupil circle
        2. Otsu threshold + largest dark blob -> pupil
        3. Centre circular crop     -> safe fallback
    """
    height, width = gray.shape[:2]
    small_side = min(height, width)
    blurred = cv2.medianBlur(gray, 5)

    # --- strategy 1 : Hough circle transform --------------------------------
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=small_side / 2.0,
        param1=100,
        param2=30,
        minRadius=int(small_side * 0.15),
        maxRadius=int(small_side * 0.48),
    )
    if circles is not None and len(circles[0]) > 0:
        image_centre = np.array([width / 2.0, height / 2.0])
        best = min(
            circles[0],
            key=lambda c: float(np.sum((np.array([c[0], c[1]]) - image_centre) ** 2)),
        )
        centre = (int(round(float(best[0]))), int(round(float(best[1]))))
        radius = int(round(float(best[2])))
        mask = np.zeros_like(gray)
        cv2.circle(mask, centre, radius, 255, thickness=-1)
        return SegmentedEye("Hough circle transform (iris / pupil)", centre, radius, mask)

    # --- strategy 2 : Otsu threshold on the dark pupil ----------------------
    smoothed = cv2.GaussianBlur(gray, (7, 7), 0)
    _, dark_region = cv2.threshold(
        smoothed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    dark_region = cv2.morphologyEx(
        dark_region, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    count, _, stats, centroids = cv2.connectedComponentsWithStats(dark_region, 8)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[largest, cv2.CC_STAT_AREA])
        if area > 0.01 * height * width:
            centre = (int(centroids[largest][0]), int(centroids[largest][1]))
            radius = int(np.sqrt(area / np.pi) * 1.6)
            radius = int(np.clip(radius, small_side * 0.15, small_side * 0.48))
            mask = np.zeros_like(gray)
            cv2.circle(mask, centre, radius, 255, thickness=-1)
            return SegmentedEye("Otsu threshold + largest dark region", centre, radius, mask)

    # --- strategy 3 : fallback ---------------------------------------------
    centre = (width // 2, height // 2)
    radius = int(small_side * 0.35)
    mask = np.zeros_like(gray)
    cv2.circle(mask, centre, radius, 255, thickness=-1)
    return SegmentedEye("Centre-region fallback", centre, radius, mask)


def draw_segmentation(image: np.ndarray, segmentation: SegmentedEye) -> np.ndarray:
    """Overlay the segmented region on the image (used for the GUI display)."""
    if image.ndim == 2:
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        overlay = image.copy()

    centre, radius = segmentation.center, segmentation.radius
    cv2.circle(overlay, centre, radius, (0, 220, 255), 2)
    cv2.circle(overlay, centre, 3, (0, 0, 255), -1)
    cv2.putText(overlay, "segmented ROI", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    return overlay


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(path: str | Path) -> ProcessedImage:
    """Execute steps 1-6 for one image and return every intermediate result."""
    raw = load_image(path)                      # 1. acquisition
    validate_eye_image(raw)                     #    suitability check

    original = resize_image(raw)                # 2. resizing
    gray = to_grayscale(original)               # 3. grayscale
    denoised = remove_noise(gray)               # 4. noise removal
    enhanced = enhance_image(denoised)          # 5. enhancement (CLAHE)
    segmentation = segment_eye(enhanced)        # 6. segmentation
    roi_pixels = enhanced[segmentation.mask > 0]

    steps = {
        "grayscale": gray,
        "denoised": denoised,
        "enhanced": enhanced,
        "segmented": draw_segmentation(enhanced, segmentation),
        "roi": cv2.bitwise_and(enhanced, enhanced, mask=segmentation.mask),
    }

    return ProcessedImage(
        path=str(path),
        original=original,
        grayscale=gray,
        denoised=denoised,
        enhanced=enhanced,
        segmentation=segmentation,
        roi_pixels=roi_pixels,
        steps=steps,
    )
