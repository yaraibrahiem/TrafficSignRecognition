

import cv2
import numpy as np
from scipy import ndimage

IMAGE_SIZE = 64

KERNEL_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
    "ellipse": cv2.MORPH_ELLIPSE,
}


# ---------- Acquisition ----------
def read_image(path):
    """Read a color image from disk (BGR)."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


# ---------- Sampling ----------
def resize_image(img, size=IMAGE_SIZE):
    """Resize to size x size. cv2.resize takes (width, height)."""
    height, width = img.shape[:2]
    # INTER_AREA is better for shrinking, INTER_CUBIC for enlarging.
    interpolation = cv2.INTER_AREA if min(height, width) > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interpolation)


# ---------- Channels ----------
def to_gray(img):
    """Convert BGR to grayscale. A grayscale input is returned unchanged."""
    if img.ndim == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_rgb(img):
    """Convert BGR (or grayscale) to RGB for display."""
    code = cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB
    return cv2.cvtColor(img, code)


# ---------- Noise reduction and convolution ----------
def denoise(img, ksize=3, method="gaussian"):
    """Filter the image. method: gaussian / average / median / sharpen / none."""
    if method == "none":
        return img.copy()
    if method == "sharpen":  # fixed 3 x 3 kernel, ksize is not used
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(img, -1, kernel)
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd number")
    if method == "gaussian":
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    if method == "average":
        return cv2.blur(img, (ksize, ksize))
    if method == "median":
        return cv2.medianBlur(img, ksize)
    raise ValueError(f"Unknown filter: {method}")


# ---------- Histograms and contrast ----------
def enhance(img, clip_limit=2.0, tile_size=8):
    """Apply CLAHE to the L (lightness) channel of LAB, so colors are preserved."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def lightness_histogram(img):
    """256-bin histogram of the L channel (or of a grayscale image)."""
    channel = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    return cv2.calcHist([channel], [0], None, [256], [0, 256]).ravel()


# ---------- Main pipeline ----------
def preprocess_stages(img, size=IMAGE_SIZE, ksize=3, method="gaussian"):
    """Return every stage as a dict, for the user interface."""
    resized = resize_image(img, size)
    blurred = denoise(resized, ksize, method)
    return {
        "Original": img,
        "Resized": resized,
        "Grayscale": to_gray(resized),  # shown only, not used by the next stage
        "Blur": blurred,
        "Enhanced": enhance(blurred),
    }


def preprocess_image(img, size=IMAGE_SIZE, use_denoise=True, use_enhance=True):
    """Main function used by Member 3. Returns a color (BGR) size x size image.

    The two flags exist for the pipeline decision experiment (with / without a step).
    """
    result = resize_image(img, size)
    if use_denoise:
        result = denoise(result, ksize=3, method="gaussian")
    if use_enhance:
        result = enhance(result)
    return result


# ---------- Thresholding (experimental) ----------
def get_binary_mask(img, method="otsu", block_size=11, threshold=120, c=2):
    """Binary mask (0 / 255). method: fixed / otsu / adaptive_mean / adaptive_gaussian.

    "adaptive" is the same as "adaptive_gaussian".
    """
    blurred = cv2.GaussianBlur(to_gray(img), (3, 3), 0)
    if method == "fixed":
        return cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)[1]
    if method == "otsu":
        return cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    adaptive_methods = {
        "adaptive": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        "adaptive_gaussian": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        "adaptive_mean": cv2.ADAPTIVE_THRESH_MEAN_C,
    }
    if method not in adaptive_methods:
        raise ValueError(f"Unknown threshold method: {method}")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd number >= 3")
    return cv2.adaptiveThreshold(
        blurred, 255, adaptive_methods[method], cv2.THRESH_BINARY, block_size, c
    )


# ---------- Morphology (experimental) ----------
def clean_mask(mask, op="opening", ksize=3, shape="rect"):
    """op: erosion / dilation / opening / closing / gradient / internal / external / fill."""
    if op == "fill":  # hole filling
        return ndimage.binary_fill_holes(mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(KERNEL_SHAPES[shape], (ksize, ksize))
    if op == "erosion":
        return cv2.erode(mask, kernel)
    if op == "dilation":
        return cv2.dilate(mask, kernel)
    if op == "internal":  # A - erosion(A)
        return cv2.subtract(mask, cv2.erode(mask, kernel))
    if op == "external":  # dilation(A) - A
        return cv2.subtract(cv2.dilate(mask, kernel), mask)
    operations = {
        "opening": cv2.MORPH_OPEN,
        "closing": cv2.MORPH_CLOSE,
        "gradient": cv2.MORPH_GRADIENT,
    }
    if op not in operations:
        raise ValueError(f"Unknown operation: {op}")
    return cv2.morphologyEx(mask, operations[op], kernel)
