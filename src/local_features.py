import time

import cv2
import numpy as np

WORKING_SIZE = 192
RATIO = 0.75
METHODS = ("sift", "orb")


def to_gray_working(img, size=WORKING_SIZE):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)


def rotate_scale(gray, angle=25, scale=0.8):
    height, width = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, scale)
    return cv2.warpAffine(gray, matrix, (width, height))


def detect(gray, method):
    detector = cv2.SIFT_create() if method == "sift" else cv2.ORB_create()
    return detector.detectAndCompute(gray, None)


def ratio_matches(descriptors_first, descriptors_second, method, ratio=RATIO):
    if descriptors_first is None or descriptors_second is None:
        return []
    if len(descriptors_first) < 2 or len(descriptors_second) < 2:
        return []
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    pairs = cv2.BFMatcher(norm).knnMatch(descriptors_first, descriptors_second, k=2)
    kept = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return sorted(kept, key=lambda match: match.distance)


def run_method(gray_first, gray_second, method, ratio=RATIO, max_draw=60):
    start = time.perf_counter()
    keypoints_first, descriptors_first = detect(gray_first, method)
    keypoints_second, descriptors_second = detect(gray_second, method)
    matches = ratio_matches(descriptors_first, descriptors_second, method, ratio)
    elapsed_ms = (time.perf_counter() - start) * 1000

    drawing = cv2.drawMatchesKnn(
        gray_first, keypoints_first, gray_second, keypoints_second,
        [[m] for m in matches[:max_draw]], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    if descriptors_first is None:
        descriptor_shape, bytes_per_descriptor = (0, 0), 0
    else:
        descriptor_shape = descriptors_first.shape
        bytes_per_descriptor = descriptors_first.shape[1] * descriptors_first.itemsize
    return {
        "keypoints_first": len(keypoints_first),
        "keypoints_second": len(keypoints_second),
        "descriptor_shape": descriptor_shape,
        "bytes_per_descriptor": bytes_per_descriptor,
        "kept_matches": len(matches),
        "time_ms": elapsed_ms,
        "drawing": cv2.cvtColor(drawing, cv2.COLOR_BGR2RGB),
    }


def compare_methods(img, angle=25, scale=0.8, ratio=RATIO):
    first = to_gray_working(img)
    second = rotate_scale(first, angle, scale)
    results = {method: run_method(first, second, method, ratio) for method in METHODS}
    return first, second, results


def count_keypoints(img, method, size=None):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if size is not None:
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC)
    keypoints, _ = detect(gray, method)
    return len(keypoints)
