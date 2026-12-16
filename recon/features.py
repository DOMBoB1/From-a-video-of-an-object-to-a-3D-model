"""Find distinctive spots in a frame (SIFT) and pair up the same spots in two frames."""
import cv2
import numpy as np


def detect_features(image: np.ndarray, n_features: int = 4000, contrast_threshold: float = 0.01):
    """Spot positions in pixels (N, 2) and their 128 number fingerprints (N, 128)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)     # SIFT only looks at brightness
    # 4000 strongest spots at most; contrast 0.01 instead of the usual 0.04 so plain or dim videos still give enough
    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=contrast_threshold)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:                             # nothing found, for example a black frame
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    points = np.float32([kp.pt for kp in keypoints])
    return points, descriptors


def _ratio_matches(matcher, desc_a, desc_b, ratio):
    """Best match in b for each spot of a, if it is clearly better than the second best."""
    best = {}
    for pair in matcher.knnMatch(desc_a, desc_b, k=2):     # best and second best match of each spot
        # Lowe's ratio test: two look alike spots (repeated letters) are too risky, so they are dropped
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            best[pair[0].queryIdx] = pair[0].trainIdx
    return best


def match_features(desc1: np.ndarray, desc2: np.ndarray, ratio: float = 0.75) -> np.ndarray:
    """Pairs (spot in frame 1, spot in frame 2) that are the same point."""
    if len(desc1) < 2 or len(desc2) < 2:
        return np.zeros((0, 2), int)
    matcher = cv2.BFMatcher(cv2.NORM_L2)               # compares every fingerprint with every other one
    forward = _ratio_matches(matcher, desc1, desc2, ratio)
    backward = _ratio_matches(matcher, desc2, desc1, ratio)
    pairs = [(i, j) for i, j in forward.items() if backward.get(j) == i]     # kept only if both agree
    return np.array(pairs, dtype=int).reshape(-1, 2)
