"""Extract ORB keypoints and binary descriptors from RGB images."""

import cv2
import numpy as np
from numpy.typing import NDArray


def extract_orb(
    image_rgb: NDArray[np.uint8],
) -> tuple[tuple[cv2.KeyPoint, ...], NDArray[np.uint8]]:
    """Return keypoints and their descriptors in the same order."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create()
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.empty((0, orb.descriptorSize()), dtype=np.uint8)
    return tuple(keypoints), descriptors
