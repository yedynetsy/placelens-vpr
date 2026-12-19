"""Extract and match ORB features."""

from collections.abc import Sequence
from typing import Literal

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


def match_orb(
    query_descriptors: NDArray[np.uint8],
    reference_descriptors: NDArray[np.uint8],
) -> tuple[cv2.DMatch, ...]:
    """Keep pairs that are each other's nearest neighbor by Hamming distance."""
    if len(query_descriptors) == 0 or len(reference_descriptors) == 0:
        return ()
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    return tuple(matcher.match(query_descriptors, reference_descriptors))


def match_orb_ratio(
    query_descriptors: NDArray[np.uint8],
    reference_descriptors: NDArray[np.uint8],
    ratio: float = 0.8,
) -> tuple[cv2.DMatch, ...]:
    """Keep a query's best Hamming match if it clearly beats its runner-up."""
    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1")
    if len(query_descriptors) == 0 or len(reference_descriptors) < 2:
        return ()

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    neighbors = matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
    return tuple(
        best for best, runner_up in neighbors
        if best.distance < ratio * runner_up.distance
    )


GeometryModel = Literal["affine", "homography"]


def geometric_inliers(
    query_points: Sequence[cv2.KeyPoint],
    reference_points: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
    model: GeometryModel,
) -> NDArray[np.bool_]:
    """Return a RANSAC inlier mask in match order, using reference-image pixels."""
    if model not in ("affine", "homography"):
        raise ValueError(f"Unknown geometry model: {model!r}")
    minimum = 3 if model == "affine" else 4
    if len(matches) < minimum:
        return np.zeros(len(matches), dtype=np.bool_)

    source = np.asarray([query_points[m.queryIdx].pt for m in matches], dtype=np.float32)
    target = np.asarray([reference_points[m.trainIdx].pt for m in matches], dtype=np.float32)
    if model == "affine":
        transform, mask = cv2.estimateAffine2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=2000, confidence=0.99, refineIters=0,
        )
    else:
        transform, mask = cv2.findHomography(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=2000, confidence=0.99,
        )
    if transform is None or mask is None or not np.isfinite(transform).all():
        return np.zeros(len(matches), dtype=np.bool_)
    return mask.ravel().astype(np.bool_)
