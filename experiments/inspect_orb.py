"""Draw the ORB features on one Gardens Point development image."""

import argparse
from pathlib import Path

import cv2

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.orb import extract_orb


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    parser.add_argument("--output", type=Path, help="Output JPG (default: data/previews/inspect_orb/<frame>.jpg)")
    args = parser.parse_args()

    dataset = GardensPointDataset(args.dataset_root)
    # Available image numbers: 20-29, 70-79, 120-129, 170-179
    image_set, image_number = "day_right", 76
    filename = f"Image{image_number:03d}.jpg"
    output = args.output or project_root / "data/previews/inspect_orb" / f"orb_{image_set}_{filename}"
    image_rgb = dataset.load_image(image_set, image_number)
    keypoints, descriptors = extract_orb(image_rgb)
    if len(keypoints) != len(descriptors):
        raise RuntimeError("Expected one descriptor per keypoint")

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    preview = cv2.drawKeypoints(image_bgr, keypoints, None, color=(40, 240, 80))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), preview):
        raise OSError(f"Could not save the preview: {output}")

    print(f"Image: {image_set}/{filename}")
    print(f"Keypoints: {len(keypoints)}")
    print(f"Descriptors: {descriptors.shape[0]} × {descriptors.shape[1]} bytes")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
