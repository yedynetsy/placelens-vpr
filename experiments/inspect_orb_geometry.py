"""Inspect RANSAC on the correct and incorrect references for night frame 020."""

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from inspect_orb_matches import save_previews
from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.orb import extract_orb, geometric_inliers, match_orb


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    parser.add_argument("--output-dir", type=Path, default=project_root / "data/previews/inspect_orb_geometry")
    args = parser.parse_args()

    dataset = GardensPointDataset(args.dataset_root)
    query_rgb = dataset.load_image("night_right", 20)
    query_bgr = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
    query_points, query_desc = extract_orb(query_rgb)
    previews: dict[str, bytes] = {}
    for index, label in ((21, "same_place"), (98, "different_place")):
        reference_rgb = dataset.load_image("day_right", index)
        reference_bgr = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2BGR)
        reference_points, reference_desc = extract_orb(reference_rgb)
        matches = match_orb(query_desc, reference_desc)
        panels = []
        for model in ("affine", "homography"):
            mask = geometric_inliers(query_points, reference_points, matches, model)
            inliers = [match for match, kept in zip(matches, mask) if kept]
            rejected = sorted(
                (match for match, kept in zip(matches, mask) if not kept),
                key=lambda match: match.distance,
            )[:20]
            flags = cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS
            panel = cv2.drawMatches(query_bgr, query_points, reference_bgr, reference_points,
                                    rejected, None, matchColor=(80, 80, 210), flags=flags)
            cv2.drawMatches(query_bgr, query_points, reference_bgr, reference_points,
                            inliers, panel, matchColor=(50, 240, 80),
                            flags=flags | cv2.DRAW_MATCHES_FLAGS_DRAW_OVER_OUTIMG)
            panel = cv2.copyMakeBorder(panel, 46, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
            caption = (f"{model}: {len(inliers)}/{len(matches)} inliers (green) | "
                       f"{len(rejected)} rejected shown (red)")
            cv2.putText(panel, caption, (16, 31), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (245, 245, 245), 1, cv2.LINE_AA)
            panels.append(panel)
            print(f"night_right/020 vs day_right/{index:03d} | {caption}")
        ok, jpeg = cv2.imencode(".jpg", np.vstack(panels))
        if not ok:
            raise OSError(f"Could not encode geometry preview for day_right/{index:03d}")
        previews[f"night_right_020__day_right_{index:03d}__{label}__ransac"] = jpeg.tobytes()

    for path in save_previews(args.output_dir, previews, datetime.now().strftime("%Y%m%d-%H%M%S")):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
