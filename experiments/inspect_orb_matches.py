"""Compare ORB matches for two Gardens Point development image pairs."""

import argparse
from datetime import datetime
from itertools import count
from pathlib import Path

import cv2

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.orb import extract_orb, match_orb, match_orb_ratio


def save_previews(
    output_dir: Path, previews: dict[str, bytes], timestamp: str
) -> list[Path]:
    """Give both JPGs the same run ID and never overwrite a previous preview."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for run_number in count(1):
        run_id = timestamp if run_number == 1 else f"{timestamp}__{run_number:02d}"
        if any(output_dir.glob(f"*__{run_id}.jpg")):
            continue

        saved = []
        try:
            for stem, jpeg in previews.items():
                path = output_dir / f"{stem}__{run_id}.jpg"
                with path.open("xb") as file:
                    saved.append(path)
                    file.write(jpeg)
        except OSError as error:
            for path in saved:
                path.unlink()
            if isinstance(error, FileExistsError):
                continue
            raise
        return saved


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    parser.add_argument("--output-dir", type=Path, default=project_root / "data/previews/inspect_orb_matches")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dataset = GardensPointDataset(args.dataset_root)
    query_sequence, query_index = "day_left", 79
    reference_sequence = "day_right"
    different_place_index = 28
    query_rgb = dataset.load_image(query_sequence, query_index)
    query_points, query_descriptors = extract_orb(query_rgb)
    query_bgr = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
    previews: dict[str, bytes] = {}
    ratio = 0.8

    pairs = (("same_place", query_index), ("different_place", different_place_index))
    for label, reference_index in pairs:
        reference_rgb = dataset.load_image(reference_sequence, reference_index)
        reference_points, reference_descriptors = extract_orb(reference_rgb)
        mutual_count = len(match_orb(query_descriptors, reference_descriptors))
        matches = match_orb_ratio(query_descriptors, reference_descriptors, ratio)
        preview_matches = sorted(matches, key=lambda match: match.distance)[:30]
        preview = cv2.drawMatches(
            query_bgr,
            query_points,
            cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2BGR),
            reference_points,
            preview_matches,
            None,
            matchColor=(40, 220, 80),
            flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS,
        )
        stem = f"{query_sequence}_{query_index:03d}__{reference_sequence}_{reference_index:03d}__{label}__ratio"
        success, jpeg = cv2.imencode(".jpg", preview)
        if not success:
            raise OSError(f"Could not encode the preview for {stem}")
        previews[stem] = jpeg.tobytes()
        print(f"{query_sequence}/Image{query_index:03d}.jpg vs "
              f"{reference_sequence}/Image{reference_index:03d}.jpg")
        print(f"Mutual: {mutual_count} matches. Ratio {ratio}: {len(matches)} matches "
              f"(showing {len(preview_matches)})")

    for output in save_previews(args.output_dir, previews, timestamp):
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
