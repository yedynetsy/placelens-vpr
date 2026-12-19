"""Compare ORB match counts on the Gardens Point development experiments."""

import argparse
from functools import cache
from pathlib import Path

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.metrics import recall_at_k
from placelens_vpr.orb import (
    extract_orb,
    geometric_inliers,
    match_orb,
    match_orb_ratio,
)
from placelens_vpr.splits import DEVELOPMENT_QUERY_INDICES


# Each pair is (query sequence, reference sequence).
EXPERIMENTS = {
    "E1": ("day_left", "day_right"),
    "E2": ("night_right", "day_right"),
    "E3": ("night_right", "day_left"),
}


def rank_references(scores: list[int]) -> list[int]:
    """Sort by descending score and break ties with the lower reference index."""
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="E1",
                        help="Development experiment to run (default: E1)")
    parser.add_argument("--geometry", choices=("none", "affine", "homography", "both"),
                        default="none", help="RANSAC models to compare (default: none)")
    args = parser.parse_args()

    dataset = GardensPointDataset(args.dataset_root)
    selected = tuple(EXPERIMENTS) if args.experiment == "all" else (args.experiment,)
    query_indices = DEVELOPMENT_QUERY_INDICES

    @cache
    def features(sequence: str, index: int):
        return extract_orb(dataset.load_image(sequence, index))

    geometry_options = {
        "none": (),
        "affine": ("affine",),
        "homography": ("homography",),
        "both": ("affine", "homography"),
    }
    models = geometry_options[args.geometry]
    ratio = 0.8
    ratio_label = f"Ratio ({ratio})"
    for experiment in selected:
        query_sequence, reference_sequence = EXPERIMENTS[experiment]
        reference_count = len(dataset.image_paths(reference_sequence))
        print(f"{experiment} development: {len(query_indices)} {query_sequence} queries, "
              f"{reference_count} {reference_sequence} references", flush=True)
        references = [features(reference_sequence, index) for index in range(reference_count)]
        rankings = {label: [] for label in ("Mutual", ratio_label, *models)}
        for query_index in query_indices:
            query_points, query_descriptors = features(query_sequence, query_index)
            scores = {label: [] for label in rankings}
            for reference_points, reference_descriptors in references:
                matches = match_orb(query_descriptors, reference_descriptors)
                scores["Mutual"].append(len(matches))
                scores[ratio_label].append(len(match_orb_ratio(
                    query_descriptors, reference_descriptors, ratio,
                )))
                for model in models:
                    mask = geometric_inliers(query_points, reference_points, matches, model)
                    scores[model].append(int(mask.sum()))
            for label, values in scores.items():
                rankings[label].append(rank_references(values))

        print(f"{'Method':<20} {'Recall@1':>9} {'Recall@5':>9} {'Recall@10':>9}", flush=True)
        for label, rows in rankings.items():
            recalls = [
                recall_at_k(rows, query_indices, k, reference_count=reference_count)
                for k in (1, 5, 10)
            ]
            display_label = f"Mutual + {label}" if label in models else label
            print(f"{display_label:<20} " + " ".join(f"{recall:>9.1%}" for recall in recalls), flush=True)
        print()


if __name__ == "__main__":
    main()
