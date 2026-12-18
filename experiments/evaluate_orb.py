"""Compare ORB match counts on the Gardens Point development experiments."""

import argparse
from functools import cache, partial
from pathlib import Path

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.metrics import recall_at_k
from placelens_vpr.orb import extract_orb, match_orb, match_orb_ratio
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
    args = parser.parse_args()

    dataset = GardensPointDataset(args.dataset_root)
    selected = tuple(EXPERIMENTS) if args.experiment == "all" else (args.experiment,)
    query_indices = DEVELOPMENT_QUERY_INDICES

    @cache
    def descriptors(sequence: str, index: int):
        return extract_orb(dataset.load_image(sequence, index))[1]

    ratio = 0.8
    methods = (
        ("Mutual", match_orb),
        (f"Ratio ({ratio})", partial(match_orb_ratio, ratio=ratio)),
    )
    cutoff_values = (1, 5, 10)
    for experiment in selected:
        query_sequence, reference_sequence = EXPERIMENTS[experiment]
        reference_count = len(dataset.image_paths(reference_sequence))
        print(f"{experiment} development: {len(query_indices)} {query_sequence} queries, "
              f"{reference_count} {reference_sequence} references", flush=True)

        reference_descriptors = [
            descriptors(reference_sequence, index) for index in range(reference_count)
        ]
        query_descriptors = [descriptors(query_sequence, index) for index in query_indices]

        print(f"{'Method':<14} {'Recall@1':>9} {'Recall@5':>9} {'Recall@10':>9}", flush=True)
        for label, match in methods:
            rankings = [
                rank_references([len(match(query, reference)) for reference in reference_descriptors])
                for query in query_descriptors
            ]
            recalls = [
                recall_at_k(rankings, query_indices, k, reference_count=reference_count)
                for k in cutoff_values
            ]
            print(f"{label:<14} " + " ".join(f"{recall:>9.1%}" for recall in recalls), flush=True)
        print()


if __name__ == "__main__":
    main()
