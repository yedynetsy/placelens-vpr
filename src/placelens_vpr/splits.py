"""Fixed query split shared by all Gardens Point experiments.

Use development queries for tuning and final queries after freezing settings.
Each experiment searches its full reference sequence in both stages.
"""

from placelens_vpr.datasets import GardensPointDataset

# Ten consecutive frames from each quarter of the route.
_DEVELOPMENT_BLOCK_STARTS = (20, 70, 120, 170)
DEVELOPMENT_QUERY_INDICES = tuple(
    index for start in _DEVELOPMENT_BLOCK_STARTS for index in range(start, start + 10)
)
FINAL_QUERY_INDICES = tuple(
    index
    for index in range(GardensPointDataset.IMAGE_COUNT)
    if index not in DEVELOPMENT_QUERY_INDICES
)
