"""Load the three aligned Gardens Point Walking image sequences."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image


class GardensPointDataset:
    """Validate image paths at startup and decode images only when requested.

    Images retain their original resolution. RGB channel order is used throughout
    this interface; OpenCV callers must explicitly convert when BGR is required.
    """

    SEQUENCES = ("day_left", "day_right", "night_right")
    IMAGE_COUNT = 200

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self._paths: dict[str, tuple[Path, ...]] = {}
        expected = tuple(f"Image{i:03d}.jpg" for i in range(self.IMAGE_COUNT))
        for sequence in self.SEQUENCES:
            folder = self.root / sequence
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing sequence folder: {folder}")
            actual = {p.name for p in folder.iterdir()
                      if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}}
            missing = sorted(set(expected) - actual)
            unexpected = sorted(actual - set(expected))
            if missing or unexpected:
                raise ValueError(
                    f"Invalid sequence {sequence}: missing={missing}, "
                    f"unexpected={unexpected}"
                )
            self._paths[sequence] = tuple(folder / name for name in expected)

    def image_paths(self, sequence: str) -> tuple[Path, ...]:
        """Return immutable paths ordered by image index (0–199)."""
        if sequence not in self._paths:
            raise ValueError(
                f"Unknown sequence {sequence!r}; choose from {self.SEQUENCES}"
            )
        return self._paths[sequence]

    def load_image(self, sequence: str, index: int) -> NDArray[np.uint8]:
        """Read one image as an H × W × 3 RGB uint8 array."""
        paths = self.image_paths(sequence)
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Image index must be an integer")
        if not 0 <= index < self.IMAGE_COUNT:
            raise IndexError(f"Image index must be between 0 and {self.IMAGE_COUNT - 1}")
        path = paths[index]
        try:
            with Image.open(path) as image:
                return np.array(image.convert("RGB"), dtype=np.uint8)
        except OSError as error:
            raise OSError(f"Could not read image: {path}") from error
