from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from placelens_vpr.datasets import GardensPointDataset


@pytest.fixture
def dataset_root(tmp_path):
    for sequence in GardensPointDataset.SEQUENCES:
        folder = tmp_path / sequence
        folder.mkdir()
        # File existence is enough for startup; pixels are decoded on demand.
        for index in range(200):
            (folder / f"Image{index:03d}.jpg").touch()
    return tmp_path


def test_paths_preserve_indices_and_missing_file_is_rejected(dataset_root):
    dataset = GardensPointDataset(dataset_root)
    paths = dataset.image_paths("day_right")
    assert len(paths) == 200
    assert paths[42] == dataset_root / "day_right/Image042.jpg"
    assert paths[-1].name == "Image199.jpg"
    paths[42].unlink()
    with pytest.raises(ValueError, match="Image042.jpg"):
        GardensPointDataset(dataset_root)


def test_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="day_left"):
        GardensPointDataset(tmp_path)


def test_unexpected_image(dataset_root):
    (dataset_root / "day_left/Image200.jpg").touch()
    with pytest.raises(ValueError, match="Image200.jpg"):
        GardensPointDataset(dataset_root)


def test_rgb_pixels_dtype_and_original_size(dataset_root):
    path = dataset_root / "day_left/Image042.jpg"
    Image.new("RGB", (9, 5), (240, 20, 5)).save(path)
    image = GardensPointDataset(dataset_root).load_image("day_left", 42)
    assert image.shape == (5, 9, 3)
    assert image.dtype == np.uint8
    assert np.allclose(image[0, 0], (240, 20, 5), atol=5)


@pytest.mark.parametrize("index", [-1, 200])
def test_invalid_index(dataset_root, index):
    with pytest.raises(IndexError):
        GardensPointDataset(dataset_root).load_image("day_left", index)


@pytest.mark.parametrize("index", [True, 1.5])
def test_non_integer_index(dataset_root, index):
    with pytest.raises(TypeError):
        GardensPointDataset(dataset_root).load_image("day_left", index)


def test_unknown_sequence(dataset_root):
    with pytest.raises(ValueError, match="Unknown sequence"):
        GardensPointDataset(dataset_root).image_paths("unknown")


def test_corrupt_image_reports_path(dataset_root):
    with pytest.raises(OSError, match="Image000.jpg"):
        GardensPointDataset(dataset_root).load_image("night_right", 0)
