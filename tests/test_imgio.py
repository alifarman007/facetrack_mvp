"""Round-trip tests for Windows-safe image IO."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from facetrack.core.imgio import read_image, write_image


def test_roundtrip_png(tmp_path: Path) -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(112, 112, 3), dtype=np.uint8)
    path = tmp_path / "crops" / "face.png"  # parent dir is created on demand

    assert write_image(path, image) is True
    loaded = read_image(path)
    assert loaded is not None
    assert np.array_equal(loaded, image)  # PNG is lossless


def test_roundtrip_unicode_path(tmp_path: Path) -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    path = tmp_path / "crops" / "আলিফ" / "0.png"

    assert write_image(path, image) is True
    assert read_image(path) is not None


def test_read_missing_file_returns_none(tmp_path: Path) -> None:
    assert read_image(tmp_path / "missing.jpg") is None
