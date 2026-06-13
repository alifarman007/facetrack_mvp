"""Image read/write helpers that survive non-ASCII paths on Windows.

``cv2.imread``/``cv2.imwrite`` use C ``fopen`` and fail on Windows paths
containing non-ASCII characters; routing the bytes through numpy avoids that.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def read_image(path: Path) -> np.ndarray | None:
    """Read an image as a BGR array, or return ``None`` if unreadable."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray) -> bool:
    """Write a BGR image, format inferred from the file suffix. Returns success."""
    suffix = path.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        logger.error("Failed to encode image for %s", path)
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer.tofile(str(path))
    except OSError:
        logger.exception("Failed to write image to %s", path)
        return False
    return True
