"""Tests for the Enroller pipeline using fakes - no model downloads.

The load-bearing contract: the recognizer must be called with the 112x112
aligned crop and ``landmarks=None`` (uniface treats a landmarks argument as
"align this full frame yourself"), and the crop saved to disk must reproduce
the stored embedding so a future model swap can re-embed from crops.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from uniface import face_alignment

from facetrack.core.enrollment import Enroller
from facetrack.core.imgio import read_image, write_image
from facetrack.core.quality import QualityCheck
from facetrack.core.store import FaissStore

DIM = 512

LANDMARKS = np.array(
    [[80.0, 80.0], [120.0, 80.0], [100.0, 100.0], [85.0, 120.0], [115.0, 120.0]],
    dtype=np.float32,
)


@dataclass
class FakeFace:
    bbox: np.ndarray
    landmarks: np.ndarray


def fake_face() -> FakeFace:
    return FakeFace(bbox=np.array([60.0, 60.0, 140.0, 140.0], dtype=np.float32),
                    landmarks=LANDMARKS.copy())


class FakeDetector:
    def __init__(self, faces: list) -> None:
        self.faces = faces

    def detect(self, image: np.ndarray) -> list:
        return self.faces


class FakeRecognizer:
    """Deterministic embedding derived from the input pixels.

    Deriving from ``image.tobytes()`` makes the crop round-trip test
    meaningful: only the exact same pixel content reproduces the embedding.
    """

    input_size = (112, 112)

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray | None]] = []

    def get_normalized_embedding(
        self, image: np.ndarray, landmarks: np.ndarray | None
    ) -> np.ndarray:
        self.calls.append((image.copy(), landmarks))
        digest = hashlib.sha256(image.tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        vector = rng.normal(size=DIM).astype(np.float32)
        return vector / np.linalg.norm(vector)


class FakeQuality:
    def __init__(self, score: float = 0.80, min_quality: float = 0.50) -> None:
        self.score = score
        self.min_quality = min_quality

    def assess_aligned(self, aligned_face: np.ndarray) -> QualityCheck:
        return QualityCheck(
            score=self.score,
            passed=self.score >= self.min_quality,
            min_quality=self.min_quality,
        )


@pytest.fixture()
def photo(tmp_path: Path) -> Path:
    image = np.random.default_rng(7).integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    path = tmp_path / "photo.png"
    assert write_image(path, image)
    return path


def make_enroller(
    tmp_path: Path,
    faces: list | None = None,
    quality: FakeQuality | None = None,
) -> tuple[Enroller, FakeRecognizer, FaissStore]:
    store = FaissStore(tmp_path / "data", recognition_model="fake-model", embedding_dim=DIM)
    recognizer = FakeRecognizer()
    detector = FakeDetector([fake_face()] if faces is None else faces)
    enroller = Enroller(detector, recognizer, quality or FakeQuality(), store)
    return enroller, recognizer, store


def test_recognizer_gets_aligned_crop_with_none_landmarks(
    tmp_path: Path, photo: Path
) -> None:
    enroller, recognizer, store = make_enroller(tmp_path)
    summary = enroller.enroll("Alif", [photo])

    assert summary.accepted_count == 1
    assert len(recognizer.calls) == 1
    crop, landmarks = recognizer.calls[0]
    assert landmarks is None  # engine-style call (frame + landmarks) would regress this
    assert crop.shape == (112, 112, 3)
    expected, _ = face_alignment(read_image(photo), LANDMARKS, image_size=112)
    assert np.array_equal(crop, expected)


def test_saved_crop_reproduces_stored_embedding(tmp_path: Path, photo: Path) -> None:
    enroller, recognizer, store = make_enroller(tmp_path)
    enroller.enroll("Alif", [photo])

    record = store.list_persons()["Alif"][0]
    crop = read_image(store.data_dir / record["crop_path"])
    assert crop is not None

    re_embedded = FakeRecognizer().get_normalized_embedding(crop, None)
    match = store.search(re_embedded)[0]
    assert match.name == "Alif"
    assert match.similarity == pytest.approx(1.0, abs=1e-5)


def test_crop_path_recorded_with_posix_separators(tmp_path: Path, photo: Path) -> None:
    enroller, _, store = make_enroller(tmp_path)
    summary = enroller.enroll("Alif", [photo])

    record = store.list_persons()["Alif"][0]
    assert record["crop_path"] == f"crops/Alif/{summary.results[0].embedding_id}.png"
    assert (store.data_dir / record["crop_path"]).exists()


def test_person_id_tagged_on_records(tmp_path: Path, photo: Path) -> None:
    person_id = "11111111-1111-4111-8111-111111111111"
    enroller, _, store = make_enroller(tmp_path)
    summary = enroller.enroll("Alif", [photo], person_id=person_id)

    assert summary.accepted_count == 1
    record = store.list_persons()["Alif"][0]
    assert record["person_id"] == person_id
    match = store.search(
        FakeRecognizer().get_normalized_embedding(
            read_image(store.data_dir / record["crop_path"]), None
        )
    )[0]
    assert match.person_id == person_id


def test_no_face_rejected(tmp_path: Path, photo: Path) -> None:
    enroller, _, store = make_enroller(tmp_path, faces=[])
    summary = enroller.enroll("Alif", [photo])

    assert summary.accepted_count == 0
    assert summary.results[0].message == "no face detected"
    assert store.num_embeddings == 0


def test_multiple_faces_rejected(tmp_path: Path, photo: Path) -> None:
    enroller, _, store = make_enroller(tmp_path, faces=[fake_face(), fake_face()])
    summary = enroller.enroll("Alif", [photo])

    assert summary.accepted_count == 0
    assert "2 faces detected" in summary.results[0].message
    assert store.num_embeddings == 0


def test_low_quality_rejected_with_numbers_in_message(
    tmp_path: Path, photo: Path
) -> None:
    enroller, _, store = make_enroller(
        tmp_path, quality=FakeQuality(score=0.31, min_quality=0.55)
    )
    summary = enroller.enroll("Alif", [photo])

    result = summary.results[0]
    assert not result.accepted
    assert result.message == "quality 0.31 is below the minimum 0.55"
    assert result.quality == pytest.approx(0.31)
    assert store.num_embeddings == 0


def test_unreadable_photo_rejected(tmp_path: Path) -> None:
    enroller, _, _ = make_enroller(tmp_path)
    summary = enroller.enroll("Alif", [tmp_path / "missing.jpg"])

    assert summary.accepted_count == 0
    assert "could not read image" in summary.results[0].message


def test_nothing_accepted_means_nothing_persisted(tmp_path: Path, photo: Path) -> None:
    enroller, _, store = make_enroller(tmp_path, faces=[])
    enroller.enroll("Alif", [photo])

    assert not store.persons_path.exists()
    assert not store.index_path.exists()


def test_crop_write_failure_rolls_back_embedding(
    tmp_path: Path, photo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import facetrack.core.enrollment as enrollment_module

    monkeypatch.setattr(enrollment_module, "write_image", lambda path, image: False)
    enroller, _, store = make_enroller(tmp_path)
    summary = enroller.enroll("Alif", [photo])

    result = summary.results[0]
    assert not result.accepted
    assert "could not save aligned crop" in result.message
    assert store.num_embeddings == 0
    assert not store.persons_path.exists()  # nothing accepted -> nothing saved
