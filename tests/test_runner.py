"""load_camera_infos tests (SQLite in-memory - no service threads started)."""

from __future__ import annotations

import pytest

from facetrack.db.models import Camera, Gate
from facetrack.service.runner import ServiceError, load_camera_infos


@pytest.fixture()
def cameras(db_session_factory):
    with db_session_factory() as session:
        gate = Gate(name="Main Gate")
        session.add(gate)
        session.flush()
        session.add_all(
            [
                Camera(name="Entry Cam", source="0", type="webcam", role="entry", gate_id=gate.id),
                Camera(name="Lobby Cam", source="1", type="webcam", role="monitor",
                       detect_only=True),
                Camera(name="Old Cam", source="2", type="webcam", role="monitor",
                       enabled=False),
            ]
        )
        session.commit()
    return db_session_factory


def test_default_returns_enabled_only_ordered(cameras) -> None:
    infos = load_camera_infos(cameras, None)
    assert [info.name for info, _, _ in infos] == ["Entry Cam", "Lobby Cam"]
    assert infos[1][0].detect_only is True


def test_duplicate_camera_names_collapse_to_one_worker(cameras) -> None:
    infos = load_camera_infos(cameras, ["Entry Cam", "Entry Cam"])
    assert len(infos) == 1  # two workers for one camera = double events


def test_unknown_camera_name_rejected(cameras) -> None:
    with pytest.raises(ServiceError, match="unknown camera"):
        load_camera_infos(cameras, ["Nope"])


def test_explicitly_selected_disabled_camera_rejected(cameras) -> None:
    with pytest.raises(ServiceError, match="disabled"):
        load_camera_infos(cameras, ["Old Cam"])


def test_no_enabled_cameras_rejected(db_session_factory) -> None:
    with pytest.raises(ServiceError, match="no enabled cameras"):
        load_camera_infos(db_session_factory, None)
