"""Tests for Settings (config.yaml loading) and provider resolution."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from facetrack.config import Settings, resolve_providers


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run each test in an empty CWD so a real config.yaml can't leak in."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_defaults_without_config_file() -> None:
    settings = Settings()
    assert settings.device == "cpu"
    assert settings.detection_model == "scrfd_10g"
    assert settings.recognition_model == "arcface_resnet"
    assert settings.similarity_threshold == pytest.approx(0.40)
    assert settings.min_quality == pytest.approx(0.50)
    assert settings.data_dir == Path("data")


def test_loads_values_from_config_yaml(isolated_cwd: Path) -> None:
    (isolated_cwd / "config.yaml").write_text(
        "device: gpu\n"
        "similarity_threshold: 0.55\n"
        "min_quality: 0.3\n"
        "data_dir: elsewhere/db\n",
        encoding="utf-8",
    )
    settings = Settings()
    assert settings.device == "gpu"
    assert settings.similarity_threshold == pytest.approx(0.55)
    assert settings.min_quality == pytest.approx(0.3)
    assert settings.data_dir == Path("elsewhere/db")
    # Keys not in the file keep their defaults.
    assert settings.recognition_model == "arcface_resnet"


def test_env_var_overrides_config_yaml(
    isolated_cwd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (isolated_cwd / "config.yaml").write_text("similarity_threshold: 0.55\n", encoding="utf-8")
    monkeypatch.setenv("FACETRACK_SIMILARITY_THRESHOLD", "0.7")
    assert Settings().similarity_threshold == pytest.approx(0.7)


def test_invalid_device_rejected(isolated_cwd: Path) -> None:
    (isolated_cwd / "config.yaml").write_text("device: tpu\n", encoding="utf-8")
    with pytest.raises(Exception):
        Settings()


def test_nested_service_defaults() -> None:
    settings = Settings()
    assert settings.tracking.track_thresh == pytest.approx(0.5)
    assert settings.tracking.track_buffer == 30
    assert settings.recognition.confirm_matches == 3
    assert settings.recognition.max_embed_attempts == 10
    assert settings.recognition.min_face_height_px == 80
    assert settings.antispoof.enabled is True
    assert settings.antispoof.ensemble is True
    assert settings.antispoof.votes_required == 3
    assert settings.antispoof.min_fake_confidence == pytest.approx(0.75)
    assert settings.antispoof.max_checks == 10
    assert settings.capture.reconnect_base_seconds == pytest.approx(2.0)
    assert settings.capture.reconnect_max_seconds == pytest.approx(60.0)
    assert settings.capture.process_every_n_frames == 1
    assert settings.unknown_event_cooldown == pytest.approx(30.0)


def test_nested_yaml_overrides(isolated_cwd: Path) -> None:
    (isolated_cwd / "config.yaml").write_text(
        "antispoof:\n  enabled: false\n  votes_required: 5\n  ensemble: false\n"
        "recognition:\n  confirm_matches: 2\n"
        "capture:\n  reconnect_max_seconds: 10\n",
        encoding="utf-8",
    )
    settings = Settings()
    assert settings.antispoof.enabled is False
    assert settings.antispoof.ensemble is False
    assert settings.antispoof.votes_required == 5
    assert settings.recognition.confirm_matches == 2
    assert settings.capture.reconnect_max_seconds == pytest.approx(10.0)
    # Unset nested keys keep defaults.
    assert settings.capture.reconnect_base_seconds == pytest.approx(2.0)


def test_resolve_providers_cpu() -> None:
    assert resolve_providers("cpu") == ["CPUExecutionProvider"]


def test_resolve_providers_gpu_falls_back_without_cuda(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import onnxruntime as ort

    if "CUDAExecutionProvider" in ort.get_available_providers():
        pytest.skip("CUDA actually available on this machine")

    with caplog.at_level(logging.WARNING, logger="facetrack.config"):
        providers = resolve_providers("gpu")

    assert providers == ["CPUExecutionProvider"]
    assert any("Falling back to CPU" in record.message for record in caplog.records)
