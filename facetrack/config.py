"""Application configuration loaded from ``config.yaml`` via pydantic-settings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

logger = logging.getLogger(__name__)


class TrackingSettings(BaseModel):
    """ByteTrack parameters (uniface defaults)."""

    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8


class RecognitionSettings(BaseModel):
    """Track-confirmation parameters for the camera service."""

    confirm_matches: int = 3
    max_embed_attempts: int = 10
    min_face_height_px: int = 80


class AntispoofSettings(BaseModel):
    """MiniFASNet anti-spoofing parameters.

    Accusation requires strong evidence: fake votes only count at/above
    ``min_fake_confidence``; ``votes_required`` gated fakes (or ungated reals)
    decide the verdict; ``max_checks`` without a verdict -> treated REAL and
    logged as spoof-inconclusive (tuning data).
    """

    enabled: bool = True
    ensemble: bool = True  # MiniFASNetV2 (scale 2.7) + V1SE (scale 4.0), softmax-summed
    votes_required: int = 3
    min_fake_confidence: float = 0.75
    max_checks: int = 10


class CaptureSettings(BaseModel):
    """Camera capture / reconnect parameters."""

    reconnect_base_seconds: float = 2.0
    reconnect_max_seconds: float = 60.0
    process_every_n_frames: int = 1


class ServiceSettings(BaseModel):
    """In-process camera service behavior under `facetrack serve`."""

    autostart: bool = True


class Settings(BaseSettings):
    """FaceTrack settings.

    Values are resolved in priority order: init kwargs > environment
    variables (prefix ``FACETRACK_``) > ``.env`` > ``config.yaml`` in the
    current working directory > built-in defaults.

    Secrets (``DATABASE_URL``) live ONLY in ``.env``/environment variables;
    ``config.yaml`` stays secret-free and committable.
    """

    model_config = SettingsConfigDict(
        env_prefix="FACETRACK_",
        env_file=".env",
        env_nested_delimiter="__",
        yaml_file="config.yaml",
        extra="ignore",
    )

    device: Literal["cpu", "gpu"] = "cpu"
    detection_model: str = "scrfd_10g"
    recognition_model: str = "arcface_resnet"
    similarity_threshold: float = 0.40
    min_quality: float = 0.50
    data_dir: Path = Path("data")
    event_cooldown_seconds: float = 30.0  # SECONDARY guard (tracker debouncing is primary)
    unknown_event_cooldown: float = 30.0  # per-camera throttle for Unknown/presence events
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)
    recognition: RecognitionSettings = Field(default_factory=RecognitionSettings)
    antispoof: AntispoofSettings = Field(default_factory=AntispoofSettings)
    capture: CaptureSettings = Field(default_factory=CaptureSettings)
    service: ServiceSettings = Field(default_factory=ServiceSettings)
    session_secret: str | None = Field(
        default=None,
        validation_alias=AliasChoices("SESSION_SECRET", "FACETRACK_SESSION_SECRET"),
    )
    database_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE_URL", "FACETRACK_DATABASE_URL"),
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


def resolve_providers(device: str) -> list[str]:
    """Map a config ``device`` value to an ONNX Runtime provider list.

    Requesting ``gpu`` without the CUDA execution provider installed logs a
    warning and falls back to CPU (real GPU support needs ``onnxruntime-gpu``,
    e.g. via ``pip install uniface[gpu]``).
    """
    import onnxruntime as ort

    if device == "gpu":
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.warning(
            "GPU requested but CUDAExecutionProvider is not available "
            "(available: %s). Falling back to CPU. Install onnxruntime-gpu "
            "(`pip install uniface[gpu]`) for GPU support.",
            ", ".join(available),
        )
    return ["CPUExecutionProvider"]
