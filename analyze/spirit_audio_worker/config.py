from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    kind: str
    path: str | None
    url: str | None
    metadata_path: str | None
    metadata_url: str | None
    input_name: str | None = None
    output_names: tuple[str, ...] = ()
    window_sec: float = 30.0
    hop_sec: float = 15.0


@dataclass(frozen=True)
class WorkerConfig:
    dsp_sample_rate: int = 22050
    classifier_sample_rate: int = 16000
    source_separation_sample_rate: int = 44100
    classifier_clip_duration_sec: float = 12.0
    embedding_bands: int = 96
    embedding_bins: int = 8
    timeout_ms: int = 120000
    essentia_runtime_budget_sec: float = 20.0
    voice_timeline_hop_sec: float = 12.0
    max_voice_windows: int = 6
    enable_ai_voice_timeline: bool = False
    model_cache_dir: str = "/tmp/essentia-models"
    maest_feature_model: ModelConfig | None = None
    effnet_feature_model: ModelConfig | None = None
    style_model: ModelConfig | None = None
    broad_genre_model: ModelConfig | None = None
    mood_model: ModelConfig | None = None
    danceability_model: ModelConfig | None = None
    engagement_model: ModelConfig | None = None
    approachability_model: ModelConfig | None = None
    voice_model: ModelConfig | None = None
    source_separation_model: ModelConfig | None = None
    enable_source_separation: bool = False
    spleeter_output_dir: str | None = None


def _model_from_env(prefix: str, default: ModelConfig | None) -> ModelConfig | None:
    if default is None:
        return None

    path = os.getenv(f"{prefix}_PATH") or default.path
    url = os.getenv(f"{prefix}_URL") or default.url
    metadata_path = os.getenv(f"{prefix}_METADATA_PATH") or default.metadata_path
    metadata_url = os.getenv(f"{prefix}_METADATA_URL") or default.metadata_url
    if not path and not url:
        return None

    return ModelConfig(
        name=default.name,
        kind=default.kind,
        path=path,
        url=url,
        metadata_path=metadata_path,
        metadata_url=metadata_url,
        input_name=os.getenv(f"{prefix}_INPUT_NAME") or default.input_name,
        output_names=tuple(filter(None, (os.getenv(f"{prefix}_OUTPUT_NAMES") or "").split(","))) or default.output_names,
        window_sec=float(os.getenv(f"{prefix}_WINDOW_SEC", str(default.window_sec))),
        hop_sec=float(os.getenv(f"{prefix}_HOP_SEC", str(default.hop_sec))),
    )


def load_config() -> WorkerConfig:
    from .model_registry import (
        DEFAULT_APPROACHABILITY_MODEL,
        DEFAULT_BROAD_GENRE_MODEL,
        DEFAULT_DANCEABILITY_MODEL,
        DEFAULT_EFFNET_FEATURE_MODEL,
        DEFAULT_ENGAGEMENT_MODEL,
        DEFAULT_MAEST_FEATURE_MODEL,
        DEFAULT_MOOD_MODEL,
        DEFAULT_SPLEETER_2STEM_MODEL,
        DEFAULT_STYLE_HEAD_MODEL,
        DEFAULT_VOICE_MODEL,
    )

    enable_source_separation = os.getenv("AUDIO_ENABLE_SOURCE_SEPARATION", "0") == "1"
    enable_maest = os.getenv("ESSENTIA_ENABLE_MAEST", "0") == "1"
    return WorkerConfig(
        model_cache_dir=os.getenv("ESSENTIA_MODEL_CACHE_DIR", "/tmp/essentia-models"),
        timeout_ms=int(os.getenv("AUDIO_WORKER_TIMEOUT_MS", "120000")),
        classifier_clip_duration_sec=float(os.getenv("AUDIO_CLASSIFIER_CLIP_DURATION_SEC", "12")),
        essentia_runtime_budget_sec=float(os.getenv("ESSENTIA_RUNTIME_BUDGET_SEC", "12")),
        voice_timeline_hop_sec=float(os.getenv("AUDIO_VOICE_TIMELINE_HOP_SEC", "12")),
        max_voice_windows=int(os.getenv("AUDIO_MAX_VOICE_WINDOWS", "6")),
        enable_ai_voice_timeline=os.getenv("AUDIO_ENABLE_AI_VOICE_TIMELINE", "0") == "1",
        maest_feature_model=_model_from_env("ESSENTIA_MAEST_FEATURE_MODEL", DEFAULT_MAEST_FEATURE_MODEL) if enable_maest else None,
        effnet_feature_model=_model_from_env("ESSENTIA_EFFNET_FEATURE_MODEL", DEFAULT_EFFNET_FEATURE_MODEL),
        style_model=_model_from_env("ESSENTIA_STYLE_MODEL", DEFAULT_STYLE_HEAD_MODEL) if enable_maest else None,
        broad_genre_model=_model_from_env("ESSENTIA_BROAD_GENRE_MODEL", DEFAULT_BROAD_GENRE_MODEL),
        mood_model=_model_from_env("ESSENTIA_MOOD_MODEL", DEFAULT_MOOD_MODEL),
        danceability_model=_model_from_env("ESSENTIA_DANCEABILITY_MODEL", DEFAULT_DANCEABILITY_MODEL),
        engagement_model=_model_from_env("ESSENTIA_ENGAGEMENT_MODEL", DEFAULT_ENGAGEMENT_MODEL),
        approachability_model=_model_from_env("ESSENTIA_APPROACHABILITY_MODEL", DEFAULT_APPROACHABILITY_MODEL),
        voice_model=_model_from_env("ESSENTIA_VOICE_MODEL", DEFAULT_VOICE_MODEL),
        source_separation_model=_model_from_env("ESSENTIA_SOURCE_SEPARATION_MODEL", DEFAULT_SPLEETER_2STEM_MODEL) if enable_source_separation else None,
        enable_source_separation=enable_source_separation,
        spleeter_output_dir=os.getenv("SPLEETER_OUTPUT_DIR") or None,
    )
