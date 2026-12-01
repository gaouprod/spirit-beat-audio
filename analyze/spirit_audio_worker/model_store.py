from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from .config import ModelConfig


@dataclass(frozen=True)
class ResolvedModel:
    config: ModelConfig
    path: Path
    metadata_path: Path | None
    metadata: dict[str, Any]
    classes: list[str]
    input_name: str | None
    output_names: tuple[str, ...]


def _default_target_path(url: str, cache_dir: Path) -> Path:
    parsed = urlparse(url)
    filename = Path(parsed.path).name
    return cache_dir / filename


def _download_file(url: str, target: Path, timeout_sec: int) -> Path:
    if target.exists() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_suffix(f"{target.suffix}.part")
    last_error: Exception | None = None

    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(30, timeout_sec)) as response:
                response.raise_for_status()
                with tmp_target.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            tmp_target.replace(target)
            return target
        except Exception as error:  # pragma: no cover - network instability
            last_error = error
            tmp_target.unlink(missing_ok=True)
            if attempt < 2:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"Failed to download model asset from {url}: {last_error}") from last_error


def _load_metadata(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _infer_output_names(model: ModelConfig, metadata: dict[str, Any]) -> tuple[str, ...]:
    if model.output_names:
        return model.output_names

    schema = metadata.get("schema", {})
    outputs = schema.get("outputs", [])
    prediction_outputs = [output.get("name") for output in outputs if output.get("output_purpose") == "predictions" and output.get("name")]
    if prediction_outputs:
        return tuple(prediction_outputs)

    generic_outputs = [output.get("name") for output in outputs if output.get("name")]
    return tuple(generic_outputs[:1])


def _infer_input_name(model: ModelConfig, metadata: dict[str, Any]) -> str | None:
    if model.input_name:
        return model.input_name

    schema = metadata.get("schema", {})
    inputs = schema.get("inputs", [])
    if inputs:
        return inputs[0].get("name")
    return None


def ensure_model(model: ModelConfig | None, cache_dir: str) -> ResolvedModel | None:
    if model is None:
        return None

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    model_path = Path(model.path) if model.path else None
    if model_path is None and model.url:
        model_path = _download_file(model.url, _default_target_path(model.url, cache_root), timeout_sec=600)
    if model_path is None or not model_path.exists():
        return None

    metadata_path = Path(model.metadata_path) if model.metadata_path else None
    if metadata_path is None and model.metadata_url:
        metadata_path = _download_file(model.metadata_url, _default_target_path(model.metadata_url, cache_root), timeout_sec=90)

    metadata = _load_metadata(metadata_path)
    classes = list(metadata.get("classes") or [])
    input_name = _infer_input_name(model, metadata)
    output_names = _infer_output_names(model, metadata)

    return ResolvedModel(
        config=model,
        path=model_path,
        metadata_path=metadata_path,
        metadata=metadata,
        classes=classes,
        input_name=input_name,
        output_names=output_names,
    )


def try_ensure_model(model: ModelConfig | None, cache_dir: str) -> tuple[ResolvedModel | None, str | None]:
    try:
        return ensure_model(model, cache_dir), None
    except Exception as error:  # pragma: no cover - runtime/network path
        return None, str(error)
