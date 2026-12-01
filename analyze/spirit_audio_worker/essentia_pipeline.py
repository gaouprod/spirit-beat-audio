from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import soundfile as sf

from .config import ModelConfig, WorkerConfig
from .model_store import ResolvedModel, try_ensure_model

try:
    from essentia import Pool
    import essentia.standard as es
except Exception:  # pragma: no cover
    Pool = None
    es = None


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, float(value)))


def _ensure_vector(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).squeeze()
    if array.ndim == 0:
        return np.asarray([float(array)], dtype=np.float32)
    if array.ndim == 1:
        return array
    if array.ndim == 2:
        return np.mean(array, axis=0)
    return np.mean(array.reshape((-1, array.shape[-1])), axis=0)


def _prepare_maest_global_embedding(tokens: Any) -> list[float]:
    array = np.asarray(tokens, dtype=np.float32).squeeze()
    if array.ndim == 1:
        vector = array
    elif array.ndim == 2:
        vector = array[0]
    else:
        flattened = array.reshape((-1, array.shape[-1]))
        vector = flattened[0]

    if vector.shape[0] < 768:
        vector = np.pad(vector, (0, 768 - vector.shape[0]))
    if vector.shape[0] > 768:
        vector = vector[:768]

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return [_round(value, 6) for value in vector.tolist()]


def _label_scores(labels: list[str], vector: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for index, value in enumerate(vector.tolist()):
        label = labels[index] if index < len(labels) else f"class_{index}"
        rows.append({"label": str(label), "score": _round(value, 4)})
    rows.sort(key=lambda item: item["score"], reverse=True)
    return rows


def _normalize_discogs_style(label: str) -> tuple[str, str | None]:
    broad, separator, fine = str(label).partition("---")
    if separator:
        return fine.strip().lower(), broad.strip().lower()
    return str(label).strip().lower(), None


def _collect_top_styles(style_scores: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float], str | None]:
    top_styles = []
    raw_scores: dict[str, float] = {}
    broad_genre = None
    for item in style_scores:
        fine_label, broad_label = _normalize_discogs_style(item["label"])
        if fine_label not in raw_scores:
            raw_scores[fine_label] = item["score"]
        if broad_genre is None and broad_label:
            broad_genre = broad_label
        top_styles.append({"label": fine_label, "score": item["score"]})
        if len(top_styles) >= 5:
            break
    return top_styles, raw_scores, broad_genre


@lru_cache(maxsize=16)
def _load_feature_predictor(path: str, kind: str, output_name: str):
    if es is None:
        return None
    if kind == "maest_feature":
        return es.TensorflowPredictMAEST(graphFilename=path, output=output_name)
    if kind == "effnet_feature":
        return es.TensorflowPredictEffnetDiscogs(graphFilename=path, output=output_name)
    raise ValueError(f"Unsupported feature model kind: {kind}")


def _load_head_predictor(path: str, kind: str, input_name: str | None, output_name: str):
    if es is None:
        return None
    if kind == "head_2d":
        if input_name:
            return es.TensorflowPredict2D(graphFilename=path, input=input_name, output=output_name)
        return es.TensorflowPredict2D(graphFilename=path, output=output_name)
    if kind == "pool_head":
        if not input_name:
            raise ValueError("Pool-based heads require an input name.")
        return es.TensorflowPredict(graphFilename=path, inputs=[input_name], outputs=[output_name])
    raise ValueError(f"Unsupported head model kind: {kind}")


def _load_spleeter_predictor(path: str, input_name: str, output_names: tuple[str, ...]):
    if es is None:
        return None
    return es.TensorflowPredict(graphFilename=path, inputs=[input_name], outputs=list(output_names))


def essentia_available() -> bool:
    return es is not None and Pool is not None


def _resolve(config: WorkerConfig, model: ModelConfig | None) -> ResolvedModel | None:
    resolved, _error = try_ensure_model(model, config.model_cache_dir)
    return resolved


def _extract_effnet_embeddings(audio: np.ndarray, model: ResolvedModel) -> np.ndarray:
    output_name = model.output_names[0] if model.output_names else "PartitionedCall:1"
    predictor = _load_feature_predictor(str(model.path), model.config.kind, output_name)
    embeddings = predictor(audio)
    return np.asarray(embeddings, dtype=np.float32)


def _extract_maest_embeddings(audio: np.ndarray, model: ResolvedModel) -> np.ndarray:
    output_name = model.output_names[0] if model.output_names else "PartitionedCall/Identity_12"
    predictor = _load_feature_predictor(str(model.path), model.config.kind, output_name)
    embeddings = predictor(audio)
    return np.asarray(embeddings, dtype=np.float32)


def _predict_from_embeddings(embeddings: np.ndarray, model: ResolvedModel) -> np.ndarray:
    output_name = model.output_names[0]
    predictor = _load_head_predictor(str(model.path), model.config.kind, model.input_name, output_name)
    if model.config.kind == "pool_head":
        pool = Pool()
        pool.set(model.input_name or "embeddings", embeddings)
        output_pool = predictor(pool)
        return _ensure_vector(output_pool[output_name])
    return _ensure_vector(predictor(embeddings))


def _sliding_windows(audio: np.ndarray, sr: int, window_sec: float, hop_sec: float, max_windows: int) -> list[tuple[float, float, np.ndarray]]:
    window_size = max(int(window_sec * sr), sr)
    hop_size = max(int(hop_sec * sr), sr // 2)
    if audio.size <= window_size:
        clip = audio.astype("float32")
        if clip.size < window_size:
            clip = np.pad(clip, (0, window_size - clip.size))
        return [(0.0, max(len(audio) / sr, window_sec), clip)]

    starts = list(range(0, len(audio), hop_size))
    if len(starts) > max_windows:
        positions = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int).tolist()
        starts = [starts[index] for index in positions]

    clips = []
    for cursor in starts:
        clip = audio[cursor:cursor + window_size]
        if clip.size < sr:
            break
        if clip.size < window_size:
            clip = np.pad(clip, (0, window_size - clip.size))
        start_sec = cursor / sr
        end_sec = start_sec + window_sec
        clips.append((start_sec, end_sec, clip.astype("float32")))
    return clips


def _coalesce_regions(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not regions:
        return []
    merged = [regions[0]]
    for region in regions[1:]:
        previous = merged[-1]
        if previous["regionType"] == region["regionType"] and abs(previous["endSec"] - region["startSec"]) <= 0.05:
            previous["endSec"] = region["endSec"]
            previous["confidence"] = _round((previous["confidence"] + region["confidence"]) / 2, 4)
            continue
        merged.append(region)
    return merged


def _predict_voice_timeline(
    audio: np.ndarray,
    sr: int,
    feature_model: ResolvedModel,
    voice_model: ResolvedModel,
    config: WorkerConfig,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    timeline = []
    labels = [label.lower() for label in voice_model.classes]
    hop_sec = max(voice_model.config.hop_sec, config.voice_timeline_hop_sec)
    for start_sec, end_sec, clip in _sliding_windows(
        audio,
        sr,
        voice_model.config.window_sec,
        hop_sec,
        max(1, config.max_voice_windows),
    ):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        embeddings = _extract_effnet_embeddings(clip, feature_model)
        predictions = _predict_from_embeddings(embeddings, voice_model)
        score_map = {labels[index]: float(predictions[index]) for index in range(min(len(labels), len(predictions)))}
        vocal_probability = float(score_map.get("voice", score_map.get("vocal", predictions[-1] if predictions.size else 0.0)))
        region_type = "vocal" if vocal_probability >= 0.62 else "mixed" if vocal_probability >= 0.38 else "instrumental"
        confidence = vocal_probability if region_type != "instrumental" else 1 - vocal_probability
        timeline.append({
            "startSec": _round(start_sec, 2),
            "endSec": _round(end_sec, 2),
            "regionType": region_type,
            "confidence": _round(_clamp(confidence, 0.0, 1.0), 4),
            "metadata": {"source": voice_model.config.name},
        })
    return _coalesce_regions(timeline)


def _segment_embeddings(audio: np.ndarray, sr: int, segments: list[dict[str, Any]], maest_model: ResolvedModel) -> list[dict[str, Any]]:
    embeddings = []
    for segment in segments[:8]:
        start_sample = int(segment["startSec"] * sr)
        end_sample = int(segment["endSec"] * sr)
        clip = audio[start_sample:end_sample]
        if clip.size < sr:
            continue
        maest_tokens = _extract_maest_embeddings(clip.astype("float32"), maest_model)
        embeddings.append({
            "segmentIndex": segment["index"],
            "modelName": "discogs-maest-30s-pw-cls-768",
            "embedding": _prepare_maest_global_embedding(maest_tokens),
        })
    return embeddings


def _run_source_separation(audio_path: Path, config: WorkerConfig, model: ResolvedModel | None) -> list[dict[str, Any]]:
    if not config.enable_source_separation or model is None or es is None or Pool is None:
        return []

    output_root = Path(config.spleeter_output_dir or (audio_path.parent / "stems"))
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / audio_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    audio, sample_rate, _, _, _, _ = es.AudioLoader(filename=str(audio_path))()
    pool = Pool()
    pool.set(model.input_name or "waveform", np.asarray(audio)[..., np.newaxis, np.newaxis])
    predictor = _load_spleeter_predictor(str(model.path), model.input_name or "waveform", model.output_names)
    out_pool = predictor(pool)

    stem_specs = {
        "waveform_vocals": "vocals",
        "waveform_accompaniment": "accompaniment",
        "waveform_drums": "drums",
        "waveform_bass": "bass",
        "waveform_other": "other",
        "waveform_piano": "piano",
    }

    stems = []
    for output_name in model.output_names:
        waveform = np.asarray(out_pool[output_name]).squeeze()
        stem_type = stem_specs.get(output_name, output_name.replace("waveform_", ""))
        stem_path = output_dir / f"{stem_type}.wav"
        sf.write(stem_path, waveform, sample_rate)
        stems.append({
            "stemType": stem_type,
            "blobPath": "",
            "localPath": str(stem_path),
            "durationSec": _round(len(np.asarray(waveform)) / max(sample_rate, 1), 4),
            "metadata": {"source": model.config.name},
        })
    return stems


def run_essentia_enrichment(
    audio_path: Path,
    classifier_audio: np.ndarray,
    classifier_sr: int,
    config: WorkerConfig,
    segments: list[dict[str, Any]] | None = None,
    voice_audio: np.ndarray | None = None,
    stage_callback: Callable[[str, str | None, dict[str, Any] | None], None] | None = None,
) -> dict[str, Any]:
    def report(stage: str, message: str | None = None, extra: dict[str, Any] | None = None) -> None:
        if stage_callback:
            stage_callback(stage, message, extra)

    started_at = time.perf_counter()
    deadline = started_at + max(config.essentia_runtime_budget_sec, 1.0)
    result = {
        "styles": None,
        "broadGenre": None,
        "moods": None,
        "danceability": None,
        "engagement": None,
        "approachability": None,
        "voiceTimeline": None,
        "embeddings": None,
        "stems": [],
        "raw": {"essentiaAvailable": essentia_available(), "timings": {}, "warnings": []},
    }

    if not essentia_available():
        return result

    maest_feature_model = _resolve(config, config.maest_feature_model)
    effnet_feature_model = _resolve(config, config.effnet_feature_model)
    style_model = _resolve(config, config.style_model)
    broad_genre_model = _resolve(config, config.broad_genre_model)
    mood_model = _resolve(config, config.mood_model)
    danceability_model = _resolve(config, config.danceability_model)
    engagement_model = _resolve(config, config.engagement_model)
    approachability_model = _resolve(config, config.approachability_model)
    voice_model = _resolve(config, config.voice_model)
    source_separation_model = _resolve(config, config.source_separation_model)

    result["raw"]["modelsConfigured"] = {
        "maestFeature": bool(maest_feature_model),
        "effnetFeature": bool(effnet_feature_model),
        "style": bool(style_model and maest_feature_model),
        "broadGenre": bool(broad_genre_model and effnet_feature_model),
        "mood": bool(mood_model and effnet_feature_model),
        "danceability": bool(danceability_model and effnet_feature_model),
        "engagement": bool(engagement_model and effnet_feature_model),
        "approachability": bool(approachability_model and effnet_feature_model),
        "voice": bool(voice_model and effnet_feature_model),
        "aiVoiceTimeline": bool(config.enable_ai_voice_timeline and voice_model and effnet_feature_model),
        "sourceSeparation": bool(source_separation_model and config.enable_source_separation),
    }
    result["raw"]["modelCacheDir"] = config.model_cache_dir

    if maest_feature_model and style_model and time.perf_counter() < deadline:
        report("essentia_style_maest", "Running MAEST style head.", None)
        stage_started_at = time.perf_counter()
        try:
            maest_tokens = _extract_maest_embeddings(classifier_audio, maest_feature_model)
            style_prediction = _predict_from_embeddings(maest_tokens, style_model)
            style_scores = _label_scores(style_model.classes, style_prediction)
            top_styles, raw_scores, broad_genre_from_style = _collect_top_styles(style_scores)
            result["styles"] = {
                "top": top_styles,
                "scores": raw_scores,
                "broadGenreFromStyle": broad_genre_from_style,
            }
            result["embeddings"] = {
                "modelName": "discogs-maest-30s-pw-cls-768",
                "global": _prepare_maest_global_embedding(maest_tokens),
                "segments": _segment_embeddings(classifier_audio, classifier_sr, segments or [], maest_feature_model),
            }
        except Exception as error:  # pragma: no cover - runtime safeguards
            result["raw"]["warnings"].append(f"Style MAEST skipped: {error}")
        finally:
            result["raw"]["timings"]["styleMaestSec"] = _round(time.perf_counter() - stage_started_at, 4)

    if effnet_feature_model:
        report("essentia_effnet_feature", "Extracting EffNet embeddings.", None)
        stage_started_at = time.perf_counter()
        effnet_embeddings = _extract_effnet_embeddings(classifier_audio, effnet_feature_model)
        result["raw"]["timings"]["effnetFeatureSec"] = _round(time.perf_counter() - stage_started_at, 4)

        if broad_genre_model and time.perf_counter() < deadline:
            report("essentia_broad_genre", "Running broad genre head.", None)
            stage_started_at = time.perf_counter()
            try:
                broad_prediction = _predict_from_embeddings(effnet_embeddings, broad_genre_model)
                labeled = _label_scores(broad_genre_model.classes, broad_prediction)
                result["broadGenre"] = {
                    "top": labeled[:5],
                    "scores": {item["label"]: item["score"] for item in labeled},
                }
            except Exception as error:  # pragma: no cover - runtime safeguards
                result["raw"]["warnings"].append(f"Broad genre skipped: {error}")
            finally:
                result["raw"]["timings"]["broadGenreSec"] = _round(time.perf_counter() - stage_started_at, 4)

        if mood_model and time.perf_counter() < deadline:
            report("essentia_mood", "Running mood head.", None)
            stage_started_at = time.perf_counter()
            try:
                mood_prediction = _predict_from_embeddings(effnet_embeddings, mood_model)
                labeled = _label_scores(mood_model.classes, mood_prediction)
                result["moods"] = {
                    "top": labeled[:12],
                    "scores": {item["label"]: item["score"] for item in labeled},
                }
            except Exception as error:  # pragma: no cover - runtime safeguards
                result["raw"]["warnings"].append(f"Mood skipped: {error}")
            finally:
                result["raw"]["timings"]["moodSec"] = _round(time.perf_counter() - stage_started_at, 4)

        if danceability_model and time.perf_counter() < deadline:
            report("essentia_danceability", "Running danceability head.", None)
            stage_started_at = time.perf_counter()
            try:
                dance_prediction = _predict_from_embeddings(effnet_embeddings, danceability_model)
                labels = [label.lower() for label in danceability_model.classes]
                score_map = {labels[index]: float(dance_prediction[index]) for index in range(min(len(labels), len(dance_prediction)))}
                result["danceability"] = _round(_clamp(score_map.get("danceable", dance_prediction[0] if dance_prediction.size else 0.0), 0.0, 1.0), 4)
            except Exception as error:  # pragma: no cover - runtime safeguards
                result["raw"]["warnings"].append(f"Danceability skipped: {error}")
            finally:
                result["raw"]["timings"]["danceabilitySec"] = _round(time.perf_counter() - stage_started_at, 4)

        if engagement_model and time.perf_counter() < deadline:
            report("essentia_engagement", "Running engagement head.", None)
            stage_started_at = time.perf_counter()
            try:
                engagement_prediction = _predict_from_embeddings(effnet_embeddings, engagement_model)
                result["engagement"] = _round(_clamp(float(engagement_prediction[0]) if engagement_prediction.size else 0.0, 0.0, 1.0), 4)
            except Exception as error:  # pragma: no cover - runtime safeguards
                result["raw"]["warnings"].append(f"Engagement skipped: {error}")
            finally:
                result["raw"]["timings"]["engagementSec"] = _round(time.perf_counter() - stage_started_at, 4)

        if approachability_model and time.perf_counter() < deadline:
            report("essentia_approachability", "Running approachability head.", None)
            stage_started_at = time.perf_counter()
            try:
                approachability_prediction = _predict_from_embeddings(effnet_embeddings, approachability_model)
                result["approachability"] = _round(_clamp(float(approachability_prediction[0]) if approachability_prediction.size else 0.0, 0.0, 1.0), 4)
            except Exception as error:  # pragma: no cover - runtime safeguards
                result["raw"]["warnings"].append(f"Approachability skipped: {error}")
            finally:
                result["raw"]["timings"]["approachabilitySec"] = _round(time.perf_counter() - stage_started_at, 4)

        if voice_model and config.enable_ai_voice_timeline and time.perf_counter() < deadline:
            report("essentia_voice", "Running AI voice timeline.", None)
            stage_started_at = time.perf_counter()
            try:
                result["voiceTimeline"] = _predict_voice_timeline(
                    voice_audio if voice_audio is not None else classifier_audio,
                    classifier_sr,
                    effnet_feature_model,
                    voice_model,
                    config,
                    deadline=deadline,
                )
            except Exception as error:  # pragma: no cover - runtime safeguards
                result["raw"]["warnings"].append(f"Voice timeline skipped: {error}")
            finally:
                result["raw"]["timings"]["voiceSec"] = _round(time.perf_counter() - stage_started_at, 4)
        elif voice_model and not config.enable_ai_voice_timeline:
            result["raw"]["warnings"].append("AI voice timeline disabled by configuration; DSP vocal proxy remains active.")

    if source_separation_model and time.perf_counter() < deadline:
        report("essentia_source_separation", "Running source separation.", None)
        stage_started_at = time.perf_counter()
        try:
            result["stems"] = _run_source_separation(audio_path, config, source_separation_model)
        except Exception as error:  # pragma: no cover - runtime safeguards
            result["raw"]["warnings"].append(f"Source separation skipped: {error}")
        finally:
            result["raw"]["timings"]["sourceSeparationSec"] = _round(time.perf_counter() - stage_started_at, 4)

    result["raw"]["timings"]["totalSec"] = _round(time.perf_counter() - started_at, 4)
    return result


def preload_essentia_runtime(config: WorkerConfig) -> dict[str, Any]:
    report = {
        "ok": essentia_available(),
        "models": [],
        "warnings": [],
    }

    if not essentia_available():
        report["warnings"].append("Essentia runtime unavailable.")
        return report

    dummy_audio = np.zeros((config.classifier_sample_rate * max(int(config.classifier_clip_duration_sec), 3),), dtype=np.float32)

    maest_feature_model = _resolve(config, config.maest_feature_model)
    effnet_feature_model = _resolve(config, config.effnet_feature_model)
    if maest_feature_model:
        try:
            _extract_maest_embeddings(dummy_audio, maest_feature_model)
            report["models"].append({"name": "maestFeature", "model": maest_feature_model.config.name, "ready": True})
        except Exception as error:  # pragma: no cover - runtime safeguards
            report["warnings"].append(f"MAEST preload skipped: {error}")

    if effnet_feature_model:
        try:
            _extract_effnet_embeddings(dummy_audio, effnet_feature_model)
            report["models"].append({"name": "effnetFeature", "model": effnet_feature_model.config.name, "ready": True})
        except Exception as error:  # pragma: no cover - runtime safeguards
            report["warnings"].append(f"Effnet preload skipped: {error}")

    report["ok"] = bool(report["models"])
    return report
