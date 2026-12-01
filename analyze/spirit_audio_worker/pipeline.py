from __future__ import annotations

from typing import Any, Callable

from .beat_grid import compute_beat_grid
from .config import WorkerConfig
from .essentia_pipeline import run_essentia_enrichment
from .io_utils import download_audio_file, make_workdir
from .librosa_pipeline import DSPBundle, run_librosa_pipeline


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, float(value)))


def _dominant_labels(scores: dict[str, float], count: int = 4) -> list[str]:
    return [label for label, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:count]]


def _instrumental_windows(vocal_regions: list[dict[str, Any]], duration_sec: float) -> list[dict[str, Any]]:
    windows = [region for region in vocal_regions if region["regionType"] == "instrumental"]
    if windows:
        return windows
    return []


def _derive_sport_scores(
    bundle: DSPBundle,
    mood_scores: dict[str, float],
    danceability: float | None,
    engagement: float | None,
    approachability: float | None,
    vocal_global_score: float,
) -> dict[str, float]:
    bpm_norm = _clamp((bundle.bpm - 80.0) / 100.0, 0.0, 1.0)
    energy = bundle.metrics["rmsAverage"]
    density = bundle.metrics["rhythmicDensity"]
    dynamic = bundle.metrics["dynamicRange"]
    dance = danceability if danceability is not None else min(1.0, (density * 0.6 + energy * 0.4))
    engage = engagement if engagement is not None else min(1.0, (energy * 0.55 + density * 0.45))
    approachable = approachability if approachability is not None else 0.5

    powerful = max(mood_scores.get("powerful", 0.0), mood_scores.get("epic", 0.0), mood_scores.get("motivational", 0.0))
    fast = max(mood_scores.get("fast", 0.0), mood_scores.get("energetic", 0.0), bpm_norm)
    calm = max(mood_scores.get("calm", 0.0), mood_scores.get("relaxing", 0.0), mood_scores.get("meditative", 0.0))
    positive = max(mood_scores.get("upbeat", 0.0), mood_scores.get("uplifting", 0.0), mood_scores.get("happy", 0.0))
    sport = mood_scores.get("sport", 0.0)
    dramatic = max(mood_scores.get("dramatic", 0.0), mood_scores.get("trailer", 0.0), mood_scores.get("action", 0.0))
    vocal_penalty = vocal_global_score * 0.25

    def around(target: float, spread: float) -> float:
        return _clamp(1 - abs(bundle.bpm - target) / spread, 0.0, 1.0)

    scores = {
        "warmup": 0.30 * around(108.0, 30.0) + 0.20 * positive + 0.15 * approachable + 0.15 * dance + 0.10 * (1 - fast) + 0.10 * (1 - energy),
        "endurance": 0.22 * around(122.0, 24.0) + 0.22 * energy + 0.18 * density + 0.16 * dance + 0.12 * positive + 0.10 * engage,
        "steady_cardio": 0.24 * around(126.0, 18.0) + 0.20 * energy + 0.20 * density + 0.16 * dance + 0.10 * sport + 0.10 * (1 - dynamic),
        "interval_hiit": 0.22 * fast + 0.22 * powerful + 0.18 * engage + 0.16 * energy + 0.12 * sport + 0.10 * dramatic,
        "sprint": 0.24 * fast + 0.24 * powerful + 0.18 * energy + 0.14 * dramatic + 0.10 * sport + 0.10 * density,
        "cooldown": 0.32 * calm + 0.18 * approachable + 0.14 * (1 - bpm_norm) + 0.14 * (1 - energy) + 0.12 * (1 - density) + 0.10 * positive,
        "mixed": 0.22 * engage + 0.18 * dance + 0.18 * positive + 0.14 * powerful + 0.14 * sport + 0.14 * dynamic,
        "recovery": 0.30 * calm + 0.20 * approachable + 0.16 * (1 - fast) + 0.14 * (1 - energy) + 0.10 * positive + 0.10 * (1 - density),
    }

    if vocal_penalty > 0:
        scores["sprint"] = max(0.0, scores["sprint"] - vocal_penalty * 0.4)
        scores["interval_hiit"] = max(0.0, scores["interval_hiit"] - vocal_penalty * 0.2)

    return {key: _round(_clamp(value, 0.0, 1.0), 4) for key, value in scores.items()}


def _build_predictions(bundle: DSPBundle, essentia: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None, dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    top_styles: list[dict[str, Any]] = []
    broad_genre = None
    style_predictions = []
    if essentia.get("styles") and essentia["styles"]["top"]:
        top_styles = essentia["styles"]["top"]
        primary = top_styles[0] if top_styles else None
        broad_genre = essentia.get("broadGenre", {}).get("top", [{"label": broad_genre}])[0]["label"] if essentia.get("broadGenre") else essentia["styles"].get("broadGenreFromStyle")
        style_predictions.append({
            "modelName": "genre_discogs400/essentia",
            "primaryStyle": primary["label"] if primary else None,
            "primaryStyleConfidence": primary["score"] if primary else None,
            "broadGenre": broad_genre,
            "broadGenreConfidence": essentia.get("broadGenre", {}).get("top", [{"score": primary["score"] if primary else None}])[0]["score"] if essentia.get("broadGenre") else (primary["score"] if primary else None),
            "topStyles": top_styles[:5],
            "rawScores": essentia["styles"]["scores"],
        })

    if essentia.get("broadGenre") and essentia["broadGenre"]["top"]:
        broad_top = essentia["broadGenre"]["top"][:5]
        top_broad = broad_top[0]
        broad_genre = broad_genre or top_broad["label"]
        if style_predictions:
            style_predictions[0]["broadGenre"] = broad_genre
            style_predictions[0]["broadGenreConfidence"] = top_broad["score"]
        else:
            style_predictions.append({
                "modelName": "genre_mtgjamendo/essentia",
                "primaryStyle": None,
                "primaryStyleConfidence": None,
                "broadGenre": broad_genre,
                "broadGenreConfidence": top_broad["score"],
                "topStyles": broad_top,
                "rawScores": essentia["broadGenre"]["scores"],
            })

    mood_scores: dict[str, float] = {}
    mood_predictions = []
    if essentia.get("moods") and essentia["moods"]["scores"]:
        mood_scores = {key: _round(value, 4) for key, value in essentia["moods"]["scores"].items()}
        danceability_score = essentia.get("danceability")
        engagement_score = essentia.get("engagement")
        approachability_score = essentia.get("approachability")
        mood_predictions.append({
            "modelName": "mood_theme_mtgjamendo/essentia",
            "dominantMoods": _dominant_labels({key: value for key, value in mood_scores.items() if value >= 0.18}, 5),
            "moodScores": mood_scores,
            "sportContextLabels": [label for label, score in mood_scores.items() if label in {"sport", "fast", "powerful", "upbeat", "energetic", "motivational", "epic"} and score >= 0.35],
            "danceabilityScore": _round(_clamp(danceability_score if danceability_score is not None else bundle.metrics["rhythmicDensity"], 0.0, 1.0), 4),
            "engagementScore": _round(_clamp(engagement_score if engagement_score is not None else bundle.metrics["rmsAverage"], 0.0, 1.0), 4),
            "approachabilityScore": _round(_clamp(approachability_score if approachability_score is not None else 1 - mood_scores.get("aggressive", 0.0) * 0.5, 0.0, 1.0), 4),
        })
    return top_styles, broad_genre, mood_scores, style_predictions, mood_predictions


def analyze_track(
    track_payload: dict[str, Any],
    config: WorkerConfig,
    progress_callback: Callable[[str, str | None, dict[str, Any] | None], None] | None = None,
) -> dict[str, Any]:
    def report(stage: str, message: str | None = None, extra: dict[str, Any] | None = None) -> None:
        if progress_callback:
            progress_callback(stage, message, extra)

    workdir = make_workdir()
    report("download_audio", "Downloading audio file.", {"fileUrl": track_payload.get("fileUrl")})
    audio_path = download_audio_file(track_payload["fileUrl"], workdir)
    report("librosa_dsp", "Running librosa DSP analysis.", {"audioPath": str(audio_path)})
    bundle = run_librosa_pipeline(audio_path, str(track_payload["trackId"]), config)
    # Grille rythmique (enchaînements calés des séances 40fit) : un échec n'arrête jamais l'analyse.
    report("beat_grid", "Detecting beats and downbeats.", None)
    try:
        beat_grid = compute_beat_grid(audio_path, bundle.signals["dspAudio"], bundle.signals.get("dspSampleRate", config.dsp_sample_rate))
    except Exception as error:  # noqa: BLE001
        beat_grid = None
        report("beat_grid", f"Beat grid failed: {error!r}"[:300], None)
    report("essentia_enrichment", "Running Essentia enrichment.", {
        "clipStartSec": bundle.signals.get("classifierClipStartSec"),
        "clipEndSec": bundle.signals.get("classifierClipEndSec"),
    })
    essentia = run_essentia_enrichment(
        audio_path,
        bundle.signals["classifierClipAudio"],
        bundle.signals["classifierSampleRate"],
        config,
        bundle.segments,
        voice_audio=bundle.signals["classifierAudio"],
        stage_callback=report,
    )
    report("compose_response", "Composing analysis payload.", None)
    top_styles, broad_genre, mood_scores, style_predictions, mood_predictions = _build_predictions(bundle, essentia)
    voice_regions = essentia["voiceTimeline"] or bundle.vocal_regions
    instrumental_windows = _instrumental_windows((essentia["voiceTimeline"] or []) + bundle.instrumental_windows, bundle.duration_sec)
    vocal_global_score = _round(
        sum((region["endSec"] - region["startSec"]) * (region["confidence"] if region["regionType"] != "instrumental" else 1 - region["confidence"]) for region in voice_regions)
        / max(bundle.duration_sec, 1.0),
        4,
    ) if voice_regions else 0.0
    danceability = mood_predictions[0]["danceabilityScore"] if mood_predictions else essentia.get("danceability")
    engagement = mood_predictions[0]["engagementScore"] if mood_predictions else essentia.get("engagement")
    approachability = mood_predictions[0]["approachabilityScore"] if mood_predictions else essentia.get("approachability")
    sport_scores = _derive_sport_scores(bundle, mood_scores, danceability, engagement, approachability, vocal_global_score)
    embeddings = essentia.get("embeddings") or bundle.embeddings
    classification_ready = bool(style_predictions or mood_predictions or essentia.get("voiceTimeline"))

    return {
        "trackId": str(track_payload["trackId"]),
        "analysisVersion": str(track_payload.get("analysisVersion") or "2.0.0"),
        "durationSec": bundle.duration_sec,
        "tempo": {"bpm": bundle.bpm, "stability": bundle.tempo_stability, "localTempo": bundle.local_tempo},
        "energyCurve": bundle.energy_curve,
        "frames": bundle.frames,
        "segments": bundle.segments,
        "events": bundle.events,
        "vocals": {"globalScore": vocal_global_score, "regions": voice_regions, "instrumentalWindows": instrumental_windows},
        "styles": {
            "primary": style_predictions[0]["primaryStyle"] if style_predictions else None,
            "broadGenre": broad_genre,
            "topStyles": top_styles[:5] if top_styles else (style_predictions[0]["topStyles"][:5] if style_predictions else []),
            "predictions": style_predictions,
        },
        "moods": {
            "dominant": mood_predictions[0]["dominantMoods"] if mood_predictions else [],
            "scores": mood_scores,
            "danceability": danceability,
            "engagement": engagement,
            "approachability": approachability,
            "sportContextLabels": mood_predictions[0]["sportContextLabels"] if mood_predictions else [],
            "predictions": mood_predictions,
        },
        "sportScores": sport_scores,
        "punchlineSlots": bundle.punchline_slots,
        "beatGrid": beat_grid,
        "embeddings": embeddings,
        "stems": essentia["stems"],
        "raw": {
            "worker": "python-librosa-essentia",
            "librosa": {"beats": bundle.beats, "onsets": bundle.onsets, "metrics": bundle.metrics},
            "classifierClip": {
                "startSec": bundle.signals.get("classifierClipStartSec"),
                "endSec": bundle.signals.get("classifierClipEndSec"),
            },
            "essentia": essentia["raw"],
            "classificationReady": classification_ready,
            "sportScoreSource": "derived-dsp-ai",
        },
    }
