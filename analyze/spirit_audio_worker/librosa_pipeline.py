from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from .config import WorkerConfig


FRAME_LENGTH = 2048
HOP_LENGTH = 512


@dataclass
class DSPBundle:
    duration_sec: float
    bpm: float
    tempo_stability: float
    local_tempo: list[dict[str, float]]
    beats: list[float]
    onsets: list[float]
    energy_curve: list[dict[str, float]]
    frames: list[dict[str, float]]
    segments: list[dict[str, Any]]
    events: list[dict[str, Any]]
    vocal_regions: list[dict[str, Any]]
    instrumental_windows: list[dict[str, Any]]
    punchline_slots: list[dict[str, Any]]
    embeddings: dict[str, Any]
    metrics: dict[str, float]
    signals: dict[str, Any]


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, float(value)))


def _normalize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.size == 0:
        return array
    low = float(np.min(array))
    high = float(np.max(array))
    if abs(high - low) < 1e-9:
        return np.zeros_like(array)
    return (array - low) / (high - low)


def _windowed_tempo(y: np.ndarray, sr: int, duration_sec: float) -> list[dict[str, float]]:
    local = []
    cursor = 0.0
    while cursor < duration_sec:
        start = int(cursor * sr)
        end = int(min(len(y), start + 12.0 * sr))
        clip = y[start:end]
        if clip.size < sr:
            break
        onset_envelope = librosa.onset.onset_strength(y=clip, sr=sr, hop_length=HOP_LENGTH)
        bpm = float(librosa.feature.tempo(onset_envelope=onset_envelope, sr=sr, aggregate=np.median)[0]) if onset_envelope.size else 0.0
        local.append({
            "startSec": _round(cursor, 2),
            "endSec": _round(min(duration_sec, cursor + 12.0), 2),
            "bpm": _round(bpm, 2),
            "confidence": _round(_clamp(0.55 + np.std(onset_envelope) * 0.05 if onset_envelope.size else 0.45, 0.0, 1.0), 4),
        })
        cursor += 6.0
        if len(local) >= 64:
            break
    return local


def _segment_boundaries(
    rms: np.ndarray,
    centroid: np.ndarray,
    onset_strength: np.ndarray,
    frame_count: int,
    target_segments: int,
) -> np.ndarray:
    if frame_count <= 2:
        return np.asarray([0, max(frame_count - 1, 0)])

    rms_delta = np.abs(np.diff(rms, prepend=rms[:1]))
    centroid_delta = np.abs(np.diff(centroid, prepend=centroid[:1]))
    onset_signal = onset_strength[:frame_count] if onset_strength.size else np.zeros((frame_count,), dtype=np.float32)
    novelty = _normalize(0.55 * rms_delta + 0.30 * centroid_delta + 0.15 * onset_signal)

    min_gap = max(12, frame_count // max(target_segments * 2, 2))
    boundaries = {0, frame_count - 1}

    for frame_index in np.argsort(novelty)[::-1]:
        if frame_index <= min_gap or frame_index >= frame_count - min_gap:
            continue
        if any(abs(frame_index - existing) < min_gap for existing in boundaries):
            continue
        boundaries.add(int(frame_index))
        if len(boundaries) >= target_segments + 1:
            break

    return np.asarray(sorted(boundaries))


def _label_segments(boundaries: np.ndarray, frame_times: np.ndarray, energy: np.ndarray, vocality: np.ndarray) -> list[dict[str, Any]]:
    segments = []

    for index in range(len(boundaries) - 1):
        start_frame = int(boundaries[index])
        end_frame = int(boundaries[index + 1])
        if end_frame <= start_frame:
            continue
        avg_energy = float(np.mean(energy[start_frame:end_frame]))
        avg_vocality = float(np.mean(vocality[start_frame:end_frame]))
        segments.append({
            "index": len(segments),
            "startSec": _round(frame_times[start_frame], 2),
            "endSec": _round(frame_times[min(end_frame, len(frame_times) - 1)], 2),
            "type": "section",
            "label": f"Section {len(segments) + 1}",
            "averageEnergy": _round(avg_energy, 4),
            "averageVocality": _round(avg_vocality, 4),
            "confidence": 0.72,
            "metadata": {"labelSource": "neutral-dsp-boundary"},
        })
    return segments


def _classify_segments(segments: list[dict[str, Any]], duration_sec: float) -> list[dict[str, Any]]:
    if not segments:
        return segments

    energies = np.asarray([segment["averageEnergy"] for segment in segments], dtype=np.float32)
    low_energy = float(np.percentile(energies, 30)) if energies.size else 0.25
    high_energy = float(np.percentile(energies, 78)) if energies.size else 0.72

    for index, segment in enumerate(segments):
        start_sec = float(segment["startSec"])
        end_sec = float(segment["endSec"])
        segment_duration = max(0.0, end_sec - start_sec)
        position_start = start_sec / max(duration_sec, 1e-6)
        position_end = end_sec / max(duration_sec, 1e-6)
        previous_energy = segments[index - 1]["averageEnergy"] if index > 0 else segment["averageEnergy"]
        next_energy = segments[index + 1]["averageEnergy"] if index + 1 < len(segments) else segment["averageEnergy"]

        segment_type = "plateau"
        label = f"Segment {index + 1}"
        metadata = {**segment.get("metadata", {}), "labelSource": "dsp-heuristic"}

        if index == 0 and position_end <= 0.18:
            segment_type = "intro"
            label = "Intro"
        elif index == len(segments) - 1 and position_start >= 0.74:
            segment_type = "outro"
            label = "Outro"
        elif segment["averageEnergy"] <= low_energy and segment_duration >= 3.0:
            segment_type = "break"
            label = "Break"
        elif next_energy - segment["averageEnergy"] >= 0.13:
            segment_type = "build"
            metadata["buildProfile"] = "rapid" if segment_duration <= 8.0 else "gradual"
            label = "Build rapide" if metadata["buildProfile"] == "rapid" else "Build"
        elif segment["averageEnergy"] >= high_energy and segment["averageEnergy"] - previous_energy >= 0.06:
            segment_type = "climax"
            label = "Climax"
        elif previous_energy <= low_energy and segment["averageEnergy"] >= min(high_energy, previous_energy + 0.08):
            segment_type = "relance"
            label = "Relance"
        else:
            segment_type = "plateau"
            label = "Plateau"

        if segment["averageVocality"] >= 0.66:
            metadata["vocalDominant"] = True

        segment["type"] = segment_type
        segment["label"] = label
        segment["metadata"] = metadata

    return segments


def _merge_regions(frame_times: np.ndarray, values: np.ndarray, predicate, region_type: str, confidence_bias: float = 0.0) -> list[dict[str, Any]]:
    regions = []
    start_index = None
    for index, value in enumerate(values):
        if predicate(value) and start_index is None:
            start_index = index
        elif start_index is not None and not predicate(value):
            regions.append({
                "startSec": _round(frame_times[start_index], 2),
                "endSec": _round(frame_times[min(index, len(frame_times) - 1)], 2),
                "regionType": region_type,
                "confidence": _round(_clamp(float(np.mean(values[start_index:index])) + confidence_bias, 0.0, 1.0), 4),
                "metadata": {},
            })
            start_index = None

    if start_index is not None:
        regions.append({
            "startSec": _round(frame_times[start_index], 2),
            "endSec": _round(frame_times[-1], 2),
            "regionType": region_type,
            "confidence": _round(_clamp(float(np.mean(values[start_index:])) + confidence_bias, 0.0, 1.0), 4),
            "metadata": {},
        })
    return [region for region in regions if region["endSec"] > region["startSec"]]


def _build_vocal_regions(frame_times: np.ndarray, spectral_centroid: np.ndarray, inverse_flatness: np.ndarray, zcr: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    vocal_probability = _normalize(0.50 * inverse_flatness + 0.30 * spectral_centroid + 0.20 * zcr)
    vocal_regions = _merge_regions(frame_times, vocal_probability, lambda value: value >= 0.58, "vocal")
    mixed_regions = _merge_regions(frame_times, vocal_probability, lambda value: 0.35 <= value < 0.58, "mixed", 0.08)
    instrumental = _merge_regions(frame_times, 1 - vocal_probability, lambda value: value >= 0.66, "instrumental")
    return vocal_regions + mixed_regions, instrumental, vocal_probability


def _build_events(
    segments: list[dict[str, Any]],
    energy_curve: np.ndarray,
    frame_times: np.ndarray,
    onsets: list[float],
    onset_strength: np.ndarray,
    vocal_probability: np.ndarray,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    silence_threshold = float(np.percentile(energy_curve, 10)) if energy_curve.size else 0.05
    high_energy_threshold = float(np.percentile(energy_curve, 75)) if energy_curve.size else 0.75
    low_energy_threshold = float(np.percentile(energy_curve, 25)) if energy_curve.size else 0.25

    for index, segment in enumerate(segments):
        previous_energy = segments[index - 1]["averageEnergy"] if index > 0 else segment["averageEnergy"]
        next_energy = segments[index + 1]["averageEnergy"] if index + 1 < len(segments) else segment["averageEnergy"]
        if segment["averageEnergy"] <= low_energy_threshold:
            event_type = "break"
        elif next_energy - segment["averageEnergy"] >= 0.14:
            event_type = "buildup"
        elif segment["averageEnergy"] >= high_energy_threshold and segment["averageEnergy"] - previous_energy >= 0.08:
            event_type = "drop"
        else:
            event_type = "transition"
        events.append({
            "index": len(events),
            "type": event_type,
            "startSec": segment["startSec"],
            "endSec": segment["endSec"],
            "confidence": _round(_clamp(0.62 + segment["averageEnergy"] * 0.3, 0.0, 1.0), 4),
            "impactScore": _round(_clamp(segment["averageEnergy"], 0.0, 1.0), 4),
            "payload": {
                "segmentType": segment["type"],
                "segmentLabel": segment["label"],
                "profile": segment.get("metadata", {}).get("buildProfile"),
            },
        })

    low_energy_mask = np.logical_and(energy_curve <= silence_threshold, onset_strength[: len(energy_curve)] <= 0.18 if onset_strength.size else True)
    start_index = None
    for frame_index, is_low in enumerate(low_energy_mask):
        if is_low and start_index is None:
            start_index = frame_index
        elif not is_low and start_index is not None:
            end_index = frame_index
            duration_sec = float(frame_times[min(end_index, len(frame_times) - 1)] - frame_times[start_index])
            if duration_sec >= 0.08:
                events.append({
                    "index": len(events),
                    "type": "silence",
                    "startSec": _round(frame_times[start_index], 2),
                    "endSec": _round(frame_times[min(end_index, len(frame_times) - 1)], 2),
                    "confidence": 0.76 if duration_sec <= 0.8 else 0.68,
                    "impactScore": _round(_clamp(1 - float(np.mean(energy_curve[start_index:end_index])) if end_index > start_index else 1.0, 0.0, 1.0), 4),
                    "payload": {
                        "micro": duration_sec <= 0.8,
                        "durationSec": _round(duration_sec, 3),
                    },
                })
            start_index = None
    if start_index is not None:
        end_index = len(frame_times) - 1
        duration_sec = float(frame_times[end_index] - frame_times[start_index])
        if duration_sec >= 0.08:
            events.append({
                "index": len(events),
                "type": "silence",
                "startSec": _round(frame_times[start_index], 2),
                "endSec": _round(frame_times[end_index], 2),
                "confidence": 0.72,
                "impactScore": _round(_clamp(1 - float(np.mean(energy_curve[start_index:])) if len(energy_curve[start_index:]) else 1.0, 0.0, 1.0), 4),
                "payload": {
                    "micro": duration_sec <= 0.8,
                    "durationSec": _round(duration_sec, 3),
                },
            })

    if vocal_probability.size:
        voice_active = vocal_probability >= 0.58
        transitions = np.diff(voice_active.astype(np.int8), prepend=voice_active[:1].astype(np.int8))
        for frame_index, delta in enumerate(transitions):
            if delta == 1:
                events.append({
                    "index": len(events),
                    "type": "vocal_entry",
                    "startSec": _round(frame_times[min(frame_index, len(frame_times) - 1)], 2),
                    "endSec": None,
                    "confidence": _round(_clamp(float(vocal_probability[min(frame_index, len(vocal_probability) - 1)]), 0.0, 1.0), 4),
                    "impactScore": 0.35,
                    "payload": {},
                })
            elif delta == -1:
                events.append({
                    "index": len(events),
                    "type": "vocal_exit",
                    "startSec": _round(frame_times[min(frame_index, len(frame_times) - 1)], 2),
                    "endSec": None,
                    "confidence": _round(_clamp(float(1 - vocal_probability[min(frame_index, len(vocal_probability) - 1)]), 0.0, 1.0), 4),
                    "impactScore": 0.32,
                    "payload": {},
                })

    for onset in onsets[:12]:
        events.append({
            "index": len(events),
            "type": "onset",
            "startSec": _round(onset, 2),
            "endSec": None,
            "confidence": 0.58,
            "impactScore": 0.45,
            "payload": {},
        })

    events = sorted(events, key=lambda item: (float(item["startSec"]), float(item.get("impactScore") or 0)), reverse=False)
    for index, event in enumerate(events):
        event["index"] = index
    return events[:96]


def _build_punchline_slots(instrumental_windows: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slots = []
    for window in instrumental_windows:
        duration = window["endSec"] - window["startSec"]
        if duration < 2.5:
            continue
        slot_type = "mid_section_gap"
        if window["startSec"] <= 8:
            slot_type = "intro_hole"
        elif segments and window["endSec"] >= segments[-1]["endSec"] - 8:
            slot_type = "outro_hole"
        slot_score = 0.45 + window["confidence"] * 0.35 + min(duration / 8.0, 0.2)
        slots.append({
            "startSec": window["startSec"],
            "endSec": window["endSec"],
            "slotScore": _round(_clamp(slot_score, 0.0, 1.0), 4),
            "slotType": slot_type,
            "safetyLevel": _round(_clamp(window["confidence"], 0.0, 1.0), 4),
            "reason": {"source": "librosa-window", "durationSec": _round(duration, 2)},
        })
    return slots[:12]


def _mel_embedding(y: np.ndarray, sr: int, n_mels: int, bins: int) -> list[float]:
    if y.size == 0:
        return [0.0] * (n_mels * bins)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=512)
    mel_db = librosa.power_to_db(mel + 1e-6, ref=np.max)
    splits = np.array_split(mel_db, bins, axis=1)
    embedding = np.concatenate([np.mean(split, axis=1) if split.size else np.zeros((n_mels,)) for split in splits])
    embedding = _normalize(embedding)
    return [_round(value * 2 - 1, 6) for value in embedding.tolist()]


def _select_classifier_clip(y: np.ndarray, sr: int, clip_duration_sec: float) -> tuple[np.ndarray, float, float]:
    if y.size == 0:
        return y, 0.0, 0.0

    clip_size = max(int(clip_duration_sec * sr), sr * 10)
    total_size = len(y)
    total_duration_sec = total_size / sr

    if total_size <= clip_size:
        return y.astype("float32"), 0.0, _round(total_duration_sec, 4)

    rms = librosa.feature.rms(y=y, frame_length=4096, hop_length=1024)[0]
    frame_times = librosa.times_like(rms, sr=sr, hop_length=1024)
    peak_index = int(np.argmax(rms)) if rms.size else 0
    center_sec = float(frame_times[min(peak_index, len(frame_times) - 1)]) if frame_times.size else total_duration_sec / 2
    start_sec = max(0.0, min(center_sec - clip_duration_sec / 2, total_duration_sec - clip_duration_sec))
    end_sec = min(total_duration_sec, start_sec + clip_duration_sec)
    start_sample = int(start_sec * sr)
    end_sample = min(total_size, start_sample + clip_size)
    clip = y[start_sample:end_sample]
    if clip.size < clip_size:
        clip = np.pad(clip, (0, clip_size - clip.size))
    return clip.astype("float32"), _round(start_sec, 4), _round(end_sec, 4)


def run_librosa_pipeline(audio_path: Path, track_id: str, config: WorkerConfig) -> DSPBundle:
    y_dsp, sr_dsp = librosa.load(audio_path, sr=config.dsp_sample_rate, mono=True)
    if sr_dsp == config.classifier_sample_rate:
        y_classifier = y_dsp.astype("float32")
        sr_classifier = sr_dsp
    else:
        y_classifier = librosa.resample(y_dsp, orig_sr=sr_dsp, target_sr=config.classifier_sample_rate).astype("float32")
        sr_classifier = config.classifier_sample_rate
    classifier_clip, classifier_clip_start_sec, classifier_clip_end_sec = _select_classifier_clip(
        y_classifier,
        sr_classifier,
        config.classifier_clip_duration_sec,
    )
    duration_sec = float(librosa.get_duration(y=y_dsp, sr=sr_dsp))

    onset_envelope = librosa.onset.onset_strength(y=y_dsp, sr=sr_dsp, hop_length=HOP_LENGTH)
    bpm, beat_frames = librosa.beat.beat_track(y=y_dsp, sr=sr_dsp, onset_envelope=onset_envelope)
    bpm = float(np.ravel(bpm)[0]) if np.size(bpm) else 0.0
    beat_frames = np.asarray(beat_frames)
    beats = librosa.frames_to_time(beat_frames, sr=sr_dsp).tolist()
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_envelope, sr=sr_dsp, units="frames")
    onset_times = librosa.frames_to_time(onset_frames, sr=sr_dsp).tolist()

    rms = librosa.feature.rms(y=y_dsp, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    spectral_centroid_hz = librosa.feature.spectral_centroid(y=y_dsp, sr=sr_dsp, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    spectral_rolloff_hz = librosa.feature.spectral_rolloff(y=y_dsp, sr=sr_dsp, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    zcr = librosa.feature.zero_crossing_rate(y_dsp, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    spectral_flatness = librosa.feature.spectral_flatness(y=y_dsp, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    frame_times = librosa.times_like(rms, sr=sr_dsp, hop_length=HOP_LENGTH)

    norm_rms = _normalize(rms)
    norm_centroid = _normalize(spectral_centroid_hz)
    norm_rolloff = _normalize(spectral_rolloff_hz)
    norm_zcr = _normalize(zcr)
    inverse_flatness = 1 - _normalize(spectral_flatness)
    norm_onset = _normalize(onset_envelope) if onset_envelope.size else np.zeros_like(norm_rms)

    local_tempo = _windowed_tempo(y_dsp, sr_dsp, duration_sec)
    boundaries = _segment_boundaries(
        norm_rms,
        norm_centroid,
        norm_onset,
        len(frame_times),
        int(np.clip(round(duration_sec / 28.0), 4, 9)),
    )
    vocal_regions, instrumental_windows, vocal_probability = _build_vocal_regions(frame_times, norm_centroid, inverse_flatness, norm_zcr)
    segments = _label_segments(boundaries, frame_times, norm_rms, vocal_probability)
    segments = _classify_segments(segments, duration_sec)
    events = _build_events(
        segments,
        norm_rms,
        frame_times,
        onset_times,
        norm_onset if onset_envelope.size else np.zeros_like(norm_rms),
        vocal_probability,
    )
    energy_curve = [{"time": _round(time, 2), "value": _round(value, 4)} for time, value in zip(frame_times.tolist(), norm_rms.tolist())]

    frames = []
    for index in range(max(0, len(frame_times) - 1)):
        frames.append({
            "index": index,
            "startSec": _round(frame_times[index], 2),
            "endSec": _round(frame_times[index + 1], 2),
            "rms": _round(norm_rms[index], 4),
            "energy": _round(norm_rms[index], 4),
            "spectralCentroid": _round(norm_centroid[index], 4),
            "spectralRolloff": _round(norm_rolloff[index], 4),
            "zeroCrossingRate": _round(norm_zcr[index], 4),
            "onsetStrength": _round(norm_onset[min(index, len(norm_onset) - 1)] if norm_onset.size else 0.0, 4),
            "tempoLocal": local_tempo[min(index * len(local_tempo) // max(len(frame_times) - 1, 1), max(len(local_tempo) - 1, 0))]["bpm"] if local_tempo else bpm,
            "vocalProbability": _round(vocal_probability[index], 4),
        })

    punchline_slots = _build_punchline_slots(instrumental_windows, segments)
    global_embedding = _mel_embedding(classifier_clip, sr_classifier, config.embedding_bands, config.embedding_bins)
    segment_embeddings = []
    for segment in segments[:8]:
        start_sample = int(segment["startSec"] * sr_classifier)
        end_sample = int(segment["endSec"] * sr_classifier)
        clip = y_classifier[start_sample:end_sample]
        if clip.size < sr_classifier:
            continue
        segment_embeddings.append({
            "segmentIndex": segment["index"],
            "modelName": "librosa-mel-768",
            "embedding": _mel_embedding(clip, sr_classifier, config.embedding_bands, config.embedding_bins),
        })

    metrics = {
        "rmsAverage": _round(float(np.mean(norm_rms)), 4),
        "spectralCentroidAverage": _round(float(np.mean(norm_centroid)), 4),
        "spectralRolloffAverage": _round(float(np.mean(norm_rolloff)), 4),
        "zcrAverage": _round(float(np.mean(norm_zcr)), 4),
        "dynamicRange": _round(float(np.percentile(norm_rms, 95) - np.percentile(norm_rms, 10)), 4),
        "rhythmicDensity": _round(_clamp(len(onset_times) / max(duration_sec, 1.0) / 2.5, 0.0, 1.0), 4),
    }

    return DSPBundle(
        duration_sec=_round(duration_sec, 4),
        bpm=_round(bpm, 4),
        tempo_stability=_round(_clamp(1.0 - np.std([entry["bpm"] for entry in local_tempo]) / max(bpm, 1.0), 0.0, 1.0), 4),
        local_tempo=local_tempo,
        beats=[_round(value, 3) for value in beats],
        onsets=[_round(value, 3) for value in onset_times],
        energy_curve=energy_curve,
        frames=frames,
        segments=segments,
        events=events,
        vocal_regions=vocal_regions,
        instrumental_windows=instrumental_windows,
        punchline_slots=punchline_slots,
        embeddings={"modelName": "librosa-mel-768", "global": global_embedding, "segments": segment_embeddings},
        metrics=metrics,
        signals={
            "classifierAudio": y_classifier,
            "classifierClipAudio": classifier_clip,
            "classifierClipStartSec": classifier_clip_start_sec,
            "classifierClipEndSec": classifier_clip_end_sec,
            "classifierSampleRate": sr_classifier,
            "dspAudio": y_dsp,
            "dspSampleRate": sr_dsp,
        },
    )
