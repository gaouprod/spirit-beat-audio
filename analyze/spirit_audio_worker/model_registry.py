from __future__ import annotations

from .config import ModelConfig


MODEL_BASE = "https://essentia.upf.edu/models"


DEFAULT_MAEST_FEATURE_MODEL = ModelConfig(
    name="discogs-maest-30s-pw",
    kind="maest_feature",
    path=None,
    url=f"{MODEL_BASE}/feature-extractors/maest/discogs-maest-30s-pw-2.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/feature-extractors/maest/discogs-maest-30s-pw-2.json",
    output_names=("PartitionedCall/Identity_12",),
)

DEFAULT_EFFNET_FEATURE_MODEL = ModelConfig(
    name="discogs-effnet-bs64",
    kind="effnet_feature",
    path=None,
    url=f"{MODEL_BASE}/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.json",
    output_names=("PartitionedCall:1",),
)

DEFAULT_STYLE_HEAD_MODEL = ModelConfig(
    name="genre_discogs400-discogs-maest-30s-pw",
    kind="pool_head",
    path=None,
    url=f"{MODEL_BASE}/classification-heads/genre_discogs400/genre_discogs400-discogs-maest-30s-pw-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/classification-heads/genre_discogs400/genre_discogs400-discogs-maest-30s-pw-1.json",
    input_name="embeddings",
)

DEFAULT_BROAD_GENRE_MODEL = ModelConfig(
    name="mtg_jamendo_genre-discogs-effnet",
    kind="head_2d",
    path=None,
    url=f"{MODEL_BASE}/classification-heads/mtg_jamendo_genre/mtg_jamendo_genre-discogs-effnet-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/classification-heads/mtg_jamendo_genre/mtg_jamendo_genre-discogs-effnet-1.json",
)

DEFAULT_MOOD_MODEL = ModelConfig(
    name="mtg_jamendo_moodtheme-discogs-effnet",
    kind="head_2d",
    path=None,
    url=f"{MODEL_BASE}/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.json",
)

DEFAULT_DANCEABILITY_MODEL = ModelConfig(
    name="danceability-discogs-effnet",
    kind="head_2d",
    path=None,
    url=f"{MODEL_BASE}/classification-heads/danceability/danceability-discogs-effnet-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/classification-heads/danceability/danceability-discogs-effnet-1.json",
)

DEFAULT_ENGAGEMENT_MODEL = ModelConfig(
    name="engagement_regression-discogs-effnet",
    kind="head_2d",
    path=None,
    url=f"{MODEL_BASE}/classification-heads/engagement/engagement_regression-discogs-effnet-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/classification-heads/engagement/engagement_regression-discogs-effnet-1.json",
)

DEFAULT_APPROACHABILITY_MODEL = ModelConfig(
    name="approachability_regression-discogs-effnet",
    kind="head_2d",
    path=None,
    url=f"{MODEL_BASE}/classification-heads/approachability/approachability_regression-discogs-effnet-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/classification-heads/approachability/approachability_regression-discogs-effnet-1.json",
)

DEFAULT_VOICE_MODEL = ModelConfig(
    name="voice_instrumental-discogs-effnet",
    kind="head_2d",
    path=None,
    url=f"{MODEL_BASE}/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.json",
    window_sec=3.0,
    hop_sec=1.5,
)

DEFAULT_SPLEETER_2STEM_MODEL = ModelConfig(
    name="spleeter-2s",
    kind="spleeter",
    path=None,
    url=f"{MODEL_BASE}/source-separation/spleeter/spleeter-2s-3.pb",
    metadata_path=None,
    metadata_url=f"{MODEL_BASE}/source-separation/spleeter/spleeter-2s-3.json",
    input_name="waveform",
    output_names=("waveform_vocals", "waveform_accompaniment"),
)
