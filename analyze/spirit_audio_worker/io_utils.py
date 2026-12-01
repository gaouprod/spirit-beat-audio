from __future__ import annotations

import mimetypes
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests


def make_workdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="spirit-audio-worker-"))


def guess_suffix_from_url(url: str) -> str:
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix
    if suffix:
        return suffix
    guessed = mimetypes.guess_extension("audio/mpeg")
    return guessed or ".bin"


def download_audio_file(url: str, workdir: Path) -> Path:
    suffix = guess_suffix_from_url(url)
    target = workdir / f"source{suffix}"
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with target.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    return target
