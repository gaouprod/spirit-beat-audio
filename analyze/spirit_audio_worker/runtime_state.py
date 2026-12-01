from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATE_FILE = Path(os.getenv("AUDIO_WORKER_STATE_FILE", "/tmp/spirit-audio-worker-state.json"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_runtime_state() -> dict[str, Any]:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_runtime_state(section: str, payload: dict[str, Any]) -> None:
    state = read_runtime_state()
    state[section] = {
        **payload,
        "updatedAt": _utc_now(),
    }
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=True), encoding="utf-8")


def mark_analyze_stage(stage: str, *, status: str = "processing", message: str | None = None, extra: dict[str, Any] | None = None) -> None:
    payload = {
        "status": status,
        "stage": stage,
        "message": message,
    }
    if extra:
        payload["extra"] = extra
    write_runtime_state("analyze", payload)


def mark_warmup_stage(stage: str, *, status: str = "processing", message: str | None = None, extra: dict[str, Any] | None = None) -> None:
    payload = {
        "status": status,
        "stage": stage,
        "message": message,
    }
    if extra:
        payload["extra"] = extra
    write_runtime_state("warmup", payload)
