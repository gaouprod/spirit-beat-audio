"""Analyse audio complète des morceaux (workflow analyze.yml de ce dépôt public).

Remplace le worker d'analyse hébergé sur Railway : même code (spirit_audio_worker,
copie conforme de workers/audio/spirit_audio_worker de SPIRIT-BEAT), lancé ici en
ligne de commande au lieu d'un serveur HTTP.

Entrée : TRACKS_FILE (JSON [{id, title, url}] écrit par fetch_tracks.py).
Sortie : chaque analyse repart À SON TOUR à SPIRIT-BEAT
(POST /api/pipeline/analysis, corps {"results": [{id, analysis}]} compressé en
gzip), dès qu'elle est prête : le premier morceau n'attend pas le dernier, et
chaque requête reste sous la limite de 4,5 Mo de Vercel. En cas d'échec, le
morceau est signalé ({id, error}) pour que SPIRIT-BEAT ne le laisse pas « en
cours ». Le journal public ne montre que des identifiants et des nombres.

Variables : TRACKS_FILE, CALLBACK (true/false), SPIRIT_BEAT_URL, PIPELINE_SECRET,
ANALYSIS_VERSION (facultative), RESULTS_DIR (facultative : garde une copie locale).
"""
import gzip
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spirit_audio_worker.config import load_config  # noqa: E402
from spirit_audio_worker.pipeline import analyze_track  # noqa: E402


def is_blob_url(url):
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme == "https" and parsed.hostname and parsed.hostname.endswith(".blob.vercel-storage.com")


def post_result(result):
    """Renvoie un résultat à SPIRIT-BEAT ; 3 essais. Renvoie l'issue annoncée par le serveur."""
    base = os.environ.get("SPIRIT_BEAT_URL", "https://spirit-beat.vercel.app").rstrip("/")
    body = gzip.compress(json.dumps({"results": [result]}, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    last_error = None
    for attempt in range(3):
        request = urllib.request.Request(
            f"{base}/api/pipeline/analysis",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {os.environ['PIPELINE_SECRET']}",
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                report = json.load(response).get("report") or [{}]
                return report[0].get("outcome", "?"), len(body)
        except urllib.error.HTTPError as error:
            last_error = f"HTTP {error.code}"
            if error.code < 500:
                break  # 4xx : inutile de réessayer
        except Exception as error:  # noqa: BLE001
            last_error = type(error).__name__
        time.sleep(10 * (attempt + 1))
    return f"retour refusé ({last_error})", len(body)


def warmup(config):
    """Comme le démarrage du serveur Railway (server.py) : télécharge les modèles Essentia
    et prépare TensorFlow AVANT le premier morceau, sinon le téléchargement entame
    son budget de temps d'analyse IA (ESSENTIA_RUNTIME_BUDGET_SEC) et il sort sans genre."""
    from spirit_audio_worker.essentia_pipeline import preload_essentia_runtime
    from spirit_audio_worker.model_store import try_ensure_model

    started = time.time()
    models = [
        config.maest_feature_model, config.effnet_feature_model, config.style_model,
        config.broad_genre_model, config.mood_model, config.danceability_model,
        config.engagement_model, config.approachability_model, config.voice_model,
    ]
    missing = 0
    for model in models:
        if model is not None and try_ensure_model(model, config.model_cache_dir)[0] is None:
            missing += 1
    report = preload_essentia_runtime(config)
    print(
        f"Modèles Essentia prêts en {round(time.time() - started, 1)} s"
        f" ({len(report.get('models') or [])} préchargé(s), {missing} indisponible(s))",
        flush=True,
    )


def main():
    tracks = json.loads(Path(os.environ["TRACKS_FILE"]).read_text(encoding="utf-8"))
    callback = os.environ.get("CALLBACK", "true") == "true"
    results_dir = Path(os.environ["RESULTS_DIR"]) if os.environ.get("RESULTS_DIR") else None
    if results_dir:
        results_dir.mkdir(parents=True, exist_ok=True)
    config = load_config()
    if tracks:
        warmup(config)
    version = os.environ.get("ANALYSIS_VERSION") or None
    saved = analyzed = 0

    for track in tracks:
        started = time.time()
        result = {"id": track["id"]}
        try:
            if not is_blob_url(track.get("url", "")):
                raise ValueError("adresse audio refusée (Vercel Blob uniquement)")
            analysis = analyze_track(
                {"trackId": track["id"], "title": track.get("title"), "fileUrl": track["url"], "analysisVersion": version},
                config,
            )
            result["analysis"] = analysis
            summary = (
                f"{analysis['tempo']['bpm']:.1f} BPM, {analysis['durationSec']:.0f} s, "
                f"genre {analysis['styles']['broadGenre'] or '-'}"
            )
        except Exception as error:  # un morceau en échec n'arrête pas les autres
            result["error"] = (type(error).__name__ + ": " + str(error))[:300]
            summary = f"échec ({result['error'][:80]})"
        elapsed = round(time.time() - started, 1)

        if results_dir:
            (results_dir / f"{track['id']}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        outcome = "non renvoyé"
        analyzed += "analysis" in result
        if callback:
            outcome, size = post_result(result)
            outcome = f"{outcome}, {round(size / 1024)} Ko"
        if outcome.startswith("saved"):
            saved += 1
        print(f"- {track['id']} : {summary} ({elapsed} s) → {outcome}", flush=True)

    # Échec du run seulement si aucun morceau n'a abouti (visible dans Actions).
    if not tracks:
        return 0
    return 0 if (saved if callback else analyzed) else 1


if __name__ == "__main__":
    sys.exit(main())
