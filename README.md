# spirit-beat-audio

Traitements audio lourds de SPIRIT-BEAT (transcription des paroles,
remastering), exécutés sur GitHub Actions. Ce dépôt est **public** pour que
les minutes Actions soient gratuites : il ne contient **que des scripts**, ni
musique, ni paroles, ni code de l'application.

## Ce qui est public, et ce qui ne l'est jamais

| Public (journaux, entrées) | Jamais public |
|---|---|
| identifiants de morceaux, compteurs, durées, réussite/échec | adresses des fichiers audio (masquées), paroles, audio remasterisé, rapports |

- Les workflows ne se lancent qu'à la main ou par SPIRIT-BEAT (`workflow_dispatch`,
  réservé aux personnes ayant les droits d'écriture) : jamais sur une PR,
  donc les secrets ne sont jamais exposés à un fork.
- Les adresses audio sont demandées à SPIRIT-BEAT (`GET /api/pipeline/tracks`)
  avec `PIPELINE_SECRET` et masquées dans le journal.
- Les paroles repartent directement à SPIRIT-BEAT (`POST /api/pipeline/lyrics`).
- Le remastering est publié dans la Release **privée** du dépôt SPIRIT-BEAT.

## Workflows

- `analyze.yml` — **analyse audio complète** de chaque morceau importé ou réanalysé
  (BPM, temps, énergie, sections, voix, genre et ambiance : librosa + Essentia),
  à la place de l'ancien worker hébergé sur Railway. Lancé par SPIRIT-BEAT
  (jusqu'à 10 morceaux par run) ; chaque analyse repart dès qu'elle est prête à
  `POST /api/pipeline/analysis` (gzip), acceptée seulement pour un morceau en cours
  d'analyse. Code : `analyze/spirit_audio_worker`, **copie conforme** de
  `workers/audio/spirit_audio_worker` de SPIRIT-BEAT (à recopier après toute
  modification là-bas). Les modèles Essentia sont gardés en cache Actions.
- `transcribe.yml` — lancé automatiquement par SPIRIT-BEAT après chaque analyse.
- `remaster.yml` — prototype de remastering propre à chaque morceau.
- `overlaps.yml` — repères **Overlap IN / Overlap OUT** de LiveRégie (premier kick,
  temps qui suit le dernier groove), lancé par SPIRIT-BEAT après l'analyse de chaque
  morceau qui n'en a pas ; résultat renvoyé à `POST /api/pipeline/overlaps`, qui
  n'écrase jamais un repère déjà réglé. Méthode et banc de mesure : `overlaps/detect.py`.
- `beatgrid.yml` — **grille rythmique** des morceaux (temps et premiers temps de mesure
  détectés par beat_this, début et fin du son, profil d'énergie des débuts et fins),
  pour les enchaînements calés sur le temps des séances 40fit. Lancé par SPIRIT-BEAT
  après l'analyse de chaque morceau sans grille beat_this (musique et morceaux réservés
  aux séances) ; résultat renvoyé à `POST /api/pipeline/beatgrid`, qui ne remplace jamais
  une grille d'un moteur plus précis. Calcul identique au worker d'analyse de SPIRIT-BEAT
  (`beatgrid/worker_grid.py`, copie conforme de `workers/audio/spirit_audio_worker/beat_grid.py`).
  Rattrapage : Actions → Grille rythmique → Run workflow, avec les identifiants.

## Réglages (Settings → Secrets and variables → Actions)

- Secret `PIPELINE_SECRET` : même valeur que la variable `PIPELINE_SECRET` de SPIRIT-BEAT sur Vercel.
- Secret `RELEASE_TOKEN` : jeton GitHub à droit « Contents : écriture » sur `gaouprod/SPIRIT-BEAT` seulement (remastering).
- Variable `SPIRIT_BEAT_URL` (facultative, défaut `https://spirit-beat.vercel.app`).
