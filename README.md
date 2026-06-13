# FaceTrack

Facial-recognition attendance system. Phase 1: core recognition engine + CLI.

- **Detection**: SCRFD-10G (uniface / ONNX Runtime)
- **Recognition**: ArcFace ResNet-50, 512-d embeddings (`w600k_r50`)
- **Quality gate**: eDifFIQA(T) at enrollment
- **Search**: FAISS inner-product index over L2-normalized embeddings (cosine similarity)

## Setup

```bash
# inside the project venv (Python 3.12)
pip install -e .
```

This installs the `facetrack` console command. Dependencies are pinned in
[requirements.txt](requirements.txt).

### First run downloads models

uniface downloads model weights automatically on first use into `~/.uniface/models`
(override with the `UNIFACE_CACHE_DIR` environment variable):

| Model | File | Size |
|---|---|---|
| SCRFD-10G | `scrfd_10g.onnx` | ~17 MB |
| ArcFace ResNet-50 | `arcface_resnet.onnx` | ~166 MB |
| eDifFIQA(T) | `ediffiqa_t.onnx` | ~7 MB |

On a slow connection the ArcFace download can take a while. To prefetch everything
up front:

```bash
python -c "from uniface import download_models; from uniface.constants import SCRFDWeights, ArcFaceWeights, EDifFIQAWeights; download_models([SCRFDWeights.SCRFD_10G_KPS, ArcFaceWeights.RESNET, EDifFIQAWeights.T])"
```

## Configuration — `config.yaml`

Loaded from the current working directory; every key can be overridden with a
`FACETRACK_`-prefixed environment variable (e.g. `FACETRACK_DEVICE=gpu`).

> **Run `facetrack` from the project directory** (or wherever your
> `config.yaml`/`data/` live): both are resolved relative to the current
> working directory, so running from elsewhere starts a fresh, empty store.
> For scripts/schedulers, set an absolute `FACETRACK_DATA_DIR`.

| Key | Default | Meaning |
|---|---|---|
| `device` | `cpu` | `cpu` or `gpu` (ONNX execution providers) |
| `detection_model` | `scrfd_10g` | uniface SCRFD weights identifier |
| `recognition_model` | `arcface_resnet` | uniface ArcFace weights identifier (ResNet-50) |
| `similarity_threshold` | `0.40` | min cosine similarity to assign a name |
| `min_quality` | `0.50` | eDifFIQA minimum quality for enrollment photos |
| `data_dir` | `data` | where the index, metadata, and crops are stored |
| `event_cooldown_seconds` | `30` | min seconds between logged events per person per camera |

`DATABASE_URL` is intentionally **not** a config.yaml key — it lives in `.env`.

### GPU note

`device: gpu` requires the CUDA execution provider, which the default
`onnxruntime` package does **not** include. Install GPU support with
`pip install uniface[gpu]` (or `pip install onnxruntime-gpu`). If GPU is
requested but CUDA is unavailable, FaceTrack logs a warning and runs on CPU.

## Database setup (Phase 2)

PostgreSQL stores identity (persons, gates, cameras) and recognition events;
FAISS keeps the embeddings. One-time setup with an existing PostgreSQL ≥ 13:

```powershell
# 1. Make sure the server is running (elevated PowerShell):
net start postgresql-x64-16

# 2. Create the app role + database (psql prompts for YOUR postgres password;
#    the script contains a generated app password and is gitignored - you can
#    delete it afterwards, .env keeps the credentials):
psql -U postgres -h localhost -p 5432 -f scripts/init_db.sql

# 3. Verify and create the schema:
facetrack db status
facetrack db init
```

The connection string lives in `.env` (gitignored — see [.env.example](.env.example));
`config.yaml` never contains secrets.

## Usage

```bash
# Enroll a person from photos (each photo: exactly one face, quality-gated)
facetrack enroll --name "Alif" --photo p1.jpg --photo p2.jpg
facetrack enroll --name "Alif" --folder photos/alif/ --employee-code E001 --department Ops

# Inspect / manage people
facetrack list                       # names, employee codes, embedding counts
facetrack remove --name "Alif"       # hard-delete (no events) or deactivate (has events)

# Gates and cameras
facetrack gate add "Main Gate"
facetrack camera add --name "Laptop Cam" --source 0 --role entry --gate "Main Gate"
facetrack gate list && facetrack camera list

# Recognize faces in an image
facetrack recognize --image group.jpg

# THE camera service: all enabled cameras, detect -> track -> recognize -> anti-spoof
facetrack run                        # headless; Ctrl+C stops and flushes events
facetrack run --show                 # + debug windows (track id + state per box; ESC stops)
facetrack run --camera "Laptop Cam"  # subset of cameras

# RTSP/webcam debugging: 5-second probe
facetrack camera test --name "Phone Cam" --show

# Legacy single-camera quick demo (prefer 'facetrack run')
facetrack webcam
facetrack webcam --log-events --camera "Laptop Cam"

# Web dashboard + REST API + camera service, all in one process (Phase 4)
facetrack user create admin          # one-time: create a login (prompts for password)
facetrack serve                      # http://127.0.0.1:8000 ; Ctrl+C flushes events
facetrack serve --host 0.0.0.0       # reachable on the LAN (plain HTTP; trusted networks only)

# Attendance raw material
facetrack events --today --limit 50  # filters: --person NAME, --camera NAME
```

The dashboard is a pure client of `/api/v1` (interactive docs at `/api/docs`):
service control + per-camera health, a People page with multi-photo browser
enrollment (same quality verdicts as the CLI), Cameras & Gates management with
a probe button, a live MJPEG grid, and an Events page with filters and CSV
export. Everything requires login; static assets are vendored (no CDN), so it
runs on offline/LAN-only networks.

Event logging uses a per-person cooldown (`event_cooldown_seconds`, default 30 s)
so a person standing in front of a camera produces one event per window, not
hundreds — a temporary mechanism until Phase 3's tracker-based debouncing.
Unknown faces produce at most one event per window per camera with a NULL
person. All timestamps are stored in UTC and displayed in local time.

Enrollment rejects photos with a clear reason — unreadable file, no face,
more than one face, or quality below `min_quality` (the actual score is shown,
e.g. `quality 0.31 is below the minimum 0.50`).

## Data layout

```
data/
  index.faiss         # FAISS inner-product index (IndexIDMap)
  persons.json        # embedding metadata + the recognition model it was built with
  crops/<name>/<id>.png  # 112x112 aligned crop behind each embedding
```

Two deliberate design points:

- **Model-compatibility guard** — `persons.json` records which recognition
  model and embedding size built the index. If the configured model doesn't
  match, FaceTrack refuses to search and tells you to either restore the
  config or re-enroll. Embeddings from different models are not comparable;
  silently mixing them would destroy accuracy.
- **Aligned crops** — every accepted embedding keeps its exact aligned source
  crop on disk, so a future model swap can re-embed everyone from the crops
  automatically instead of requiring new photos.

## Tests

```bash
python -m pytest
```

Tests cover the store and configuration and run entirely offline (no model
downloads).

## Roadmap

Phase 1 (this) → 2: PostgreSQL persistence → 3: multi-camera service with
tracking + anti-spoofing + gate logic → 4: FastAPI + web dashboard →
5: attendance reports → 6: packaging + SaaS sync. See [CLAUDE.md](CLAUDE.md).
