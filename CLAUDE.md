# FaceTrack

Commercial facial-recognition attendance product built on the `uniface` library (v3.7.0, ONNX Runtime).
**Accuracy is the #1 priority**: SCRFD-10G detection + ArcFace ResNet-50 recognition, eDifFIQA quality
gating at enrollment, MiniFASNet anti-spoofing (Phase 3), FAISS for embedding search.

Built **phase by phase** — implement only the current phase, nothing ahead of it. Keep the core engine
clean and framework-free so a future SaaS platform can connect to it.

## Roadmap

- **Phase 1 (DONE)**: core recognition engine + Typer CLI. No web, no API, no Postgres.
- **Phase 2 (DONE)**: PostgreSQL via SQLAlchemy + Alembic (persons, cameras, gates,
  recognition_events). Attendance tables were deliberately MOVED to Phase 5 — their shape depends
  on the in/out pairing design, and Alembic makes adding them later trivial.
- **Phase 3 (DONE)**: camera service (`facetrack run`) — threaded multi-camera workers (webcam +
  RTSP/HTTP/file), ByteTrack tracking, MiniFASNet anti-spoofing, entry/exit direction in event
  meta, **tracker-based event debouncing (PRIMARY; the Phase 2 time-cooldown remains only as the
  secondary track-fragmentation guard)**. Detection-only mode for open areas.
- **Phase 4 (DONE)**: FastAPI backend + web dashboard + the camera service in one process
  (`facetrack serve`). Server-rendered Jinja2 + htmx, vendored assets (no Node/CDN), session auth,
  per-camera MJPEG live view.
- **Phase 5**: attendance calculation + reports (in/out pairing, work hours, exports) + the
  attendance tables migration.
- **Phase 6**: Windows/Linux packaging + SaaS sync interface.

## Environment

- Windows 11, Git Bash available. Code must run on Windows now and Linux later — use `pathlib`, no
  OS-specific assumptions.
- **Python 3.12.6 venv at `.venv`** — the system Python is 3.13 and does NOT have the project deps.
  Always invoke `.venv/Scripts/python.exe` (or activate the venv) when running anything.
- Installed: uniface 3.7.0, onnxruntime 1.26.0 (**CPU-only on this machine** — available providers are
  `CPUExecutionProvider` and `AzureExecutionProvider`, no CUDA), faiss-cpu, opencv-python 4.13, numpy 2.4.6.
- uniface model weights auto-download on first constructor call to `~/.uniface/models`
  (override: `UNIFACE_CACHE_DIR` env var). **This machine's bandwidth is slow (~100–180 kB/s observed)**;
  the ArcFace R50 model is ~166 MB, SCRFD-10G ~17 MB. Prefer prefetching:
  `python -c "from uniface import download_models; from uniface.constants import SCRFDWeights, ArcFaceWeights, EDifFIQAWeights; download_models([SCRFDWeights.SCRFD_10G_KPS, ArcFaceWeights.RESNET, EDifFIQAWeights.T])"`
- Note: uniface re-verifies the SHA-256 of each weight file on **every** constructor call — hashing the
  166 MB ArcFace file adds noticeable startup latency. Construct models once and reuse.

## Phase 1 layout

```
pyproject.toml            # console entry point `facetrack`, pip install -e .
config.yaml               # device, detection_model, recognition_model, similarity_threshold (0.40), min_quality, data_dir
requirements.txt          # pinned
facetrack/
  config.py               # pydantic-settings, loads config.yaml; device cpu|gpu -> ONNX providers
                          # (gpu requested but CUDA unavailable -> warn + fall back to cpu)
  cli.py                  # Typer: enroll / list / remove / recognize / webcam
  core/
    engine.py             # RecognitionEngine: frame -> [{bbox, name|"Unknown", similarity}], one batched FAISS search for all faces
    enrollment.py         # name + photos -> quality gate -> embeddings -> store; reject no-face / multi-face / low quality with clear messages
    quality.py            # eDifFIQA wrapper, configurable min threshold
    store.py              # FaissStore: IndexFlatIP + IndexIDMap, L2-normalized embeddings,
                          # multiple embeddings per person (match = max similarity),
                          # persists index + person metadata JSON under data/
tests/                    # pytest: store + config (no model downloads in tests)
README.md
```

## uniface 3.7.0 — VERIFIED API (read from installed source + live-tested 2026-06; do not guess beyond this, re-check `.venv/Lib/site-packages/uniface/` when in doubt)

### The non-negotiables

- **All images are BGR** (raw OpenCV frames) everywhere. Models that need RGB convert internally.
  Never pre-convert to RGB or pre-normalize pixels.
- **No `device="cpu"/"cuda"` parameter exists.** Every model constructor takes
  `providers: list[str] | None = None`. `None` → auto-detect (CoreML > CUDA > CPU). Force CPU with
  `providers=["CPUExecutionProvider"]`. ONNX session is created with `log_severity_level=3`, so a
  silent CUDA→CPU fallback is invisible — verify with `session.get_providers()[0]` after init.
- **Model identifiers are str-Enums in `uniface.constants`; enum NAME ≠ VALUE string**:
  - `SCRFDWeights.SCRFD_10G_KPS` = `"scrfd_10g"` (SCRFD's own default — has landmarks)
  - `ArcFaceWeights.RESNET` = `"arcface_resnet"` → w600k_r50.onnx (**the R50 model**; there is no
    "RESNET50"/"R50" spelling). **ArcFace's default is `MNET` — always pass `model_name=ArcFaceWeights.RESNET` explicitly.**
  - `EDifFIQAWeights.T/S/M/L` = `"ediffiqa_t"` etc. EDifFIQA calls `model_name.name` internally —
    **must pass the enum member, a bare string raises AttributeError**.

### Detection — `uniface.SCRFD`

```python
SCRFD(*, model_name=SCRFDWeights.SCRFD_10G_KPS, confidence_threshold=0.5,
      nms_threshold=0.4, input_size=(640, 640), providers=None)   # keyword-only args
```
- `detect(image_bgr) -> list[Face]` (`__call__` delegates to `detect`). Empty list if nothing found.
- `Face` (`uniface.types`, mutable `@dataclass(slots=True)` — no arbitrary attributes):
  `bbox` (4,) float32 **xyxy pixel coords in the original image, NOT clipped to frame bounds — clamp
  before cropping**; `confidence` float; `landmarks` (5,2) float32; `embedding/quality/track_id` None
  until filled. Properties `bbox_xyxy`, `bbox_xywh`.

### Recognition — `uniface.ArcFace`

```python
ArcFace(model_name=ArcFaceWeights.MNET, preprocessing=None, providers=None)  # pass RESNET!
```
- `get_normalized_embedding(image_bgr, landmarks) -> (512,) float32, L2-normalized` — this is the one
  to use (`__call__` is an alias). With `landmarks` given it aligns the full frame itself
  (`face_alignment` to 112×112); with `landmarks=None` it assumes an already-aligned 112×112 crop and
  silently produces garbage otherwise.
- `get_embedding()` returns RAW `(1, 512)` **un-normalized** — using it with an IP index breaks
  similarity math.

### Quality — `uniface.EDifFIQA`

```python
EDifFIQA(model_name=EDifFIQAWeights.T, providers=None)
```
- `predict(image_bgr, landmarks) -> QualityResult(score: float)` — full frame + (5,2) np.ndarray
  landmarks (it aligns internally). `score_aligned(crop)` for pre-aligned 112×112.
- Score is the raw model output (documented [0,1], higher = better, **not clamped in code**). No
  threshold constant exists in uniface — ours lives in config (`min_quality`). Calibration data point:
  eDifFIQA-T scored **0.7171** on `faces/Alif.jpg` on this machine.

### Why we do NOT use uniface's built-in `uniface.stores.FAISS`

It's an `IndexFlatIP` wrapper but: top-1 only (`k=1` hardcoded), **does not L2-normalize** (caller's
job), positional metadata list instead of stable IDs (no IndexIDMap), strict `>` threshold returning
`(None, score)` below it, never auto-loads/saves, not thread-safe. Phase 1 needs batched multi-face
search + multiple embeddings per person with max-similarity aggregation → we write our own
`FaissStore`. (uniface persists as `faiss_index.bin` + `metadata.json` if ever interoperating.)

### Useful helpers

- `uniface.compute_similarity(a, b)` → cosine similarity float.
- `uniface.face_alignment(image, landmarks, image_size=112)` → **tuple** `(aligned_crop, inverse_2x3)`
  — unpack it; passing the tuple to a recognizer is a classic mistake.
- `uniface.draw` has `draw_detections(image=..., faces=...)` (keyword-only; mutates in-place, returns
  None; silently skips faces below `vis_threshold=0.6`). We draw our own overlays for name labels.
- `uniface.Logger` is `logging.getLogger("uniface")` with NullHandler (silent); `uniface.enable_logging(level)`
  turns it on.
- `uniface.download_models([...enums])` — concurrent prefetch of weights.

### Phase 3 preview (verified, do not use in Phase 1)

- `uniface.MiniFASNet(model_name=MiniFASNetWeights.V2, scale=None, providers=None)`;
  `predict(image_bgr, bbox_xyxy) -> SpoofingResult(is_real, confidence)` — confidence is the winning
  class probability, NOT always P(real).
- `uniface.BYTETracker(track_thresh=0.5, track_buffer=30, match_thresh=0.8, low_thresh=0.1)`;
  `update((N,5) [x1,y1,x2,y2,score]) -> (M,5) [x1,y1,x2,y2,track_id]` (track_id is float — cast).
  Stateful, one instance per stream, one update per frame; global ID counter shared across instances.
- `uniface.FaceAnalyzer` composes detector+recognizer (detect → per-face embed → enrich) — good
  architectural template, but it swallows per-face embedding errors (embedding silently None) and
  defaults to SCRFD-500M + ArcFace-MNET, so we use our own engine.

### Thread-safety (matters from Phase 3 on)

SCRFD mutates an internal anchor cache during `detect`; FAISS index/metadata have no locking. Webcam
loop + enrollment on different threads ⇒ external locks required.

### Windows gotchas (empirically verified — apply to all future phases)

- `cv2.imread/imwrite` AND `faiss.write_index/read_index` use narrow C `fopen` → **crash on non-ASCII
  paths on Windows**. Route both through bytes: numpy `fromfile/tofile` for images
  (`facetrack/core/imgio.py`), `faiss.serialize_index`/`deserialize_index` + `Path.read/write_bytes`
  for indexes (`facetrack/core/store.py`).
- Piped/redirected stdout defaults to cp1252 → `typer.echo` of non-ASCII names raises
  UnicodeEncodeError. Fixed via `stream.reconfigure(encoding="utf-8", errors="backslashreplace")`
  in the CLI callback — repeat for any future entry points.
- OpenCV Hershey fonts are ASCII-only — non-ASCII overlay text renders as `?`. `cli.py:_draw_label`
  falls back to Pillow (Nirmala.ttc/Noto) for unicode names.
- Windows path traps in person-derived dirnames: trailing dots/spaces and reserved device names
  (CON/NUL/COM1…) — handled in `store.py:sanitize_name`.

## Phase 2 — database conventions (settled, follow these)

- **Split of truth**: PostgreSQL owns IDENTITY (persons/gates/cameras) + EVENTS; FAISS
  (`facetrack/core/store.py`) owns EMBEDDINGS. Nothing else moves to the DB.
  `facetrack.core` MUST stay importable without any DB dependency — DB-coupled code lives in
  `facetrack/db/` and `facetrack/events.py`; the engine gets identity via an injected
  `name_resolver` (UUID str → display name) with name-snapshot fallback.
- **Stack**: SQLAlchemy 2.0 sync typed DeclarativeBase, Alembic (migrations packaged at
  `facetrack/db/migrations`, driven programmatically by `alembic_runner.py` — no alembic.ini),
  psycopg v3 binary. URL form: `postgresql+psycopg://...`.
- **Schema rules**: ALL PKs UUIDv4 (`sa.Uuid`) — never auto-increment (SaaS sync needs global IDs).
  Timestamps `sa.DateTime(timezone=True)` in UTC, displayed local in the CLI. Portable types only
  (`sa.Uuid`, `sa.JSON`, VARCHAR+CHECK instead of native enums) so unit tests run on SQLite
  in-memory. Constraint naming convention lives on `Base.metadata` — keep hand-written migrations
  in sync with it (`op.f()`).
- **Identity semantics**: `persons.name` is NOT unique; `employee_code` is the unique business key
  (UNIQUE allows multiple NULLs on PG and SQLite). Upsert matches employee_code first, then active
  name; ambiguous bare names error and demand `--employee-code`. Remove = hard-delete only with
  zero recognition_events, else deactivate; embeddings + crops are deleted either way.
- **Store schema v2**: records carry `person_id` (UUID string) + `person` (display-name snapshot).
  v1 → v2 auto-migration runs on first DB-enabled command (`_ensure_store_identity` in cli.py),
  idempotent; `persons.json` meta.version stays 1 until every record has a person_id (interrupted
  migrations resume).
- **Secrets**: DATABASE_URL ONLY in `.env` (gitignored; `.env.example` committed). config.yaml is
  secret-free. `scripts/init_db.sql` (gitignored, regenerable) bootstraps role+database — the user
  runs it themselves with psql; NEVER ask for or store the postgres superuser password.
- **Event cooldown is TEMPORARY**: `facetrack/events.py` time-based per-person cooldown
  (`event_cooldown_seconds`) is a Phase 2 stand-in. Phase 3 replaces it with tracker-based
  debouncing. Unknown faces share one cooldown key per camera, `person_id` NULL.
  Invariant to preserve in Phase 3: **a failed DB write must not consume the debounce window**
  (restore the stamp, back off ~3s, retry) — otherwise one transient outage at the moment someone
  passes the camera silently loses their attendance event.
- **Any DB-backed command that produces person_ids must run `_ensure_store_identity` first**
  (cli.py) — `webcam --log-events` initially didn't, and every known face logged as an Unknown
  event with NULL person_id. New DB-backed commands must call it after opening the store.
- **DB-required vs DB-free commands**: enroll/remove/gate/camera/events/`webcam --log-events`
  require DATABASE_URL; recognize and plain webcam work DB-free (snapshots); list falls back with
  a note.
- **After writing/altering any migration**: run `.venv/Scripts/python.exe scripts/check_migration_drift.py`
  — two checks: (1) scratch-SQLite inspector diff of columns/indexes/constraints INCLUDING names
  (op.f() convention names break later migrations if violated), (2) offline PostgreSQL DDL diff
  (alembic `--sql` mode vs compiled models) because SQLite renders TIMESTAMPTZ and TIMESTAMP
  identically — drift class (2) is invisible to check (1). Hand-written migrations drift silently
  without this gate.
- **SQLite returns naive datetimes** for `DateTime(timezone=True)` (stored UTC); PG returns aware.
  Any display/comparison code must handle both — see the `tzinfo is None` guard in `cli.py:events`.
- Local PG: service `postgresql-x64-16`, port 5432 (start: elevated `net start postgresql-x64-16`).

## Phase 3 — camera service conventions (settled, follow these)

- **Threading model** (`facetrack/service/`): one CaptureThread + one CameraWorker per camera
  (SCRFD mutates an anchor cache; BYTETracker is stateful per stream — NEVER share either). ONE
  ArcFace + MiniFASNet behind a single lock (`SharedModels`); FaissStore behind its own lock
  (`LockedStore`). ONE EventWriter thread owns ALL SQLAlchemy access via a queue — camera threads
  never touch sessions.
- **Track state machine** (`service/state.py`, pure logic): PENDING → CONFIRMED (N consistent
  matches ≥ threshold AND anti-spoof verdict real) | SPOOF | UNKNOWN (max_embed_attempts
  exhausted, throttled per camera). Exactly ONE event per track; direction meta from camera.role
  ("in"/"out", nothing for monitor). Tracks dying in PENDING emit nothing but log "died
  unresolved: 2/3 matches for X..." and count in the shutdown summary — the tuning signal for
  confirm_matches and camera placement.
- **Anti-spoof voting (accusation requires strong evidence — real faces were getting flagged
  under simple majority)**: ensemble = MiniFASNetV2 (crop scale 2.7) + V1SE (scale 4.0), softmax
  outputs SUMMED (the original Silent-Face recipe; each model applies its own scale inside
  `preprocess`, raw logits via `model.session.run` — `predict()` doesn't expose probabilities).
  A FAKE check only becomes a vote at confidence ≥ `min_fake_confidence` (0.75), else it ABSTAINS;
  REAL votes are ungated. `votes_required` (3) gated fakes → SPOOF (keeps leading candidate's
  person_id = "who was spoofed"); 3 reals → real verdict; `max_checks` (10) without a verdict →
  treated REAL + logged "spoof-inconclusive" with the full vote trail + counted per camera in the
  shutdown summary — that's the tuning data for min_fake_confidence. `antispoof.enabled=false`
  short-circuits the verdict to real at track creation — CONFIRMED must never wait for votes that
  cannot come. MiniFASNet confidence is the WINNING class probability (P(fake) for fake verdicts).
- **Cooldowns**: tracker debouncing is PRIMARY. `event_cooldown_seconds` survives only as the
  writer's SECONDARY guard against track fragmentation, keyed (camera, person, is_spoof) — a
  SPOOF alert must never suppress/be suppressed by a genuine CONFIRMED. `unknown_event_cooldown`
  throttles Unknown/presence events per camera in the worker. Both keep the Phase 2 invariant:
  stamps only after a successful commit; bounded retries; everything unflushed at shutdown is
  COUNTED as dropped (the summary must never claim zero loss falsely).
- **Capture** (`service/capture.py`): latest-frame-only (stale frames dropped — RTSP buffering
  otherwise grows latency unboundedly). Exponential reconnect backoff with the exponent CLAMPED
  (2**attempt overflows float at attempt 1024 ≈ 17h of downtime — learned the hard way); the
  attempt counter resets only after a FRAME ARRIVES, not on open() success (opens-but-never-
  delivers sources must keep escalating). Health: CONNECTING/UP/DOWN/RECONNECTING/ENDED(file
  EOF)/FAILED(thread crash) — workers exit on `finished` (ENDED|FAILED), never poll a dead
  capture. Network sources get 10s ffmpeg open/read timeouts (`CAP_PROP_OPEN/READ_TIMEOUT_MSEC`).
- **BYTETracker facts that shaped the code**: new tracks only emit from their SECOND matched
  frame (single-frame flickers produce nothing — intended); track ids are floats (cast to int)
  from a GLOBAL counter shared across all tracker instances (ids are unique across cameras, never
  reused); `update()` returns no detection-index mapping — workers IoU-associate (≥ 0.3) tracker
  boxes back to detections for landmarks.
- **Embedding selection**: face height ≥ min_face_height_px AND ≥ 0.9 × the track's largest seen
  face; embedding stops once identity is decided. Note: max_face_height never decays — someone
  who approached close then stepped back may starve re-embeds; the unresolved-track logs reveal
  if this needs tuning. EDifFIQA stays enrollment-only (deliberate; revisit only on blur-miss data).
- **detect_only cameras** skip recognition/anti-spoof entirely; one presence event per track
  (person_id NULL, meta `{"detect_only": true}`), camera-throttled.
- **Migration drift gate**: the PG-DDL check parses a small ALTER vocabulary (ADD COLUMN /
  ADD CONSTRAINT / DROP CONSTRAINT / DROP COLUMN) and FAILS LOUDLY on anything else — extend
  `_apply_alter` when a migration needs new forms; don't let it under-compare silently.
- `facetrack webcam` is legacy (single-camera quick demo with the old time-cooldown path);
  `facetrack run` is the product.

## Phase 4 — web layer conventions (settled, follow these)

- **One process**: `facetrack serve` runs uvicorn (main thread) + the Phase 3 camera service in
  background threads. Ctrl+C stops uvicorn AND runs the Phase 3 shutdown path (worker joins +
  writer flush + summary) via the FastAPI lifespan. `facetrack run` still exists for headless.
- **THE ONE-KITCHEN RULE (invariant)**: every mutation reachable from a page MUST exist on
  `/api/v1` — pages (`web/pages.py`) and API (`web/api.py`) are thin wrappers over the SAME
  `web/services.py` functions. ZERO business logic in route handlers (no store access, no
  validation, no locking beyond translating HTTP↔service calls). The dashboard is just one API
  client; a future SaaS uses the identical surface. Adversarial review must check page/API parity.
- **In-process model sharing**: ONE `SharedModels` + `LockedStore` per process via
  `InferenceRegistry` (lazy, thread-safe). Camera workers AND web enrollment share them under the
  same locks — a browser-enrolled person is recognizable by the running service immediately.
  `registry.maintenance_store()` opens a model-free store for list/delete/thumbnail ops.
  `ServiceManager` (start/stop/restart/status) builds a FRESH `ServiceRunner` per start (trackers
  and threads are single-use); a naturally-dead runner is `shutdown()` before replacement (else the
  EventWriter leaks and the summary is skipped); model load happens OUTSIDE the manager lock so
  status/stop stay responsive during a multi-minute first load.
- **Auth**: single-admin sessions. argon2 (passlib) hashing; itsdangerous-signed cookie that is
  HttpOnly + SameSite=Lax and **bound to a fingerprint of the password hash** (changing the
  password invalidates every existing session). `SESSION_SECRET` auto-appended to `.env` on first
  serve. Per-IP failed-login backoff (≥5 → delayed responses, reset on success, TTL+cap eviction so
  the dict can't grow unbounded; failures logged with source IP). argon2 verify runs via
  `run_in_threadpool` (never block the event loop). EVERYTHING requires login except `/login`,
  `POST /api/v1/auth/login`, and `/static/*`; `/api/docs` + `/api/openapi.json` are auth-gated and
  use VENDORED swagger assets (favicon is a local data-URI — NO CDN anywhere). Default bind
  127.0.0.1; `--host 0.0.0.0` for LAN (plain HTTP — trusted LANs only; do NOT place behind a
  reverse proxy without trusted-proxy header parsing, or backoff keys on the proxy IP).
- **Asset vendoring**: pico.css, htmx, swagger-ui all under `facetrack/web/static/` and committed;
  no Node, no build step, no CDN — offices run offline/LAN-only.
- **Live view**: per-camera MJPEG (`multipart/x-mixed-replace`). `FrameHub` viewer refcounts —
  workers annotate ONLY when a camera has ≥1 viewer (`wants()`), zero idle cost. The streaming
  endpoint is an ASYNC generator that polls `FrameHub.latest` and offloads each JPEG encode via
  `anyio.to_thread.run_sync` (a sync generator would pin one threadpool worker for the whole
  stream and starve other sync endpoints); q70, ~8fps cap, encode only while connected. Camera
  lookup + `current_user` use SHORT-LIVED sessions (a generator-dependency session would pin a
  pooled DB connection for the stream's lifetime and exhaust the pool).
- **Thumbnails / crops**: served ONLY through the authenticated `/api/v1/persons/{id}/thumbnail`
  route with a `data_dir` containment check — `data/` is NEVER statically mounted.
- **Errors**: consistent `{"error": {"code", "message"}}` for `/api`; page routes render an HTML
  fragment (`partials/message.html`) on failure. `IntegrityError` → 409 (duplicate unique key),
  `RepoError` → 400, `AmbiguousPersonError`/`ServiceError` → 409. Pydantic schemas (`web/schemas.py`)
  are separate from ORM models.
- **Events**: `direction` filter via SQLAlchemy JSON-path (portable PG/SQLite); CSV export pins a
  `captured_at` ceiling at export start so OFFSET pagination over the DESC set is stable while rows
  arrive. `--today`/date filters convert local→UTC (end-of-day inclusive).
- **Uploads**: enrollment photos capped per-file (15 MB), per-request count (25), and aggregate
  (60 MB), read in chunks so an oversized payload is rejected before full residency.

## Engineering conventions

- Type hints everywhere; docstrings on public classes/functions.
- `logging` module only — **no `print` in library code** (CLI output via Typer/Rich is fine in `cli.py`).
- `pathlib.Path` for all paths (Windows now, Linux later).
- Graceful error handling: clear, actionable messages (especially enrollment rejections).
- Small focused modules; the core (`facetrack/core/`) must stay importable without CLI/web deps.
- Pinned dependencies in `requirements.txt`.
- Tests: pytest, must run without downloading models (mock/fake embeddings for store tests).

## Commands

```bash
.venv/Scripts/python.exe -m pytest          # run tests (SQLite in-memory; no live PG needed)
.venv/Scripts/pip.exe install -e .          # install package
# FACETRACK_TEST_DATABASE_URL=... pytest    # adds live-PG integration checks

facetrack db status | init | upgrade        # connectivity + Alembic wrappers
facetrack user create admin | user passwd admin   # dashboard/API login accounts
facetrack serve [--host 0.0.0.0] [--port 8000]    # web dashboard + REST API + camera service
facetrack run [--show] [--camera NAME ...]  # headless camera service (all enabled cameras)
facetrack camera test --name X [--show]     # 5s probe: open, latency, resolution, FPS
facetrack enroll --name "Alif" --photo p1.jpg [--employee-code E1] [--department Ops] [--yes]
facetrack list                              # DB-backed; shows employee codes
facetrack remove --name "Alif" [--employee-code E1]   # hard-delete or deactivate
facetrack recognize --image path.jpg
facetrack webcam [--camera 0]               # live window, ESC quits (DB-free)
facetrack webcam --log-events --camera "Laptop Cam"   # writes debounced events
facetrack gate add "Main Gate" | gate list | gate remove "Main Gate"
facetrack camera add --name X --source 0 --role entry --gate "Main Gate" [--detect-only] | camera list | camera remove --name X
facetrack events [--today] [--person NAME] [--camera NAME] [--limit 50]
```
