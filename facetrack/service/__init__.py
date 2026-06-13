"""FaceTrack camera service: threaded multi-camera detect/track/recognize/anti-spoof.

Threading model (see CLAUDE.md Phase 3 conventions):
- one CaptureThread + one CameraWorker per camera (SCRFD + BYTETracker are
  per-camera: neither is thread-safe / both are stateful per stream);
- ONE shared ArcFace + MiniFASNet behind a single inference lock, FaissStore
  behind its own lock (``inference.SharedModels`` / ``LockedStore``);
- ONE EventWriter thread owns all SQLAlchemy access, fed by a queue.
"""
