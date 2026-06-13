"""FaceTrack persistence layer (PostgreSQL via SQLAlchemy 2.0 + Alembic).

PostgreSQL is the source of truth for IDENTITY (persons, gates, cameras) and
EVENTS. FAISS (``facetrack.core.store``) remains the source of truth for
EMBEDDINGS only. ``facetrack.core`` must stay importable without this package.
"""
