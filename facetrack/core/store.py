"""FAISS-backed embedding store with persistent person metadata.

Cosine similarity via ``IndexFlatIP`` wrapped in ``IndexIDMap``: embeddings
MUST be L2-normalized by the caller, then inner product == cosine similarity.
A person may own any number of embeddings. Because all vectors are normalized
and a person's score is the max over their embeddings, the global top-1 vector
is also the best person - so ``k=1`` suffices for identification. ``k > 1`` is
used only to report a best-vs-second-distinct-person margin for diagnostics.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

logger = logging.getLogger(__name__)

INDEX_FILE = "index.faiss"
PERSONS_FILE = "persons.json"
CROPS_DIR = "crops"
# v1: records keyed by name only. v2: records carry person_id (UUID string,
# the identity key in PostgreSQL); "person" remains as a display-name
# snapshot so recognition keeps working without a database.
SCHEMA_VERSION = 2


class StoreError(RuntimeError):
    """Base error for FaissStore failures."""


class ModelMismatchError(StoreError):
    """The stored index was built with a different recognition model."""


@dataclass(frozen=True, slots=True)
class Match:
    """Best match for one query embedding.

    ``person_id`` is the UUID string identity (None for unmigrated v1
    records); ``name`` is the display-name snapshot stored at enrollment.
    ``margin`` (only when searched with ``k > 1``) is the similarity gap
    between the best identity and the closest *different* identity.
    """

    person_id: str | None
    name: str | None
    similarity: float
    margin: float | None = None

    @property
    def matched(self) -> bool:
        return self.person_id is not None or self.name is not None


_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def sanitize_name(name: str) -> str:
    """Make a person name safe to use as a directory name on Windows/Linux."""
    safe = re.sub(r"[^\w\-. ]", "_", name, flags=re.UNICODE).strip().rstrip(". ")
    if safe.split(".")[0].rstrip().upper() in _WINDOWS_RESERVED_NAMES:
        safe = "_" + safe
    return safe or "_"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a sibling temp file + os.replace (atomic on the same volume)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class FaissStore:
    """Embedding store persisting ``index.faiss`` + ``persons.json`` under ``data_dir``."""

    def __init__(self, data_dir: Path, recognition_model: str, embedding_dim: int = 512) -> None:
        self.data_dir = Path(data_dir)
        self.recognition_model = recognition_model
        self.embedding_dim = int(embedding_dim)
        self._index: faiss.Index | None = None
        self._records: dict[int, dict[str, Any]] = {}
        self._next_id = 0

    # ------------------------------------------------------------------ paths

    @property
    def index_path(self) -> Path:
        return self.data_dir / INDEX_FILE

    @property
    def persons_path(self) -> Path:
        return self.data_dir / PERSONS_FILE

    def crop_path(self, person: str, embedding_id: int) -> Path:
        """Relative path (under ``data_dir``) for an aligned enrollment crop."""
        return Path(CROPS_DIR) / sanitize_name(person) / f"{embedding_id}.png"

    # ------------------------------------------------------------ persistence

    @classmethod
    def open(cls, data_dir: Path) -> FaissStore:
        """Open an existing store with whatever model it was built with.

        For model-agnostic operations (``list``/``remove``) that must work
        even after the configured recognition model has changed. Returns an
        empty store if nothing is persisted yet.
        """
        persons_path = Path(data_dir) / PERSONS_FILE
        model, dim = "", 512
        if persons_path.exists():
            meta = json.loads(persons_path.read_text(encoding="utf-8")).get("meta", {})
            model = meta.get("recognition_model", "")
            dim = int(meta.get("embedding_dim", 512))
        store = cls(data_dir, recognition_model=model, embedding_dim=dim)
        store.load(verify_model=False)
        return store

    def load(self, verify_model: bool = True) -> bool:
        """Load index + metadata from disk. Returns ``True`` if data existed.

        Raises:
            ModelMismatchError: if ``verify_model`` and the stored index was
                built with a different recognition model or embedding size.
            StoreError: if the persisted files are inconsistent.
        """
        if not self.persons_path.exists():
            logger.info("No store at %s yet - starting empty", self.data_dir)
            self._index = self._new_index()
            return False

        payload = json.loads(self.persons_path.read_text(encoding="utf-8"))
        meta = payload.get("meta", {})
        stored_model = meta.get("recognition_model", "")
        stored_dim = int(meta.get("embedding_dim", 0))
        records = payload.get("embeddings", [])

        if not records:
            # Empty store: nothing was embedded with the stored model, so a
            # stale meta or index must not lock the user out (e.g. after
            # removing everyone to switch recognition_model). Keep the
            # configured model/dim and a fresh index; the next save()
            # rebinds the persisted meta to them.
            self._records = {}
            self._next_id = int(payload.get("next_id", 0))
            self._index = self._new_index()
            logger.info(
                "Store at %s is empty - using model '%s' (%d-d)",
                self.data_dir.resolve(),
                self.recognition_model,
                self.embedding_dim,
            )
            return True

        if verify_model and (
            stored_model != self.recognition_model or stored_dim != self.embedding_dim
        ):
            raise ModelMismatchError(
                f"The index at '{self.data_dir}' was built with recognition model "
                f"'{stored_model}' ({stored_dim}-d), but the current configuration "
                f"uses '{self.recognition_model}' ({self.embedding_dim}-d). "
                f"Either restore recognition_model: {stored_model} in config.yaml, "
                "or re-enroll everyone under the new model "
                "(facetrack remove + facetrack enroll)."
            )

        self.recognition_model = stored_model or self.recognition_model
        if stored_dim:
            self.embedding_dim = stored_dim
        self._records = {int(r["id"]): r for r in records}
        default_next = max(self._records, default=-1) + 1
        self._next_id = int(payload.get("next_id", default_next))

        if self.index_path.exists():
            # Round-trip through bytes: faiss's own file IO uses narrow C
            # fopen, which breaks on non-ASCII paths on Windows.
            try:
                self._index = faiss.deserialize_index(
                    np.frombuffer(self.index_path.read_bytes(), dtype=np.uint8)
                )
            except (OSError, RuntimeError) as exc:
                raise StoreError(f"Could not load '{self.index_path}': {exc}") from exc
            if self._index.d != self.embedding_dim:
                raise StoreError(
                    f"index.faiss dimension {self._index.d} does not match "
                    f"persons.json embedding_dim {self.embedding_dim}"
                )
        elif self._records:
            raise StoreError(
                f"'{self.persons_path}' has {len(self._records)} embeddings but "
                f"'{self.index_path}' is missing - the store is corrupt. "
                "Delete the data directory and re-enroll."
            )
        else:
            self._index = self._new_index()

        if self._index.ntotal != len(self._records):
            logger.warning(
                "Store inconsistency: index has %d vectors, metadata has %d records",
                self._index.ntotal,
                len(self._records),
            )
        logger.info(
            "Loaded %d embeddings (%d persons) from %s",
            len(self._records),
            len(self.list_persons()),
            self.data_dir,
        )
        return True

    def save(self) -> None:
        """Persist index + metadata atomically (temp file + rename).

        Nothing is saved automatically - call this. A crash mid-save must
        never truncate persons.json/index.faiss and brick the store.
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_index()
        _atomic_write_bytes(self.index_path, faiss.serialize_index(self._index).tobytes())
        # Version reflects content: stays 1 while any record lacks a
        # person_id, so an interrupted v1->v2 migration is re-detected.
        version = (
            1
            if any(r.get("person_id") is None for r in self._records.values())
            else SCHEMA_VERSION
        )
        payload = {
            "meta": {
                "version": version,
                "recognition_model": self.recognition_model,
                "embedding_dim": self.embedding_dim,
            },
            "next_id": self._next_id,
            "embeddings": [self._records[key] for key in sorted(self._records)],
        }
        _atomic_write_bytes(
            self.persons_path,
            json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
        )
        logger.info("Saved %d embeddings to %s", len(self._records), self.data_dir)

    # --------------------------------------------------------------- mutation

    def add_embedding(
        self,
        person_id: str | None,
        name: str,
        embedding: np.ndarray,
        **metadata: Any,
    ) -> int:
        """Add one L2-normalized embedding; returns its ID.

        ``person_id`` is the UUID string from the persons table (the identity
        key); ``name`` is stored as a display snapshot. ``person_id=None`` is
        only legitimate for tests simulating unmigrated v1 data.
        """
        vector = self._prepare(embedding)
        norm = float(np.linalg.norm(vector))
        if abs(norm - 1.0) > 1e-3:
            raise ValueError(
                f"Embedding must be L2-normalized before adding (norm={norm:.4f})"
            )
        self._ensure_index()
        embedding_id = self._next_id
        self._index.add_with_ids(vector, np.asarray([embedding_id], dtype=np.int64))
        self._records[embedding_id] = {
            "id": embedding_id,
            "person_id": person_id,
            "person": name,
            "enrolled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **metadata,
        }
        self._next_id += 1
        return embedding_id

    def update_record(self, embedding_id: int, **metadata: Any) -> None:
        """Attach/overwrite metadata fields on an existing embedding record."""
        self._records[embedding_id].update(metadata)

    def crop_paths_for(self, person_id: str) -> list[Path]:
        """Absolute crop paths for an identity.

        Collect these BEFORE :meth:`remove_person_embeddings` with
        ``delete_crops=False`` to defer file deletion until after the caller's
        DB transaction commits and the store is saved.
        """
        return [
            self.data_dir / record["crop_path"]
            for record in self._records.values()
            if record.get("person_id") == person_id and record.get("crop_path")
        ]

    def remove_person_embeddings(self, person_id: str, *, delete_crops: bool = True) -> int:
        """Remove all embeddings for an identity; returns count.

        ``delete_crops=False`` skips crop-file deletion (the caller collected
        :meth:`crop_paths_for` and will call :meth:`delete_crop_files` once
        its surrounding transaction is durable).
        """
        ids = [
            eid
            for eid, record in self._records.items()
            if record.get("person_id") == person_id
        ]
        if not ids:
            return 0
        crop_paths = [
            self.data_dir / self._records[eid]["crop_path"]
            for eid in ids
            if self._records[eid].get("crop_path")
        ]
        self._ensure_index()
        self._index.remove_ids(np.asarray(ids, dtype=np.int64))
        for embedding_id in ids:
            del self._records[embedding_id]
        if delete_crops:
            self.delete_crop_files(crop_paths)
        logger.info("Removed %d embeddings for person_id %s", len(ids), person_id)
        return len(ids)

    def delete_crop_files(self, paths: list[Path]) -> None:
        """Best-effort deletion of crop files, then of their now-empty dirs."""
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(
                    "Could not delete crop %s (in use by another process?): %s "
                    "- it is now orphaned and can be deleted manually",
                    path,
                    exc,
                )
        for crop_dir in {path.parent for path in paths}:
            try:
                if crop_dir.is_dir() and not any(crop_dir.iterdir()):
                    crop_dir.rmdir()
            except OSError as exc:
                logger.warning("Could not remove crop directory %s: %s", crop_dir, exc)

    # ---------------------------------------------------- v1 -> v2 migration

    def pending_identity_migration(self) -> list[str]:
        """Distinct display names of records still missing a person_id (v1 data)."""
        return sorted(
            {
                record["person"]
                for record in self._records.values()
                if record.get("person_id") is None and record.get("person")
            }
        )

    def assign_person_ids(self, name_to_person_id: dict[str, str]) -> int:
        """Stamp person_id onto v1 records by their name snapshot.

        Returns the number of records migrated; the caller persists with
        :meth:`save`. Idempotent: already-migrated records are untouched.
        """
        migrated = 0
        for record in self._records.values():
            if record.get("person_id") is None:
                person_id = name_to_person_id.get(record.get("person", ""))
                if person_id is not None:
                    record["person_id"] = person_id
                    migrated += 1
        return migrated

    def remove_embedding(self, embedding_id: int) -> None:
        """Remove a single embedding from index and metadata (enrollment rollback)."""
        self._ensure_index()
        self._index.remove_ids(np.asarray([embedding_id], dtype=np.int64))
        self._records.pop(embedding_id, None)

    # ----------------------------------------------------------------- query

    def list_persons(self) -> dict[str, list[dict[str, Any]]]:
        """Person name -> their embedding records, in enrollment order."""
        persons: dict[str, list[dict[str, Any]]] = {}
        for key in sorted(self._records):
            record = self._records[key]
            persons.setdefault(record["person"], []).append(record)
        return persons

    @property
    def num_embeddings(self) -> int:
        return len(self._records)

    def search(self, embeddings: np.ndarray, k: int = 1) -> list[Match]:
        """Batched best-person lookup: ONE FAISS call for all query rows.

        Args:
            embeddings: (N, dim) or (dim,) L2-normalized query vectors.
            k: neighbours to fetch per query. ``1`` is sufficient for
                identification; larger values only populate ``Match.margin``.

        Returns:
            One ``Match`` per query row; ``Match(None, 0.0)`` rows when the
            store is empty. Thresholding is the caller's job.
        """
        queries = self._prepare(embeddings)
        if self._index is None or self._index.ntotal == 0:
            return [Match(None, None, 0.0)] * len(queries)

        k_effective = max(1, min(k, self._index.ntotal))
        similarities, ids = self._index.search(queries, k_effective)

        results: list[Match] = []
        for row_sims, row_ids in zip(similarities, ids):
            best = self._records.get(int(row_ids[0])) if row_ids[0] != -1 else None
            if best is None:
                results.append(Match(None, None, 0.0))
                continue
            best_key = self._identity_key(best)
            best_similarity = float(row_sims[0])
            margin = None
            for sim, eid in zip(row_sims[1:], row_ids[1:]):
                if eid == -1:
                    break
                record = self._records.get(int(eid))
                if record is not None and self._identity_key(record) != best_key:
                    margin = best_similarity - float(sim)
                    break
            results.append(
                Match(best.get("person_id"), best.get("person"), best_similarity, margin)
            )
        return results

    @staticmethod
    def _identity_key(record: dict[str, Any]) -> str:
        """Identity for margin/grouping: person_id when present, else the name."""
        return record.get("person_id") or f"name:{record.get('person', '')}"

    def newest_crop_path(self, person_id: str) -> Path | None:
        """Relative path of the most recent crop for an identity (thumbnails)."""
        best_id = -1
        best: str | None = None
        for record in self._records.values():
            if record.get("person_id") == person_id and record.get("crop_path"):
                if record["id"] > best_id:
                    best_id = record["id"]
                    best = record["crop_path"]
        return Path(best) if best else None

    def count_by_person_id(self) -> dict[str, int]:
        """Embedding counts keyed by person_id (v1 records excluded)."""
        counts: dict[str, int] = {}
        for record in self._records.values():
            person_id = record.get("person_id")
            if person_id:
                counts[person_id] = counts.get(person_id, 0) + 1
        return counts

    # -------------------------------------------------------------- internals

    def _new_index(self) -> faiss.Index:
        return faiss.IndexIDMap(faiss.IndexFlatIP(self.embedding_dim))

    def _ensure_index(self) -> None:
        if self._index is None:
            self._index = self._new_index()

    def _prepare(self, embeddings: np.ndarray) -> np.ndarray:
        array = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))
        if array.ndim == 1:
            array = array[np.newaxis, :]
        if array.ndim != 2 or array.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embeddings of shape (N, {self.embedding_dim}), got {array.shape}"
            )
        return array
