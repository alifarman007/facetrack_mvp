"""v1 (name-keyed) -> v2 (UUID-keyed) store migration tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from facetrack.core.store import FaissStore

DIM = 32

PID_ALIF = "11111111-1111-4111-8111-111111111111"
PID_BEA = "22222222-2222-4222-8222-222222222222"


def unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


def make_v1_store_on_disk(data_dir: Path) -> None:
    """Build a store, then rewrite persons.json to the exact Phase 1 format:
    no person_id keys at all, meta version 1."""
    store = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    store.add_embedding(None, "Alif", unit_vector(1), source_photo="a1.jpg")
    store.add_embedding(None, "Alif", unit_vector(2), source_photo="a2.jpg")
    store.add_embedding(None, "Bea", unit_vector(3))
    store.save()

    payload = json.loads((data_dir / "persons.json").read_text(encoding="utf-8"))
    assert payload["meta"]["version"] == 1  # save() kept v1 (records lack person_id)
    for record in payload["embeddings"]:
        record.pop("person_id", None)  # Phase 1 records never had the key
    (data_dir / "persons.json").write_text(json.dumps(payload), encoding="utf-8")


def test_v1_store_loads_and_reports_pending(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    make_v1_store_on_disk(data_dir)

    store = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    store.load()
    assert store.pending_identity_migration() == ["Alif", "Bea"]

    # Recognition still works pre-migration via name snapshots.
    match = store.search(unit_vector(1))[0]
    assert match.person_id is None
    assert match.name == "Alif"
    assert match.matched


def test_migration_assigns_ids_and_is_idempotent(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    make_v1_store_on_disk(data_dir)

    store = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    store.load()
    mapping = {"Alif": PID_ALIF, "Bea": PID_BEA}
    assert store.assign_person_ids(mapping) == 3
    store.save()

    payload = json.loads((data_dir / "persons.json").read_text(encoding="utf-8"))
    assert payload["meta"]["version"] == 2
    assert {r["person_id"] for r in payload["embeddings"]} == {PID_ALIF, PID_BEA}

    # Reload: nothing pending, search now yields UUIDs, second run is a no-op.
    reloaded = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    reloaded.load()
    assert reloaded.pending_identity_migration() == []
    assert reloaded.assign_person_ids(mapping) == 0
    match = reloaded.search(unit_vector(1))[0]
    assert match.person_id == PID_ALIF
    assert match.name == "Alif"


def test_partial_migration_resumes(tmp_path: Path) -> None:
    """An interrupted migration (only some names mapped) stays at v1 and is
    re-detected on the next run."""
    data_dir = tmp_path / "data"
    make_v1_store_on_disk(data_dir)

    store = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    store.load()
    assert store.assign_person_ids({"Alif": PID_ALIF}) == 2  # Bea not mapped yet
    store.save()

    payload = json.loads((data_dir / "persons.json").read_text(encoding="utf-8"))
    assert payload["meta"]["version"] == 1  # still v1: one record lacks person_id

    resumed = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    resumed.load()
    assert resumed.pending_identity_migration() == ["Bea"]
    assert resumed.assign_person_ids({"Bea": PID_BEA}) == 1
    resumed.save()
    assert (
        json.loads((data_dir / "persons.json").read_text(encoding="utf-8"))["meta"]["version"]
        == 2
    )
