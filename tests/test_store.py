"""Tests for FaissStore (schema v2) - fake embeddings, no model downloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from facetrack.core.store import (
    FaissStore,
    ModelMismatchError,
    StoreError,
    sanitize_name,
)

DIM = 32  # store is dimension-agnostic; small = fast tests

PID_ALIF = "11111111-1111-4111-8111-111111111111"
PID_BEA = "22222222-2222-4222-8222-222222222222"
PID_CARA = "33333333-3333-4333-8333-333333333333"


def unit_vector(seed: int, dim: int = DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dim).astype(np.float32)
    return vector / np.linalg.norm(vector)


@pytest.fixture()
def store(tmp_path: Path) -> FaissStore:
    return FaissStore(tmp_path / "data", recognition_model="arcface_resnet", embedding_dim=DIM)


def test_empty_store_search_returns_no_match(store: FaissStore) -> None:
    matches = store.search(unit_vector(0))
    assert len(matches) == 1
    assert not matches[0].matched
    assert matches[0].person_id is None
    assert matches[0].name is None
    assert matches[0].similarity == 0.0


def test_add_and_search_finds_best_identity(store: FaissStore) -> None:
    store.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    store.add_embedding(PID_BEA, "Bea", unit_vector(2))

    match = store.search(unit_vector(1))[0]
    assert match.person_id == PID_ALIF
    assert match.name == "Alif"
    assert match.similarity == pytest.approx(1.0, abs=1e-5)


def test_multiple_embeddings_per_person_max_similarity(store: FaissStore) -> None:
    first, second = unit_vector(10), unit_vector(11)
    store.add_embedding(PID_ALIF, "Alif", first)
    store.add_embedding(PID_ALIF, "Alif", second)
    store.add_embedding(PID_BEA, "Bea", unit_vector(12))

    # Query identical to Alif's *second* embedding: per-person max picks it up.
    match = store.search(second)[0]
    assert match.person_id == PID_ALIF
    assert match.similarity == pytest.approx(1.0, abs=1e-5)


def test_batched_search_keeps_row_order(store: FaissStore) -> None:
    store.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    store.add_embedding(PID_BEA, "Bea", unit_vector(2))

    queries = np.stack([unit_vector(2), unit_vector(1)])
    matches = store.search(queries)
    assert [m.name for m in matches] == ["Bea", "Alif"]


def test_margin_diagnostics_with_k_greater_than_one(store: FaissStore) -> None:
    store.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    store.add_embedding(PID_BEA, "Bea", unit_vector(2))

    match = store.search(unit_vector(1), k=2)[0]
    assert match.person_id == PID_ALIF
    assert match.margin is not None
    assert match.margin > 0.0


def test_margin_skips_same_identity(store: FaissStore) -> None:
    # Two embeddings of the same identity then a different one: margin must be
    # computed against the different identity, not Alif's own second vector.
    base = unit_vector(1)
    near = base + 0.05 * unit_vector(9)
    near = (near / np.linalg.norm(near)).astype(np.float32)
    store.add_embedding(PID_ALIF, "Alif", base)
    store.add_embedding(PID_ALIF, "Alif", near)
    store.add_embedding(PID_BEA, "Bea", unit_vector(2))

    match = store.search(base, k=3)[0]
    assert match.person_id == PID_ALIF
    sim_to_bea = float(np.dot(base, unit_vector(2)))
    assert match.margin == pytest.approx(match.similarity - sim_to_bea, abs=1e-5)


def test_unnormalized_embedding_rejected(store: FaissStore) -> None:
    with pytest.raises(ValueError, match="L2-normalized"):
        store.add_embedding(PID_ALIF, "Alif", unit_vector(1) * 3.0)


def test_wrong_dimension_rejected(store: FaissStore) -> None:
    with pytest.raises(ValueError, match="shape"):
        store.search(unit_vector(1, dim=DIM + 1))


def test_remove_person_embeddings_deletes_embeddings_and_crops(store: FaissStore) -> None:
    vector = unit_vector(1)
    embedding_id = store.add_embedding(PID_ALIF, "Alif", vector)
    crop_rel = store.crop_path("Alif", embedding_id)
    crop_abs = store.data_dir / crop_rel
    crop_abs.parent.mkdir(parents=True, exist_ok=True)
    crop_abs.write_bytes(b"fake png")
    store.update_record(embedding_id, crop_path=crop_rel.as_posix())

    assert store.remove_person_embeddings(PID_ALIF) == 1
    assert not crop_abs.exists()
    assert not crop_abs.parent.exists()  # empty crop dir cleaned up
    assert store.search(vector)[0].person_id is None
    assert store.remove_person_embeddings(PID_ALIF) == 0  # already gone


def test_deferred_crop_deletion(store: FaissStore) -> None:
    """delete_crops=False defers file deletion until delete_crop_files()."""
    embedding_id = store.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    crop_rel = store.crop_path("Alif", embedding_id)
    crop_abs = store.data_dir / crop_rel
    crop_abs.parent.mkdir(parents=True, exist_ok=True)
    crop_abs.write_bytes(b"fake png")
    store.update_record(embedding_id, crop_path=crop_rel.as_posix())

    paths = store.crop_paths_for(PID_ALIF)
    assert paths == [crop_abs]
    assert store.remove_person_embeddings(PID_ALIF, delete_crops=False) == 1
    assert crop_abs.exists()  # file untouched until the caller's commit lands

    store.delete_crop_files(paths)
    assert not crop_abs.exists()
    assert not crop_abs.parent.exists()  # empty dir cleaned up


def test_save_is_atomic_no_temp_leftovers(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    store = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    store.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    store.save()
    store.save()  # second save replaces existing files atomically

    leftovers = list(data_dir.glob("*.tmp"))
    assert leftovers == []
    reopened = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    assert reopened.load() is True
    assert reopened.search(unit_vector(1))[0].person_id == PID_ALIF


def test_remove_embedding_rollback(store: FaissStore) -> None:
    vector = unit_vector(1)
    embedding_id = store.add_embedding(PID_ALIF, "Alif", vector)
    store.remove_embedding(embedding_id)

    assert store.num_embeddings == 0
    assert store.search(vector)[0].person_id is None


def test_count_by_person_id(store: FaissStore) -> None:
    store.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    store.add_embedding(PID_ALIF, "Alif", unit_vector(2))
    store.add_embedding(PID_BEA, "Bea", unit_vector(3))
    store.add_embedding(None, "Legacy", unit_vector(4))  # v1-style record

    counts = store.count_by_person_id()
    assert counts == {PID_ALIF: 2, PID_BEA: 1}


def test_persistence_roundtrip(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    original = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    original.add_embedding(PID_ALIF, "Alif", unit_vector(1), source_photo="p1.jpg")
    original.add_embedding(PID_BEA, "Bea", unit_vector(2))
    original.save()

    reopened = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    assert reopened.load() is True
    assert reopened.num_embeddings == 2
    match = reopened.search(unit_vector(1))[0]
    assert match.person_id == PID_ALIF
    assert match.name == "Alif"
    assert reopened.list_persons()["Alif"][0]["source_photo"] == "p1.jpg"

    # New embeddings after reload must not reuse IDs.
    new_id = reopened.add_embedding(PID_CARA, "Cara", unit_vector(3))
    assert new_id == 2


def test_model_mismatch_raises_clear_error(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    original = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    original.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    original.save()

    swapped = FaissStore(data_dir, recognition_model="adaface_ir101", embedding_dim=DIM)
    with pytest.raises(ModelMismatchError, match="arcface_resnet"):
        swapped.load()


def test_model_swap_allowed_once_store_is_emptied(tmp_path: Path) -> None:
    """Following the mismatch error's own advice (remove everyone) must work."""
    data_dir = tmp_path / "data"
    original = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    original.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    original.save()

    # `facetrack remove` path: open() adopts the OLD meta, then re-saves it.
    via_remove = FaissStore.open(data_dir)
    via_remove.remove_person_embeddings(PID_ALIF)
    via_remove.save()

    # `facetrack enroll` under the NEW model must not be locked out.
    swapped = FaissStore(data_dir, recognition_model="adaface_ir101", embedding_dim=64)
    assert swapped.load() is True
    assert swapped.recognition_model == "adaface_ir101"
    assert swapped.embedding_dim == 64
    new_id = swapped.add_embedding(PID_BEA, "Bea", unit_vector(2, dim=64))
    swapped.save()
    assert new_id >= 1  # next_id preserved: no crop-filename reuse

    reopened = FaissStore(data_dir, recognition_model="adaface_ir101", embedding_dim=64)
    assert reopened.load() is True  # meta was rebound to the new model


def test_open_ignores_model_mismatch_for_list_and_remove(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    original = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    original.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    original.save()

    # open() binds to the stored model - usable regardless of current config.
    store = FaissStore.open(data_dir)
    assert store.recognition_model == "arcface_resnet"
    assert list(store.list_persons()) == ["Alif"]
    assert store.remove_person_embeddings(PID_ALIF) == 1


def test_open_on_missing_store_is_empty(tmp_path: Path) -> None:
    store = FaissStore.open(tmp_path / "nothing-here")
    assert store.num_embeddings == 0
    assert store.list_persons() == {}


def test_missing_index_file_with_records_is_corrupt(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    original = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    original.add_embedding(PID_ALIF, "Alif", unit_vector(1))
    original.save()
    (data_dir / "index.faiss").unlink()

    fresh = FaissStore(data_dir, recognition_model="arcface_resnet", embedding_dim=DIM)
    with pytest.raises(StoreError, match="corrupt"):
        fresh.load()


def test_sanitize_name() -> None:
    assert sanitize_name("Alif") == "Alif"
    assert sanitize_name('A/B\\C:D*E?"<>|') == "A_B_C_D_E_____"
    assert sanitize_name("  spaced out  ") == "spaced out"
    assert sanitize_name("...") == "_"
    # No trailing space may survive (Windows strips it from the final path
    # component, splitting mkdir and file writes onto different directories).
    assert sanitize_name("name .") == "name"
    assert sanitize_name("J. R. .") == "J. R"
    # Windows reserved device names must be neutralized.
    assert sanitize_name("CON") == "_CON"
    assert sanitize_name("nul") == "_nul"
    assert sanitize_name("com1") == "_com1"
    assert sanitize_name("Connie") == "Connie"  # only exact device names
