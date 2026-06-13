"""The v1 -> v2 store identity migration, shared by CLI and web.

Every code path that produces person_ids (enroll, list, remove, run, serve,
web enrollment) MUST call this after opening the store - see CLAUDE.md.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session, sessionmaker

from facetrack.db.repo import upsert_person

logger = logging.getLogger(__name__)


def ensure_store_identity(store, session_factory: sessionmaker[Session]) -> int:
    """Stamp person UUIDs onto legacy name-keyed records. Idempotent.

    ``store`` is a FaissStore or LockedStore (same migration surface).
    Returns the number of migrated embeddings (0 = nothing pending).
    Raises AmbiguousPersonError when duplicate active names block mapping.
    """
    pending = store.pending_identity_migration()
    if not pending:
        return 0
    logger.info("Migrating %d legacy identit(ies) to the database", len(pending))
    mapping: dict[str, str] = {}
    with session_factory() as session:
        for name in pending:
            person, _created = upsert_person(session, name)
            mapping[name] = str(person.id)
        session.commit()
    migrated = store.assign_person_ids(mapping)
    store.save()
    logger.info("Migrated %d embedding(s) to UUID identities (store schema v2)", migrated)
    return migrated
