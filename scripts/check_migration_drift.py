"""Compare the Alembic-migrated schema against Base.metadata.create_all.

Two independent checks:
1. SQLite inspector diff - builds both schemas on scratch SQLite databases and
   diffs columns/indexes/constraints INCLUDING their names (later migrations
   reference convention names via op.f()).
2. Offline PostgreSQL DDL diff - SQLite renders DateTime and
   DateTime(timezone=True) identically, so TIMESTAMPTZ-vs-TIMESTAMP drift is
   invisible to check 1. This compiles both sides to PostgreSQL DDL without
   connecting to anything (alembic offline --sql mode vs CreateTable compile).

Run: .venv/Scripts/python.exe scripts/check_migration_drift.py
"""

from __future__ import annotations

import io
import re
import sys
import tempfile
from pathlib import Path

import sqlalchemy as sa


def schema_snapshot(url: str) -> dict:
    engine = sa.create_engine(url)
    inspector = sa.inspect(engine)
    snapshot: dict = {}
    for table in sorted(inspector.get_table_names()):
        if table == "alembic_version":
            continue
        columns = {
            c["name"]: (str(c["type"]), bool(c["nullable"]), c["default"])
            for c in inspector.get_columns(table)
        }
        # Names matter: later migrations reference indexes/constraints via
        # op.f() convention names - a non-convention name passing the gate
        # would break a future drop_index/drop_constraint mid-deploy.
        indexes = sorted(
            (i["name"], tuple(i["column_names"]), bool(i["unique"]))
            for i in inspector.get_indexes(table)
        )
        uniques = sorted(
            (u["name"], tuple(u["column_names"]))
            for u in inspector.get_unique_constraints(table)
        )
        fks = sorted(
            (
                fk["name"],
                tuple(fk["constrained_columns"]),
                fk["referred_table"],
                tuple(fk["referred_columns"]),
                tuple(sorted((fk.get("options") or {}).items())),
            )
            for fk in inspector.get_foreign_keys(table)
        )
        checks = sorted(
            (c["name"], " ".join(c["sqltext"].split()))
            for c in inspector.get_check_constraints(table)
        )
        pk_info = inspector.get_pk_constraint(table)
        pk = (pk_info["name"], tuple(pk_info["constrained_columns"]))
        snapshot[table] = {
            "columns": columns,
            "indexes": indexes,
            "uniques": uniques,
            "fks": fks,
            "checks": checks,
            "pk": pk,
        }
    engine.dispose()
    return snapshot


def _normalize_statement(statement: str) -> str:
    return " ".join(statement.split()).rstrip(";").strip()


def _split_top_level_commas(body: str) -> list[str]:
    """Split a CREATE TABLE body on commas outside parentheses (CHECKs have commas)."""
    parts, depth, current = [], 0, []
    for char in body:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current).strip())
    return parts


def _table_clauses(create_table_sql: str) -> tuple[str, frozenset[str]]:
    """(table_name, normalized set of column/constraint clauses)."""
    normalized = _normalize_statement(create_table_sql)
    match = re.match(r"CREATE TABLE (\S+) \((.*)\)$", normalized, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"unparseable CREATE TABLE: {normalized[:120]}")
    name, body = match.group(1), match.group(2)
    return name, frozenset(_split_top_level_commas(body))


def pg_ddl_from_models() -> tuple[dict[str, frozenset[str]], frozenset[str]]:
    """PostgreSQL DDL compiled straight from the models (no connection)."""
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateIndex, CreateTable

    from facetrack.db.models import Base

    dialect = postgresql.dialect()
    tables: dict[str, frozenset[str]] = {}
    indexes: set[str] = set()
    for table in Base.metadata.sorted_tables:
        name, clauses = _table_clauses(str(CreateTable(table).compile(dialect=dialect)))
        tables[name] = clauses
        for index in table.indexes:
            indexes.add(_normalize_statement(str(CreateIndex(index).compile(dialect=dialect))))
    return tables, frozenset(indexes)


def pg_ddl_from_migration() -> tuple[dict[str, frozenset[str]], frozenset[str]]:
    """PostgreSQL DDL from alembic OFFLINE mode (--sql; never connects)."""
    from contextlib import redirect_stdout

    from alembic import command
    from alembic.config import Config

    from facetrack.db.alembic_runner import MIGRATIONS_DIR

    # Offline mode writes the SQL to sys.stdout (env.py's default
    # output_buffer), not to Config.stdout - capture it there.
    buffer = io.StringIO()
    config = Config(stdout=buffer)
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", "postgresql+psycopg://offline:offline@offline/offline")
    with redirect_stdout(buffer):
        command.upgrade(config, "head", sql=True)

    tables: dict[str, set[str]] = {}
    indexes: set[str] = set()
    for statement in buffer.getvalue().split(";"):
        without_comments = "\n".join(
            line for line in statement.splitlines() if not line.strip().startswith("--")
        )
        normalized = _normalize_statement(without_comments)
        if normalized.startswith("CREATE TABLE alembic_version"):
            continue
        if normalized.startswith("CREATE TABLE "):
            name, clauses = _table_clauses(normalized)
            tables[name] = set(clauses)
        elif normalized.startswith(("CREATE INDEX ", "CREATE UNIQUE INDEX ")):
            indexes.add(normalized)
        elif normalized.startswith("ALTER TABLE "):
            _apply_alter(tables, normalized)
    return {name: frozenset(clauses) for name, clauses in tables.items()}, frozenset(indexes)


def _apply_alter(tables: dict[str, set[str]], statement: str) -> None:
    """Apply the small ALTER vocabulary our migrations use to the clause sets.

    Anything unrecognized fails loudly - extend this when a migration uses a
    new ALTER form, otherwise the gate would silently under-compare.
    """
    match = re.match(
        r"ALTER TABLE (\S+) (ADD COLUMN |ADD |DROP CONSTRAINT |DROP COLUMN )(.*)$",
        statement,
    )
    if match is None:
        raise ValueError(f"drift checker cannot parse ALTER statement: {statement}")
    table, action, rest = match.group(1), match.group(2), match.group(3).strip()
    clauses = tables.setdefault(table, set())
    if action == "ADD COLUMN ":
        clauses.add(rest)
    elif action == "ADD ":  # ADD CONSTRAINT ...
        clauses.add(rest)
    elif action == "DROP CONSTRAINT ":
        name = rest.split()[0]
        matching = {c for c in clauses if c.startswith(f"CONSTRAINT {name} ")}
        if not matching:
            raise ValueError(
                f"migration drops constraint '{name}' on {table} that the "
                "checker never saw created"
            )
        clauses.difference_update(matching)
    elif action == "DROP COLUMN ":
        name = rest.split()[0]
        matching = {c for c in clauses if c.split()[0] == name}
        if not matching:
            raise ValueError(
                f"migration drops column '{name}' on {table} that the checker never saw"
            )
        clauses.difference_update(matching)


def check_pg_ddl() -> bool:
    """Offline PG DDL comparison; returns True when clean."""
    migrated_tables, migrated_indexes = pg_ddl_from_migration()
    model_tables, model_indexes = pg_ddl_from_models()
    ok = True
    for table in sorted(set(migrated_tables) | set(model_tables)):
        migration_clauses = migrated_tables.get(table)
        model_clauses = model_tables.get(table)
        if migration_clauses == model_clauses:
            continue
        ok = False
        print(f"PG-DDL DRIFT in table {table}:")
        if migration_clauses is None or model_clauses is None:
            print(f"  present in migration: {migration_clauses is not None}, in models: {model_clauses is not None}")
            continue
        for clause in sorted(migration_clauses - model_clauses):
            print(f"  only in migration: {clause}")
        for clause in sorted(model_clauses - migration_clauses):
            print(f"  only in models:    {clause}")
    if migrated_indexes != model_indexes:
        ok = False
        print("PG-DDL DRIFT in indexes:")
        for statement in sorted(migrated_indexes - model_indexes):
            print(f"  only in migration: {statement}")
        for statement in sorted(model_indexes - migrated_indexes):
            print(f"  only in models:    {statement}")
    return ok


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        migrated_url = f"sqlite:///{Path(tmp) / 'migrated.db'}"
        created_url = f"sqlite:///{Path(tmp) / 'created.db'}"

        from facetrack.db import alembic_runner
        from facetrack.db.models import Base

        alembic_runner.upgrade_to_head(migrated_url)
        engine = sa.create_engine(created_url)
        Base.metadata.create_all(engine)
        engine.dispose()

        migrated = schema_snapshot(migrated_url)
        created = schema_snapshot(created_url)

    ok = True
    tables = sorted(set(migrated) | set(created))
    for table in tables:
        if table not in migrated:
            print(f"DRIFT: table '{table}' missing from migration")
            ok = False
            continue
        if table not in created:
            print(f"DRIFT: table '{table}' not in models")
            ok = False
            continue
        for aspect in ("columns", "indexes", "uniques", "fks", "checks", "pk"):
            if migrated[table][aspect] != created[table][aspect]:
                print(f"DRIFT in {table}.{aspect}:")
                print(f"  migration: {migrated[table][aspect]}")
                print(f"  models:    {created[table][aspect]}")
                ok = False
    ddl_ok = check_pg_ddl()
    ok = ok and ddl_ok
    print("OK: migration matches models" if ok else "FAILED: drift detected")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
