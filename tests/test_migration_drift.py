"""Regression gate: the Alembic chain must match the models exactly.

Runs scripts/check_migration_drift.py (SQLite inspector diff + offline
PostgreSQL DDL diff) as a subprocess - no live database needed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_migration_chain_matches_models() -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "check_migration_drift.py")],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=120,
    )
    assert result.returncode == 0, f"drift detected:\n{result.stdout}\n{result.stderr}"
    assert "OK: migration matches models" in result.stdout
