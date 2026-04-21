"""SQLite connection and schema initialization helpers for evaluation storage."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path("data/evaluation.sqlite3")
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def get_connection(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    initialize: bool = False,
) -> sqlite3.Connection:
    """
    Create a SQLite connection for evaluation data.

    Args:
        db_path (str | Path): SQLite database file path.
        initialize (bool): When true, create tables from `schema.sql`.

    Returns:
        sqlite3.Connection: Open SQLite connection with row-factory enabled.

    Raises:
        sqlite3.Error: If SQLite cannot open the database file.
        OSError: If parent directory creation fails.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    if initialize:
        init_db(connection)

    return connection


def init_db(
    connection: sqlite3.Connection,
    schema_path: str | Path = SCHEMA_PATH,
) -> None:
    """
    Initialize evaluation tables from SQL schema file.

    JSON payloads are intentionally stored as TEXT (instead of BLOB/binary) so
    engineers can inspect rows directly with any SQLite client during debugging.

    Args:
        connection (sqlite3.Connection): Active SQLite connection.
        schema_path (str | Path): Path to SQL schema file.

    Returns:
        None: Database schema is created in-place for the provided connection.

    Raises:
        FileNotFoundError: If `schema_path` does not exist.
        sqlite3.Error: If schema execution fails.
    """
    sql = Path(schema_path).read_text(encoding="utf-8")
    connection.executescript(sql)
    connection.commit()
