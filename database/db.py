import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from config.settings import DB_PATH


def connect(db_path=None):
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database(db_path=None):
    with connect(db_path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS drivers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            face_path TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        # Existing installations may still have the old voice_path column.
        # It is retained for backward compatibility but is no longer used.
        conn.execute("""CREATE TABLE IF NOT EXISTS authentication_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_name TEXT,
            event_type TEXT NOT NULL,
            status TEXT NOT NULL,
            details TEXT,
            image_path TEXT,
            created_at TEXT NOT NULL
        )""")


def add_driver(name, face_path, db_path=None):
    with connect(db_path) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(drivers)")}
        created_at = datetime.now(timezone.utc).isoformat()
        if "voice_path" in columns:
            conn.execute(
                "INSERT INTO drivers(name,face_path,voice_path,created_at) VALUES(?,?,?,?)",
                (name, face_path, "", created_at),
            )
        else:
            conn.execute(
                "INSERT INTO drivers(name,face_path,created_at) VALUES(?,?,?)",
                (name, face_path, created_at),
            )


def get_drivers(db_path=None):
    with connect(db_path) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM drivers ORDER BY name")]


def find_driver(name, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM drivers WHERE name=?", (name,)).fetchone()
        return dict(row) if row else None


def log_event(event_type, status, details="", driver_name=None, image_path=None, db_path=None):
    with connect(db_path) as conn:
        conn.execute(
            """INSERT INTO authentication_events
            (driver_name,event_type,status,details,image_path,created_at)
            VALUES(?,?,?,?,?,?)""",
            (driver_name, event_type, status, details, image_path,
             datetime.now(timezone.utc).isoformat()),
        )


def recent_events(limit=100, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM authentication_events ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 1000)),),
        ).fetchall()
        return [dict(row) for row in rows]
