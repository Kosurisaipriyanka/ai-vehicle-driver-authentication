from database.db import (
    initialize_database, add_driver, find_driver, log_event, recent_events,
)


def test_database_roundtrip(tmp_path):
    db = tmp_path / "test.db"
    initialize_database(db)
    add_driver("test_driver", "face.jpg", db)
    assert find_driver("test_driver", db)["face_path"] == "face.jpg"
    log_event("UNKNOWN_FACE", "DENIED", "test", db_path=db)
    assert recent_events(db_path=db)[0]["status"] == "DENIED"


def test_add_driver_supports_existing_voice_schema(tmp_path):
    db = tmp_path / "legacy.db"
    import sqlite3
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE drivers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            face_path TEXT NOT NULL,
            voice_path TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
    initialize_database(db)
    add_driver("legacy_compatible", "face.jpg", db)
    assert find_driver("legacy_compatible", db)["face_path"] == "face.jpg"
