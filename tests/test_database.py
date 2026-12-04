from database.db import initialize_database, add_driver, find_driver, log_event, recent_events

def test_database_roundtrip(tmp_path):
    db = tmp_path / "test.db"
    initialize_database(db)
    add_driver("test_driver", "face.jpg", "voice.wav", db)
    assert find_driver("test_driver", db)["voice_path"] == "voice.wav"
    log_event("UNKNOWN_FACE", "DENIED", "test", db_path=db)
    assert recent_events(db_path=db)[0]["status"] == "DENIED"
