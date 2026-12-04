from security.telegram_alert import send_telegram_alert

def test_telegram_not_configured(monkeypatch):
    monkeypatch.setattr("security.telegram_alert.TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr("security.telegram_alert.TELEGRAM_CHAT_ID", "")
    ok, message = send_telegram_alert("test", "hello")
    assert not ok
    assert "not configured" in message
