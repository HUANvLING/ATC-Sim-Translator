from services.config import load_config, save_config


def test_load_config_sanitizes_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret")

    config = load_config("settings.example.yaml")
    sanitized = config.sanitized()

    assert config.callsign == "BAW123"
    assert sanitized["llm"]["api_key_present"] is True
    assert "api_key" not in sanitized["llm"]


def test_save_config_round_trip(tmp_path):
    path = tmp_path / "settings.yaml"

    save_config({"pilot": {"callsign": "CPA101"}}, path)
    config = load_config(path)

    assert config.callsign == "CPA101"
