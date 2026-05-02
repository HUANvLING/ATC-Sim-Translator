import json

import pytest

from services.nlu.llm_client import LLMClient, LLMProviderConfig


def test_llm_config_uses_direct_api_key_before_env(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "from-env")

    config = LLMProviderConfig(
        provider="test",
        base_url="https://example.test",
        api_key_env="LLM_API_KEY",
        model="test-model",
        api_key_value="from-ui",
    )

    assert config.api_key == "from-ui"


def test_chat_completions_url_accepts_base_variants():
    base = {
        "https://example.test": "https://example.test/v1/chat/completions",
        "https://example.test/v1": "https://example.test/v1/chat/completions",
        "https://example.test/v1/chat/completions": "https://example.test/v1/chat/completions",
    }

    for base_url, expected in base.items():
        client = LLMClient(
            LLMProviderConfig(
                provider="test",
                base_url=base_url,
                api_key_env="LLM_API_KEY",
                model="test-model",
            )
        )

        assert client._chat_completions_url() == expected


def test_llm_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client = LLMClient(
        LLMProviderConfig(
            provider="test",
            base_url="https://example.test",
            api_key_env="LLM_API_KEY",
            model="test-model",
        )
    )

    with pytest.raises(RuntimeError):
        client.translate_text("hello", "Chinese")

    with pytest.raises(RuntimeError):
        client.translate_and_mark("hello", "Chinese", "BAW123")

    with pytest.raises(RuntimeError):
        client.parse_instruction("hello", "BAW123")


def test_translate_prompt_handles_noisy_callsigns_and_arabic_digits(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "translation": "BAW123，上升并保持FL350",
                                        "callsign": "BAW123",
                                        "speaker_kind": "own",
                                        "is_instruction": True,
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = LLMClient(
        LLMProviderConfig(
            provider="test",
            base_url="https://example.test",
            api_key_env="LLM_API_KEY",
            model="test-model",
            api_key_value="test-key",
        )
    )

    result = client.translate_and_mark(
        "speed bird one too tree climb flight level tree fife zero",
        "Chinese",
        "BAW123",
        ["Speedbird 123", "Speedbird one two three"],
    )

    prompt = captured["payload"]["messages"][0]["content"]
    user_payload = json.loads(captured["payload"]["messages"][1]["content"])
    assert result["callsign"] == "BAW123"
    assert "Infer the most plausible aviation callsign" in prompt
    assert "Use Arabic numerals for every number" in prompt
    assert "to/too/two=2" in prompt
    assert "taxi_route" in prompt
    assert "departure_procedure" in prompt
    assert "takeoff_runway" in prompt
    assert "The user's configured own callsign is BAW123" in prompt
    assert "Speedbird one two three" in prompt
    assert user_payload["alternate_callsigns"] == ["Speedbird 123", "Speedbird one two three"]


def test_suggest_callsign_alternates_returns_deduped_variants(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "alternate_callsigns": [
                                            "Speedbird 123",
                                            "Speedbird one two three",
                                            "speedbird one two three",
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(
        "services.nlu.llm_client._lookup_airline_info",
        lambda callsign: {"name": "British Airways", "icao": "BAW", "iata": "BA", "callsign": "SPEEDBIRD"},
    )
    client = LLMClient(
        LLMProviderConfig(
            provider="test",
            base_url="https://example.test",
            api_key_env="LLM_API_KEY",
            model="test-model",
            api_key_value="test-key",
        )
    )

    result = client.suggest_callsign_alternates("BAW123", ["Speedbird 123"])

    assert "Speedbird 123" in result
    assert "Speedbird one two three" in result
    assert "British Airways 123" in result
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    user_payload = json.loads(captured["payload"]["messages"][1]["content"])
    assert user_payload["callsign"] == "BAW123"
    assert user_payload["online_airline_lookup"]["name"] == "British Airways"


def test_suggest_callsign_alternates_handles_telephony_without_digits(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "alternate_callsigns": [
                                            "Cathay",
                                            "Cathay Pacific",
                                            "国泰",
                                            "國泰航空",
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(
        "services.nlu.llm_client._lookup_airline_info",
        lambda callsign: {"name": "Cathay Pacific", "icao": "CPA", "iata": "CX", "callsign": "CATHAY"},
    )
    client = LLMClient(
        LLMProviderConfig(
            provider="test",
            base_url="https://example.test",
            api_key_env="LLM_API_KEY",
            model="test-model",
            api_key_value="test-key",
        )
    )

    result = client.suggest_callsign_alternates("CATHAY")

    assert "CPA" in result
    assert "CX" in result
    assert "Cathay" in result
    assert "国泰" in result
    assert all("123" not in value and "456" not in value for value in result)
    prompt = captured["payload"]["messages"][0]["content"]
    assert "do not invent one" in prompt
    user_payload = json.loads(captured["payload"]["messages"][1]["content"])
    assert user_payload["online_airline_lookup"]["icao"] == "CPA"


def test_translate_forces_own_when_returned_callsign_matches_config(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "translation": "BAW123，航向270",
                                        "callsign": "BAW123",
                                        "speaker_kind": "other",
                                        "is_instruction": True,
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: Response())
    client = LLMClient(
        LLMProviderConfig(
            provider="test",
            base_url="https://example.test",
            api_key_env="LLM_API_KEY",
            model="test-model",
            api_key_value="test-key",
        )
    )

    result = client.translate_and_mark("Speedbird one two three turn heading two seven zero", "Chinese", "BAW123")

    assert result["speaker_kind"] == "own"


def test_translate_forces_own_when_returned_callsign_matches_alternate(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "translation": "Speedbird 123，航向270",
                                        "callsign": "Speedbird one two three",
                                        "speaker_kind": "other",
                                        "is_instruction": True,
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: Response())
    client = LLMClient(
        LLMProviderConfig(
            provider="test",
            base_url="https://example.test",
            api_key_env="LLM_API_KEY",
            model="test-model",
            api_key_value="test-key",
        )
    )

    result = client.translate_and_mark(
        "Speedbird one two three turn heading two seven zero",
        "Chinese",
        "BAW123",
        ["Speedbird one two three"],
    )

    assert result["speaker_kind"] == "own"
