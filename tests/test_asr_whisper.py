import json

import pytest

from services.asr.whisper import CloudAsrWorker, WhisperAsrWorker, asr_from_config
from services.audio.wav import write_wav_mono


def test_strict_asr_requires_real_model(tmp_path):
    wav = write_wav_mono(tmp_path / "speech-20260502-120000.wav", 16000, [])
    asr = WhisperAsrWorker(require_model=True)
    asr._load_model = lambda: None

    with pytest.raises(RuntimeError):
        asr.transcribe_file(wav)


def test_fallback_does_not_return_temp_filename(tmp_path):
    wav = write_wav_mono(tmp_path / "speech-20260502-120000.wav", 16000, [])
    asr = WhisperAsrWorker()
    asr._load_model = lambda: None

    result = asr.transcribe_file(wav)

    assert not result.text.startswith("speech-")


def test_asr_passes_quality_options_to_model(tmp_path):
    wav = write_wav_mono(tmp_path / "speech.wav", 16000, [])
    calls = {}

    class Info:
        language = "en"
        language_probability = 0.91

    class Segment:
        text = "Speedbird one two three"
        start = 0.0
        end = 1.0

    class Model:
        def transcribe(self, path, **kwargs):
            calls["path"] = path
            calls["kwargs"] = kwargs
            return [Segment()], Info()

    asr = asr_from_config(
        {
            "model_size": "medium",
            "language": None,
            "beam_size": 7,
            "best_of": 7,
            "vad_filter": True,
            "condition_on_previous_text": False,
            "initial_prompt": "ATC phraseology",
        }
    )
    asr._model = Model()

    result = asr.transcribe_file(wav)

    assert result.text == "Speedbird one two three"
    assert result.confidence == 0.91
    assert calls["kwargs"]["language"] is None
    assert calls["kwargs"]["beam_size"] == 7
    assert calls["kwargs"]["best_of"] == 7
    assert calls["kwargs"]["condition_on_previous_text"] is False
    assert calls["kwargs"]["initial_prompt"] == "ATC phraseology"


def test_asr_config_can_select_cloud_provider():
    asr = asr_from_config(
        {
            "provider": "cloud",
            "cloud": {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "api_key": "test-key",
                "model": "qwen3-asr-flash",
                "timeout_seconds": 30,
            },
        }
    )

    assert isinstance(asr, CloudAsrWorker)
    assert asr.api_key == "test-key"
    assert asr.model == "qwen3-asr-flash"


def test_cloud_asr_posts_openai_compatible_audio_payload(tmp_path, monkeypatch):
    wav = write_wav_mono(tmp_path / "speech.wav", 16000, [])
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
                                "content": "Speedbird one two three, climb flight level three five zero.",
                                "annotations": [{"language": "en"}],
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(req.header_items())
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    asr = CloudAsrWorker(api_key_value="test-key", timeout_seconds=12)

    result = asr.transcribe_file(wav)

    assert result.text.startswith("Speedbird one two three")
    assert result.language == "en"
    assert captured["url"] == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert captured["timeout"] == 12
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    audio = captured["payload"]["messages"][1]["content"][0]["input_audio"]["data"]
    assert audio.startswith("data:audio/wav;base64,")
