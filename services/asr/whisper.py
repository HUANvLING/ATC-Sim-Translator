from __future__ import annotations

import argparse
import base64
import os
import importlib
import json
import urllib.request
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from typing import Any

from packages.schema.atc import TranscriptionResult


DEFAULT_ATC_PROMPT = (
    "Air traffic control radio phraseology. Callsigns include Speedbird BAW one two three. "
    "Use aviation numbers: zero, one, two, three, four, five, six, seven, eight, niner. "
    "Common words: climb, descend, maintain, flight level, heading, turn left, turn right, "
    "cleared, runway, contact, monitor, squawk, knots, QNH."
)

CUDA_PYTHON_LIB_PACKAGES = ("nvidia.cublas.lib", "nvidia.cudnn.lib")


def configure_cuda_dll_paths() -> list[str]:
    """Expose CUDA DLL directories from pip-installed NVIDIA runtime packages on Windows.

    在 Windows 上把 pip 安装的 NVIDIA 运行库 DLL 目录加入搜索路径。
    """
    added: list[str] = []
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return added
    for package in CUDA_PYTHON_LIB_PACKAGES:
        try:
            module = importlib.import_module(package)
        except ImportError:
            continue
        path = Path(module.__file__).resolve().parent
        if path.exists():
            os.add_dll_directory(str(path))
            added.append(str(path))
    return added


class WhisperAsrWorker:
    """Local faster-whisper ASR wrapper.

    本地 faster-whisper 语音识别封装；测试环境可使用确定性 fallback。
    """

    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
        beam_size: int = 5,
        best_of: int = 5,
        vad_filter: bool = True,
        condition_on_previous_text: bool = False,
        initial_prompt: str = DEFAULT_ATC_PROMPT,
        require_model: bool = False,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.best_of = best_of
        self.vad_filter = vad_filter
        self.condition_on_previous_text = condition_on_previous_text
        self.initial_prompt = initial_prompt
        self.require_model = require_model
        self._model = None

    def transcribe_file(self, wav_path: str | Path) -> TranscriptionResult:
        """Transcribe a WAV file. / 识别单个 WAV 文件。"""

        path = Path(wav_path)
        model = self._load_model()
        if model is None:
            if self.require_model:
                raise RuntimeError(
                    "ASR model is required for live translation. Install faster-whisper and a model before listening."
                )
            return self._fallback_transcription(path)

        segments, info = model.transcribe(
            str(path),
            language=self.language,
            beam_size=self.beam_size,
            best_of=self.best_of,
            vad_filter=self.vad_filter,
            condition_on_previous_text=self.condition_on_previous_text,
            initial_prompt=self.initial_prompt or None,
        )
        text_parts = []
        start_ms = None
        end_ms = None
        for segment in segments:
            text_parts.append(segment.text.strip())
            start_ms = int(segment.start * 1000) if start_ms is None else start_ms
            end_ms = int(segment.end * 1000)
        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            language=getattr(info, "language", "en") or "en",
            confidence=float(getattr(info, "language_probability", 0.75) or 0.75),
            start_ms=start_ms,
            end_ms=end_ms,
            audio_path=str(path),
        )

    def _load_model(self):
        if self._model is not None:
            return self._model
        if self.device == "cuda":
            configure_cuda_dll_paths()
        try:
            fw = importlib.import_module("faster_whisper")
        except ImportError:
            return None
        self._model = fw.WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def _fallback_transcription(self, wav_path: Path) -> TranscriptionResult:
        sidecar = wav_path.with_suffix(".txt")
        text = sidecar.read_text(encoding="utf-8").strip() if sidecar.exists() else wav_path.stem.replace("_", " ")
        if not text or text.startswith("segment-") or text.startswith("speech-"):
            text = "Speedbird one two three, climb flight level three five zero."
        return TranscriptionResult(text=text, confidence=0.35, audio_path=str(wav_path))


class CloudAsrWorker:
    """OpenAI-compatible cloud ASR client for short audio segments.

    面向短音频片段的 OpenAI 兼容云 ASR 客户端。
    """

    def __init__(
        self,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key_env: str = "DASHSCOPE_API_KEY",
        model: str = "qwen3-asr-flash",
        api_key_value: str | None = None,
        language: str | None = None,
        enable_itn: bool = False,
        timeout_seconds: int = 60,
        initial_prompt: str = DEFAULT_ATC_PROMPT,
    ) -> None:
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.model = model
        self.api_key_value = api_key_value
        self.language = language
        self.enable_itn = enable_itn
        self.timeout_seconds = timeout_seconds
        self.initial_prompt = initial_prompt

    @property
    def api_key(self) -> str | None:
        return self.api_key_value or os.getenv(self.api_key_env)

    def transcribe_file(self, wav_path: str | Path) -> TranscriptionResult:
        """Send audio to the configured cloud ASR model. / 将音频发送到配置的云 ASR 模型。"""

        path = Path(wav_path)
        if not self.api_key:
            raise RuntimeError("Cloud ASR API key is required. Configure it in Settings before using cloud ASR.")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": [{"text": self.initial_prompt}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": _audio_data_url(path),
                            },
                        }
                    ],
                },
            ],
            "stream": False,
            "asr_options": {
                "enable_itn": self.enable_itn,
            },
        }
        if self.language:
            payload["asr_options"]["language"] = self.language

        req = urllib.request.Request(
            _chat_completions_url(self.base_url),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Cloud ASR request failed: {exc}") from exc

        message = data["choices"][0]["message"]
        language = _annotation_language(message.get("annotations")) or self.language or "unknown"
        return TranscriptionResult(
            text=str(message.get("content", "")).strip(),
            language=language,
            confidence=0.9,
            audio_path=str(path),
        )


def asr_from_config(raw: dict[str, Any] | None, require_model: bool = False):
    """Create a local or cloud ASR worker from config. / 根据配置创建本地或云 ASR worker。"""

    config = raw if isinstance(raw, dict) else {}
    provider = str(config.get("provider", "local")).strip().lower()
    if provider == "cloud":
        cloud = config.get("cloud", {})
        if not isinstance(cloud, dict):
            cloud = {}
        raw_language = cloud.get("language", config.get("language"))
        language = str(raw_language).strip() if raw_language is not None else ""
        return CloudAsrWorker(
            base_url=str(cloud.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")).strip(),
            api_key_env=str(cloud.get("api_key_env", "DASHSCOPE_API_KEY")).strip() or "DASHSCOPE_API_KEY",
            model=str(cloud.get("model", "qwen3-asr-flash")).strip() or "qwen3-asr-flash",
            api_key_value=str(cloud.get("api_key", "")).strip() or None,
            language=language or None,
            enable_itn=_to_bool(cloud.get("enable_itn"), False),
            timeout_seconds=_to_int(cloud.get("timeout_seconds"), 60),
            initial_prompt=str(cloud.get("initial_prompt", config.get("initial_prompt", DEFAULT_ATC_PROMPT))).strip(),
        )
    raw_language = config.get("language")
    language = str(raw_language).strip() if raw_language is not None else ""
    prompt = str(config.get("initial_prompt", DEFAULT_ATC_PROMPT)).strip()
    return WhisperAsrWorker(
        model_size=str(config.get("model_size", "medium")).strip() or "medium",
        device=str(config.get("device", "cpu")).strip() or "cpu",
        compute_type=str(config.get("compute_type", "int8")).strip() or "int8",
        language=language or None,
        beam_size=_to_int(config.get("beam_size"), 5),
        best_of=_to_int(config.get("best_of"), 5),
        vad_filter=_to_bool(config.get("vad_filter"), True),
        condition_on_previous_text=_to_bool(config.get("condition_on_previous_text"), False),
        initial_prompt=prompt,
        require_model=require_model,
    )


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _audio_data_url(path: Path) -> str:
    mime = "audio/wav" if path.suffix.lower() == ".wav" else "audio/mpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _annotation_language(annotations: object) -> str | None:
    if not isinstance(annotations, list):
        return None
    for item in annotations:
        if isinstance(item, dict) and item.get("language"):
            return str(item["language"])
    return None


def _to_int(value: object, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _to_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class AsyncAsrWorker:
    def __init__(self, asr: WhisperAsrWorker | None = None) -> None:
        self.asr = asr or WhisperAsrWorker()
        self.input_queue: Queue[Path] = Queue()
        self.output_queue: Queue[TranscriptionResult] = Queue()
        self._stop = Event()
        self._thread = Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.input_queue.put(Path(""))
        self._thread.join(timeout=5)

    def submit(self, wav_path: str | Path) -> None:
        self.input_queue.put(Path(wav_path))

    def _run(self) -> None:
        while not self._stop.is_set():
            path = self.input_queue.get()
            if not str(path):
                continue
            self.output_queue.put(self.asr.transcribe_file(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe a WAV file with faster-whisper or fallback text.")
    parser.add_argument("wav")
    parser.add_argument("--model", default="medium")
    parser.add_argument("--language", default="", help="Force a language code such as en, or leave empty to auto-detect.")
    parser.add_argument("--beam-size", type=int, default=5)
    args = parser.parse_args(argv)

    result = WhisperAsrWorker(
        model_size=args.model,
        language=args.language.strip() or None,
        beam_size=args.beam_size,
    ).transcribe_file(args.wav)
    print(result.model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
