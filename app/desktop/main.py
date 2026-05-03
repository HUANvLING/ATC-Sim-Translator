from __future__ import annotations

import argparse
import copy
import ctypes.util
import html
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
import time
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any

import numpy as np

from packages.schema.atc import ATCInstruction
from services.asr.whisper import configure_cuda_dll_paths, asr_from_config
from services.audio.capture import AudioCaptureService
from services.audio.devices import AudioDevice, list_devices
from services.audio.wav import resample_linear, write_wav_mono
from services.config import DEFAULT_CONFIG_PATH, AppConfig, load_config, save_config
from services.nlu.callsign import AIRLINE_CALLSIGNS, CallsignGate, CallsignNormalizer
from services.nlu.llm_client import ATC_TRANSLATION_PROMPT, LLMClient, LLMProviderConfig
from services.storage import SessionStore


DEFAULT_PROMPT = ATC_TRANSLATION_PROMPT
DEFAULT_CHAT_PROMPT = (
    "You are a helpful flight-simulation ATC assistant. Answer user questions clearly and concisely. "
    "You may explain ATC phraseology, simulator setup, and recent recognized instructions. "
    "This is for flight simulation only."
)

CLOUD_ASR_PRESETS = [
    {
        "label": "千问 ASR Flash（北京）",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "model": "qwen3-asr-flash",
    },
    {
        "label": "千问 ASR Flash（新加坡）",
        "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "model": "qwen3-asr-flash",
    },
]

LLM_PRESETS = [
    {
        "label": "千问 3.6 Pro / Plus",
        "provider": "qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "model": "qwen3.6-plus",
    },
    {
        "label": "千问 3.6 Max Preview",
        "provider": "qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "model": "qwen3.6-max-preview",
    },
    {
        "label": "千问 3.6 Flash",
        "provider": "qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "model": "qwen3.6-flash",
    },
    {
        "label": "DeepSeek Chat",
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
    },
    {
        "label": "DeepSeek Reasoner",
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-reasoner",
    },
    {
        "label": "OpenAI GPT-4.1",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "model": "gpt-4.1",
    },
]

MODEL_CONFIG_GUIDE = """
千问配置示例

1. 到阿里云百炼控制台创建 API Key。
2. 如果想用环境变量，把 API Key 放到 DASHSCOPE_API_KEY；也可以直接填到界面的 API Key 输入框。
3. 云 ASR：
   - 识别来源选择“云 ASR”。
   - 预设选择“千问 ASR Flash（北京）”。
   - Base URL 使用 https://dashscope.aliyuncs.com/compatible-mode/v1。
   - 模型填写 qwen3-asr-flash。
4. 翻译大模型和对话大模型：
   - 预设选择“千问 3.6 Pro / Plus”。
   - Base URL 使用 https://dashscope.aliyuncs.com/compatible-mode/v1。
   - API Key 环境变量填写 DASHSCOPE_API_KEY。
   - 模型填写 qwen3.6-plus。
5. 点击“保存设置”。程序会把当前输入框里的 URL、API Key 环境变量、API Key、模型名写入 settings.yaml。

自定义配置

预设只是快速填表。你可以随时把预设切到“自定义”，或者直接修改 Base URL、API Key 环境变量、API Key、模型名。保存时以输入框里的实际内容为准，下次启动会重新读取这些设置。
""".strip()

UI_LANGUAGES = {
    "zh-CN": "简体中文",
    "en-US": "English",
}

TARGET_LANGUAGES = {
    "Chinese": "中文",
    "English": "English",
    "Japanese": "日本語",
    "Korean": "한국어",
    "French": "Français",
    "German": "Deutsch",
    "Spanish": "Español",
    "Russian": "Русский",
}

THEME_STYLES = {
    "day": """
        QMainWindow, QWidget { background: #f6f7f9; color: #1f2937; }
        QTabWidget::pane { border: 1px solid #d7dde7; background: #f6f7f9; }
        QTabBar::tab { background: #e9edf3; color: #283241; padding: 8px 14px; border: 1px solid #d7dde7; border-bottom: 0; }
        QTabBar::tab:selected { background: #ffffff; color: #111827; }
        QGroupBox { font-weight: 600; border: 1px solid #cfd5df; border-radius: 6px; margin-top: 12px; padding: 10px; background: #ffffff; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; background: #ffffff; color: #1f2937; }
        QPushButton { padding: 7px 12px; background: #ffffff; color: #1f2937; border: 1px solid #c9d0dc; border-radius: 4px; }
        QPushButton:hover { background: #eef4ff; border-color: #9bb8e8; }
        QPushButton:disabled { color: #9ca3af; background: #eef0f3; }
        QLineEdit, QTextEdit, QListWidget, QComboBox, QSpinBox { border: 1px solid #c9d0dc; border-radius: 4px; padding: 5px; background: #ffffff; color: #111827; selection-background-color: #bfdbfe; }
        QListWidget { outline: 0; alternate-background-color: #f8fafc; }
        QListWidget::item { padding: 8px; border-bottom: 1px solid #e5e7eb; }
        QListWidget::item:selected { background: #dbeafe; color: #111827; }
        QSplitter::handle { background: #d7dde7; }
        QLabel#statusLine { color: #283241; font-weight: 600; padding: 4px 0; }
    """,
    "night": """
        QMainWindow, QWidget { background: #10151f; color: #d8dee9; }
        QTabWidget::pane { border: 1px solid #334155; background: #10151f; }
        QTabBar::tab { background: #182231; color: #cbd5e1; padding: 8px 14px; border: 1px solid #334155; border-bottom: 0; }
        QTabBar::tab:selected { background: #202b3a; color: #f8fafc; }
        QGroupBox { font-weight: 600; border: 1px solid #334155; border-radius: 6px; margin-top: 12px; padding: 10px; background: #182231; color: #e5e7eb; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; background: #182231; color: #f8fafc; }
        QPushButton { padding: 7px 12px; background: #243244; color: #f8fafc; border: 1px solid #475569; border-radius: 4px; }
        QPushButton:hover { background: #2f4159; border-color: #60a5fa; }
        QPushButton:disabled { color: #64748b; background: #1b2533; }
        QLineEdit, QTextEdit, QListWidget, QComboBox, QSpinBox { border: 1px solid #475569; border-radius: 4px; padding: 5px; background: #0f172a; color: #e5e7eb; selection-background-color: #1d4ed8; }
        QListWidget { outline: 0; alternate-background-color: #111827; }
        QListWidget::item { padding: 8px; border-bottom: 1px solid #263244; }
        QListWidget::item:selected { background: #1e40af; color: #f8fafc; }
        QSplitter::handle { background: #334155; }
        QLabel#statusLine { color: #cbd5e1; font-weight: 600; padding: 4px 0; }
    """,
}

UI_TEXT = {
    "zh-CN": {
        "window_title": "模拟飞行空管语音翻译助手",
        "start": "开始自动监听",
        "stop": "停止监听",
        "record": "录音识别",
        "clear_history": "清理历史",
        "parse": "解析文本",
        "max_segment": "最长分段秒数",
        "target": "翻译为",
        "main_tab": "主界面",
        "settings_tab": "设置",
        "dependencies_tab": "依赖安装",
        "acknowledgements_tab": "开源致谢",
        "audio_group": "音频与识别记录",
        "history": "历史对话",
        "instructions": "空管对本机的指令",
        "detail": "当前指令详情",
        "chat_group": "大模型对话",
        "send": "发送",
        "prompt": "提示词",
        "ui_language": "界面语言",
        "dependency_check": "刷新检测",
        "dependency_install": "自动安装",
    },
    "en-US": {
        "window_title": "ATC Voice Translation Assistant",
        "start": "Start Listening",
        "stop": "Stop",
        "record": "Record Once",
        "clear_history": "Clear History",
        "parse": "Parse Text",
        "max_segment": "Max Segment Seconds",
        "target": "Translate To",
        "main_tab": "Main",
        "settings_tab": "Settings",
        "dependencies_tab": "Dependencies",
        "acknowledgements_tab": "Acknowledgements",
        "audio_group": "Audio and Recognition",
        "history": "Conversation History",
        "instructions": "ATC Instructions for Ownship",
        "detail": "Current Instruction",
        "chat_group": "LLM Chat",
        "send": "Send",
        "prompt": "Prompt",
        "ui_language": "Interface Language",
        "dependency_check": "Refresh",
        "dependency_install": "Install Automatically",
    },
}

RUNTIME_DEPENDENCIES = {
    "yaml": ("PyYAML", "基础配置"),
    "pydantic": ("pydantic", "数据模型"),
    "numpy": ("numpy", "音频处理"),
    "PySide6": ("PySide6", "桌面界面"),
    "pyaudiowpatch": ("PyAudioWPatch", "Windows 系统音频回环"),
    "soundcard": ("soundcard", "音频设备备用枚举"),
    "faster_whisper": ("faster-whisper", "ASR 语音转文字"),
}

OPTIONAL_DLL_DEPENDENCIES = {
    "cublas64_12": ("NVIDIA CUDA cuBLAS 12", "可选 GPU 加速；CPU 模式不需要"),
    "cudnn64_9": ("NVIDIA cuDNN 9", "可选 GPU 加速；CUDA 模式需要"),
}

CUDA_PIP_PACKAGES = [
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
]

ACKNOWLEDGEMENTS_MARKDOWN = """
# Acknowledgements / 开源致谢

ATC Assistant is built on Python and the following open-source projects.
ATC Assistant 基于 Python 以及以下开源项目构建。

| Project | Usage | License |
| --- | --- | --- |
| PySide6 / Qt for Python | Desktop UI / 桌面界面 | LGPL/GPL |
| PyYAML | YAML configuration / YAML 配置读写 | MIT |
| pydantic | Data schemas / 数据模型校验 | MIT |
| NumPy | Audio sample processing / 音频采样处理 | BSD |
| soundcard | Loopback capture fallback / 音频回环采集备用实现 | BSD-3-Clause |
| PyAudioWPatch | Windows WASAPI loopback capture / Windows 系统音频回环采集 | Apache-2.0 |
| faster-whisper | Local Whisper ASR runtime / 本地 Whisper 语音识别 | MIT |
| CTranslate2 | faster-whisper inference backend / faster-whisper 推理后端 | MIT |
| Hugging Face tokenizers | Tokenization runtime used by ASR stack / ASR 依赖的分词运行库 | Apache-2.0 |
| PyAV / FFmpeg bindings | Audio container support in ASR stack / ASR 音频容器支持 | BSD |
| pytest | Automated tests / 自动化测试 | MIT |

Optional external tools and services:
可选外部工具与服务：

- NVIDIA CUDA, cuBLAS and cuDNN for GPU ASR acceleration.
- Piper TTS for local speech synthesis.
- OpenAI-compatible LLM or ASR providers, such as DeepSeek or DashScope/Qwen, when configured by the user.

This project is for flight simulation only and must not be used for real aviation operations.
本项目仅用于模拟飞行，不得用于真实航空运行。
""".strip()


def _nested(raw: dict[str, Any], section: str) -> dict[str, Any]:
    value = raw.setdefault(section, {})
    if not isinstance(value, dict):
        value = {}
        raw[section] = value
    return value


def _to_int(value: object, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _to_float(value: object, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _cuda_status_lines() -> list[tuple[str, bool, str]]:
    cuda_dirs = configure_cuda_dll_paths()
    lines: list[tuple[str, bool, str]] = []
    nvidia_smi = shutil.which("nvidia-smi")
    lines.append(("NVIDIA driver / nvidia-smi", bool(nvidia_smi), nvidia_smi or "not found in PATH"))
    for dll, (name, purpose) in OPTIONAL_DLL_DEPENDENCIES.items():
        found = _find_dll(dll, cuda_dirs)
        lines.append((f"{name} ({dll}.dll)", found is not None, purpose if found is None else found))
    return lines


def _cuda_ready() -> bool:
    lines = _cuda_status_lines()
    return all(installed for _name, installed, _detail in lines)


def _find_dll(dll_stem: str, extra_dirs: list[str]) -> str | None:
    found = ctypes.util.find_library(dll_stem)
    if found:
        return str(found)
    names = [dll_stem, f"{dll_stem}.dll"]
    for folder in extra_dirs:
        root = Path(folder)
        for name in names:
            candidate = root / name
            if candidate.exists():
                return str(candidate)
    return None


def _provider_config(
    config: AppConfig,
    section: str,
    fallback_section: str | None,
    default_prompt: str,
    default_model: str = "deepseek-chat",
) -> LLMProviderConfig:
    raw = config.raw.get(section, {})
    if not isinstance(raw, dict):
        raw = {}
    fallback = config.raw.get(fallback_section, {}) if fallback_section else {}
    if not isinstance(fallback, dict):
        fallback = {}
    return LLMProviderConfig(
        provider=str(raw.get("provider", fallback.get("provider", "openai-compatible"))),
        base_url=str(raw.get("base_url", fallback.get("base_url", "https://api.deepseek.com"))),
        api_key_env=str(raw.get("api_key_env", fallback.get("api_key_env", "DEEPSEEK_API_KEY"))),
        model=str(raw.get("model", fallback.get("model", default_model))),
        timeout_seconds=_to_int(raw.get("timeout_seconds", fallback.get("timeout_seconds", 10)), 10),
        api_key_value=str(raw.get("api_key", fallback.get("api_key", ""))).strip() or None,
        system_prompt=str(raw.get("system_prompt", fallback.get("system_prompt", default_prompt))),
    )


def _llm_config(config: AppConfig) -> LLMProviderConfig:
    return _provider_config(config, "llm", None, DEFAULT_PROMPT)


def _chat_llm_config(config: AppConfig) -> LLMProviderConfig:
    return _provider_config(config, "chat_llm", "llm", DEFAULT_CHAT_PROMPT)


def _extract_other_callsign(text: str, own_callsign: str) -> str | None:
    normalizer = CallsignNormalizer()
    normalized = normalizer.normalize(text)
    own = normalizer.canonical(own_callsign)
    for match in re.finditer(r"\b([A-Z]{3})\s*([0-9]{1,5})\b", text.upper()):
        callsign = f"{match.group(1)}{match.group(2)}"
        if callsign != own:
            return callsign
    digit_pattern = r"(?:zero|oh|one|two|to|too|three|tree|four|for|five|fife|six|seven|eight|ate|nine|niner|\d)"
    for code, spoken in AIRLINE_CALLSIGNS.items():
        pattern = rf"\b{re.escape(spoken)}\s+((?:{digit_pattern})(?:\s+{digit_pattern}){{0,5}})\b"
        match = re.search(pattern, normalized)
        if not match:
            continue
        digits = "".join(
            CallsignNormalizer().normalize(token)
            for token in match.group(1).split()
            if CallsignNormalizer().normalize(token).isdigit()
        )
        if digits:
            callsign = f"{code}{digits}"
            if callsign != own:
                return callsign
    return None


def _delete_temp_audio(audio_path: str | None) -> None:
    if not audio_path:
        return
    try:
        path = Path(audio_path).resolve()
        data_root = Path("data").resolve()
        if data_root not in path.parents:
            return
        if path.exists() and path.is_file():
            path.unlink()
        parent = path.parent
        while parent != data_root and parent.exists():
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
    except OSError:
        return


def _cleanup_runtime_files(config: AppConfig, active_paths: set[str] | None = None) -> tuple[int, int]:
    """Delete stale temporary audio/log files without touching active paths.

    清理过期临时音频与日志，同时跳过仍在处理中的路径。
    """

    runtime = config.raw.get("runtime", {})
    if not isinstance(runtime, dict):
        runtime = {}
    max_age_seconds = max(60, _to_int(runtime.get("temp_audio_max_age_seconds", 1800), 1800))
    logs_max_age_seconds = max(3600, _to_int(runtime.get("logs_max_age_seconds", 7 * 86400), 7 * 86400))
    active = {str(Path(path).resolve()).lower() for path in active_paths or set() if path}
    deleted = 0
    errors = 0
    now = time.time()
    for root in [Path("data/segments/auto"), Path("data/recordings/auto"), Path("data/recordings")]:
        if not root.exists():
            continue
        for path in root.rglob("*.wav"):
            try:
                resolved = str(path.resolve()).lower()
                if resolved in active:
                    continue
                if path.name in {"test-44.wav", "test-51.wav"}:
                    continue
                if now - path.stat().st_mtime >= max_age_seconds:
                    _delete_temp_audio(str(path))
                    deleted += 1
            except OSError:
                errors += 1
    logs_root = Path("logs")
    if logs_root.exists():
        for path in logs_root.rglob("*"):
            try:
                if path.is_file() and now - path.stat().st_mtime >= logs_max_age_seconds:
                    path.unlink()
                    deleted += 1
            except OSError:
                errors += 1
    return deleted, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the PySide6 desktop prototype.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--callsign", default=None)
    args = parser.parse_args(argv)

    try:
        from PySide6.QtCore import QThread, Qt, Signal
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import (
            QApplication,
            QComboBox,
            QFormLayout,
            QFrame,
            QGroupBox,
            QHBoxLayout,
            QAbstractItemView,
            QLabel,
            QLineEdit,
            QListWidget,
            QListWidgetItem,
            QMainWindow,
            QMessageBox,
            QPushButton,
            QProgressBar,
            QScrollArea,
            QSpinBox,
            QSplitter,
            QTabWidget,
            QTextEdit,
            QVBoxLayout,
            QWidget,
        )
    except ImportError:
        print("PySide6 is not installed. Install with: python -m pip install -e .[ui]")
        return 2

    class AutoListenWorker(QThread):
        """Continuously record audio chunks and enqueue ASR work.

        持续录制音频片段，并把 ASR 任务送入后台队列。
        """

        transcription_ready = Signal(str, str)
        status_changed = Signal(str)
        error = Signal(str)

        def __init__(self, audio_config: dict[str, Any], asr_config: dict[str, Any], chunk_seconds: int) -> None:
            super().__init__()
            self.audio_config = dict(audio_config)
            self.asr_config = dict(asr_config)
            self.chunk_seconds = max(1, chunk_seconds)
            self._stop_requested = False
            self._last_text = ""
            self._stream: Any = None
            self._segment_queue: Queue[Path | None] = Queue()
            self._asr_thread: Thread | None = None

        def request_stop(self) -> None:
            self._stop_requested = True
            if self._stream is not None:
                try:
                    self._stream.stop_stream()
                except Exception:
                    pass
            try:
                self._segment_queue.put(None)
            except Exception:
                pass

        def run(self) -> None:
            sample_rate = _to_int(self.audio_config.get("sample_rate", 16000), 16000)
            frame_ms = min(_to_int(self.audio_config.get("frame_ms", 20), 20), 30)
            threshold = _to_float(self.audio_config.get("vad_threshold", 0.012), 0.012)
            silence_ms = _to_int(self.audio_config.get("vad_silence_ms", 650), 650)
            min_voice_ms = _to_int(self.audio_config.get("vad_min_voice_ms", 180), 180)
            pre_roll_ms = _to_int(self.audio_config.get("vad_pre_roll_ms", 250), 250)
            device_index = self.audio_config.get("loopback_device")
            if not isinstance(device_index, int):
                device_index = None

            segments_dir = Path("data/segments/auto")
            segments_dir.mkdir(parents=True, exist_ok=True)
            self._asr_thread = Thread(target=self._transcribe_segments, daemon=True)
            self._asr_thread.start()

            try:
                for segment_path in self._listen_for_speech_segments(
                    sample_rate=sample_rate,
                    frame_ms=frame_ms,
                    threshold=threshold,
                    silence_ms=silence_ms,
                    min_voice_ms=min_voice_ms,
                    pre_roll_ms=pre_roll_ms,
                    device_index=device_index,
                    output_dir=segments_dir,
                ):
                    if self._stop_requested:
                        break
                    self._segment_queue.put(segment_path)
                    self.status_changed.emit(
                        f"已加入 ASR 队列 {self._segment_queue.qsize()} 段，监听继续等待下一段语音"
                    )
            except Exception as exc:
                self.error.emit(str(exc))
            finally:
                self._stop_requested = True
                try:
                    self._segment_queue.put(None)
                except Exception:
                    pass
            self.status_changed.emit("自动监听已停止")

        def _transcribe_segments(self) -> None:
            asr = asr_from_config(self.asr_config, require_model=True)
            while True:
                try:
                    segment_path = self._segment_queue.get(timeout=0.1)
                except Empty:
                    continue
                if segment_path is None:
                    break
                self.status_changed.emit(
                    f"正在识别 ASR 队列中的一段语音，剩余 {self._segment_queue.qsize()} 段；监听仍在继续"
                )
                try:
                    result = asr.transcribe_file(segment_path)
                    text = result.text.strip()
                    if not text or text == self._last_text:
                        _delete_temp_audio(str(segment_path))
                        continue
                    self._last_text = text
                    self.transcription_ready.emit(text, str(segment_path))
                except Exception as exc:
                    _delete_temp_audio(str(segment_path))
                    self.error.emit(str(exc))
                    continue
                finally:
                    self._segment_queue.task_done()

        def _listen_for_speech_segments(
            self,
            sample_rate: int,
            frame_ms: int,
            threshold: float,
            silence_ms: int,
            min_voice_ms: int,
            pre_roll_ms: int,
            device_index: int | None,
            output_dir: Path,
        ):
            soundcard = importlib.import_module("soundcard")
            recorder = None
            try:
                mic, source_rate = self._soundcard_loopback_microphone(soundcard, device_index)
                source_channels = 2
                frame_len = max(1, int(source_rate * frame_ms / 1000))
                silence_frames_needed = max(1, int(max(200, silence_ms) / frame_ms))
                min_voice_frames = max(1, int(max(80, min_voice_ms) / frame_ms))
                pre_roll_frames = max(1, int(max(0, pre_roll_ms) / frame_ms))
                max_frames = max(1, int(self.chunk_seconds * 1000 / frame_ms))

                recorder = mic.recorder(samplerate=source_rate, channels=source_channels)
                recorder.__enter__()
                self._stream = recorder

                active_frames: list[np.ndarray] = []
                pre_roll: list[np.ndarray] = []
                speech_frames = 0
                silence_frames = 0
                noise_floor = threshold * 0.55

                self.status_changed.emit("正在按语音停顿监听系统音频...")
                while not self._stop_requested:
                    try:
                        data = recorder.record(numframes=frame_len)
                    except Exception:
                        if self._stop_requested:
                            break
                        raise
                    frame = np.asarray(data, dtype=np.float32)
                    if frame.ndim > 1:
                        frame = frame.mean(axis=1)
                    rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
                    if not active_frames:
                        noise_floor = (noise_floor * 0.96) + (min(rms, threshold) * 0.04)
                    speech_threshold = max(threshold, noise_floor * 3.0)
                    is_voice = rms >= speech_threshold

                    if is_voice:
                        if not active_frames:
                            active_frames.extend(pre_roll)
                            pre_roll.clear()
                            self.status_changed.emit("检测到语音，正在等待句末停顿...")
                        active_frames.append(frame.copy())
                        speech_frames += 1
                        silence_frames = 0
                    elif active_frames:
                        active_frames.append(frame.copy())
                        silence_frames += 1
                    else:
                        pre_roll.append(frame.copy())
                        if len(pre_roll) > pre_roll_frames:
                            pre_roll.pop(0)

                    reached_pause = active_frames and silence_frames >= silence_frames_needed
                    reached_limit = active_frames and len(active_frames) >= max_frames
                    if reached_pause or reached_limit:
                        if speech_frames >= min_voice_frames:
                            yield self._write_segment(active_frames, source_rate, sample_rate, output_dir)
                        active_frames = []
                        speech_frames = 0
                        silence_frames = 0
                        self.status_changed.emit("上一段已入队，正在等待下一段语音...")
            finally:
                if recorder is not None:
                    try:
                        recorder.__exit__(None, None, None)
                    except Exception:
                        pass
                self._stream = None

        def _write_segment(
            self,
            frames: list[np.ndarray],
            source_rate: int,
            target_rate: int,
            output_dir: Path,
        ) -> Path:
            audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
            audio = resample_linear(audio, source_rate, target_rate)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            return write_wav_mono(output_dir / f"speech-{stamp}.wav", target_rate, audio)

        def _default_loopback_index(self) -> int | None:
            for device in list_devices():
                if device.is_loopback and device.index is not None:
                    return device.index
            return None

        def _soundcard_loopback_microphone(self, soundcard, device_index: int | None):
            target = self._loopback_base_name(device_index)
            microphones = list(soundcard.all_microphones(include_loopback=True))
            if target:
                for mic in microphones:
                    if self._clean_device_name(getattr(mic, "name", "")) == target:
                        return mic, 48000
                raise RuntimeError(f"Selected loopback device is not available in soundcard backend: {target}")
            for mic in microphones:
                name = self._clean_device_name(getattr(mic, "name", ""))
                if not self._looks_like_microphone(name):
                    return mic, 48000
            if microphones:
                return microphones[0], 48000
            raise RuntimeError("No system audio loopback device found.")

        def _loopback_base_name(self, device_index: int | None) -> str | None:
            if device_index is None:
                return None
            for device in list_devices():
                if device.index == device_index:
                    if not device.is_loopback:
                        raise RuntimeError(
                            f"Selected device index {device_index} is not a loopback device. Re-select a Loopback device in Settings."
                        )
                    return self._clean_device_name(device.name)
            raise RuntimeError(f"Selected audio device index {device_index} no longer exists. Refresh devices in Settings.")

        def _clean_device_name(self, name: str) -> str:
            return re.sub(r"\s*\[Loopback\]\s*$", "", name).strip()

        def _looks_like_microphone(self, name: str) -> bool:
            lowered = name.lower()
            return "microphone" in lowered or "mic" in lowered or name.startswith("麦克风")

    class TextProcessingWorker(QThread):
        """Serialize LLM translation/extraction work in a background queue.

        在后台队列中串行处理大模型翻译与结构化提取。
        """

        processed = Signal(object, object)
        status_changed = Signal(str)
        error = Signal(str)

        def __init__(self, db_path: Path, llm_config: LLMProviderConfig) -> None:
            super().__init__()
            self.db_path = db_path
            self.llm_config = llm_config
            self._queue: Queue[tuple[str, str | None, str, list[str], str, dict[str, str]] | None] = Queue()
            self._stop_requested = False

        def submit(
            self,
            text: str,
            audio_path: str | None,
            callsign: str,
            alternates: list[str],
            target_language: str,
            flight_context: dict[str, str],
        ) -> None:
            self._queue.put((text, audio_path, callsign, alternates, target_language, flight_context))
            self.status_changed.emit(f"已加入翻译队列 {self._queue.qsize()} 条")

        def request_stop(self) -> None:
            self._stop_requested = True
            self._queue.put(None)

        def run(self) -> None:
            store = SessionStore(self.db_path)
            llm_client = LLMClient(self.llm_config)
            while not self._stop_requested:
                job = self._queue.get()
                if job is None:
                    break
                text, audio_path, callsign, alternates, target_language, flight_context = job
                try:
                    self.status_changed.emit(f"正在后台翻译并记录，翻译队列剩余 {self._queue.qsize()} 条")
                    conversation_row, instruction_row = self._process_one(
                        store, llm_client, text, audio_path, callsign, alternates, target_language, flight_context
                    )
                    self.processed.emit(conversation_row, instruction_row)
                except Exception as exc:
                    self.error.emit(str(exc))
                    _delete_temp_audio(audio_path)
                finally:
                    self._queue.task_done()

        def _process_one(
            self,
            store: SessionStore,
            llm_client: LLMClient,
            text: str,
            audio_path: str | None,
            callsign: str,
            alternates: list[str],
            target_language: str,
            flight_context: dict[str, str],
        ) -> tuple[dict[str, object], dict[str, object] | None]:
            if not llm_client.config.api_key:
                raise RuntimeError("未配置大模型 API Key，无法翻译。")
            decision = CallsignGate(callsign, alternates).decide(text)
            marked = llm_client.translate_and_mark(
                text,
                target_language,
                own_callsign=callsign,
                alternates=alternates,
                flight_context=flight_context,
            )
            translation = str(marked["translation"])
            intent = str(marked.get("intent") or "other").strip().lower()
            if intent not in {"clearance", "altitude", "heading", "speed", "frequency", "squawk", "runway", "taxi"}:
                intent = "other"
            instruction = ATCInstruction.model_validate(
                {
                    "callsign": str(marked.get("callsign") or decision.canonical_callsign or callsign),
                    "language": str(marked.get("language") or "en"),
                    "raw_text": text,
                    "translation_zh": translation,
                    "intent": intent,
                    "values": marked.get("values") if isinstance(marked.get("values"), dict) else {},
                    "evidence": marked.get("evidence") if isinstance(marked.get("evidence"), dict) else {},
                    "readback_suggestion": marked.get("readback_suggestion"),
                    "confidence": marked.get("confidence", 0.5),
                    "status": "confirmed" if decision.status == "accepted" else "pending",
                    "audio_path": None,
                }
            )
            is_instruction = bool(marked["is_instruction"]) or instruction.intent.value != "other"
            speaker_kind = str(marked["speaker_kind"])
            speaker_callsign = marked.get("callsign")
            if speaker_callsign:
                instruction.callsign = str(speaker_callsign)
            instruction.translation_zh = translation

            _delete_temp_audio(audio_path)
            conversation_id = store.add_conversation_entry(
                raw_text=text,
                translation=translation,
                speaker_kind=speaker_kind,
                callsign=speaker_callsign,
                is_instruction=is_instruction,
                audio_path=None,
            )
            conversation_row = store.list_conversation_entries(1)[-1]
            conversation_row["id"] = conversation_id

            instruction_row = None
            if is_instruction:
                instruction.audio_path = None
                row_id = store.add_instruction(instruction)
                instruction_row = store.list_instructions(1)[0]
                instruction_row["id"] = row_id
            return conversation_row, instruction_row

    class DependencyInstallWorker(QThread):
        output = Signal(str)
        finished_with_status = Signal(bool)

        def __init__(self, include_cuda: bool = False) -> None:
            super().__init__()
            self.include_cuda = include_cuda

        def run(self) -> None:
            if getattr(sys, "frozen", False):
                self.output.emit("当前是已打包版本，运行依赖已随程序提供，无法在此环境中调用 pip 自动安装。")
                self.output.emit("如需 GPU ASR，请在系统中安装 NVIDIA 驱动/CUDA 运行库，或使用源码版运行安装脚本。")
                self.finished_with_status.emit(False)
                return
            project_root = Path.cwd()
            commands = [
                [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
                [sys.executable, "-m", "pip", "install", "-e", ".[audio,asr,ui]"],
            ]
            if self.include_cuda:
                commands.append([sys.executable, "-m", "pip", "install", "--upgrade", *CUDA_PIP_PACKAGES])
            for command in commands:
                self.output.emit("> " + " ".join(command))
                proc = subprocess.Popen(
                    command,
                    cwd=project_root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    self.output.emit(line.rstrip())
                code = proc.wait()
                if code != 0:
                    self.output.emit(f"Command failed with exit code {code}.")
                    self.finished_with_status.emit(False)
                    return
            self.output.emit("Dependency installation finished.")
            self.finished_with_status.emit(True)

    class CallsignAlternatesWorker(QThread):
        suggested = Signal(object)
        error = Signal(str)

        def __init__(self, llm_config: LLMProviderConfig, callsign: str, existing: list[str]) -> None:
            super().__init__()
            self.llm_config = llm_config
            self.callsign = callsign
            self.existing = existing

        def run(self) -> None:
            try:
                alternates = LLMClient(self.llm_config).suggest_callsign_alternates(self.callsign, self.existing)
                self.suggested.emit(alternates)
            except Exception as exc:
                self.error.emit(str(exc))

    class CleanupWorker(QThread):
        """Periodic runtime cleanup thread.

        定期清理运行期残留文件的后台线程。
        """

        status_changed = Signal(str)

        def __init__(self, config_path: Path) -> None:
            super().__init__()
            self.config_path = config_path
            self._stop_requested = False

        def request_stop(self) -> None:
            self._stop_requested = True

        def run(self) -> None:
            while not self._stop_requested:
                interval = 300
                try:
                    config = load_config(self.config_path)
                    runtime = config.raw.get("runtime", {})
                    if isinstance(runtime, dict):
                        interval = max(60, _to_int(runtime.get("cleanup_interval_seconds", 300), 300))
                    deleted, errors = _cleanup_runtime_files(config)
                    if deleted or errors:
                        self.status_changed.emit(f"自动清理完成：删除 {deleted} 个文件，失败 {errors} 个")
                except Exception as exc:
                    self.status_changed.emit(f"自动清理失败：{exc}")

                for _ in range(interval):
                    if self._stop_requested:
                        break
                    self.msleep(1000)

    class MainWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.config_path = Path(args.config)
            self.config = load_config(self.config_path)
            if args.callsign:
                _nested(self.config.raw, "pilot")["callsign"] = args.callsign
            self.devices: list[AudioDevice] = []
            self.llm_client = LLMClient(_llm_config(self.config))
            self.store = SessionStore(self.config.database_path)
            asr_config = self.config.raw.get("asr", {})
            self.asr = asr_from_config(asr_config if isinstance(asr_config, dict) else {}, require_model=True)
            self.auto_worker: AutoListenWorker | None = None
            self.text_worker: TextProcessingWorker | None = None
            self.dependency_worker: DependencyInstallWorker | None = None
            self.callsign_worker: CallsignAlternatesWorker | None = None
            self.cleanup_worker: CleanupWorker | None = None
            self._applying_endpoint_preset = False

            self.setWindowTitle("模拟飞行空管语音翻译助手")
            self.setMinimumSize(1120, 760)
            self.tabs = QTabWidget()
            self.setCentralWidget(self.tabs)
            self._build_main_tab()
            self._build_settings_tab()
            self._build_dependencies_tab()
            self._build_acknowledgements_tab()
            self._start_text_worker()
            self._start_cleanup_worker()
            self._load_history()
            self.refresh_devices()
            self._refresh_status()

        def _build_main_tab(self) -> None:
            self.status = QLabel()
            self.status.setObjectName("statusLine")

            self.record_seconds = QSpinBox()
            self.record_seconds.setRange(1, 600)
            self.record_seconds.setValue(10)
            self.start_listen_btn = QPushButton("开始自动监听")
            self.stop_listen_btn = QPushButton("停止监听")
            self.stop_listen_btn.setEnabled(False)
            self.record_btn = QPushButton("录音识别")
            self.clear_history_btn = QPushButton("清理历史")
            self.target_language = QComboBox()
            for value, label in TARGET_LANGUAGES.items():
                self.target_language.addItem(label, value)
            self.parse_text = QLineEdit()
            flight = self.config.raw.get("flight", {})
            if not isinstance(flight, dict):
                flight = {}
            self.departure_airport = QLineEdit()
            self.departure_airport.setPlaceholderText("ZBAA")
            self.departure_airport.setMaxLength(8)
            self.departure_airport.setText(str(flight.get("departure_airport", "")))
            self.arrival_airport = QLineEdit()
            self.arrival_airport.setPlaceholderText("ZSPD")
            self.arrival_airport.setMaxLength(8)
            self.arrival_airport.setText(str(flight.get("arrival_airport", "")))
            self.parse_text.setPlaceholderText("输入或粘贴识别文本，例如：Speedbird one two three, turn left heading two seven zero")
            self.parse_btn = QPushButton("解析文本")

            audio_bar = QHBoxLayout()
            self.max_segment_label = QLabel("最长分段秒数")
            self.target_language_label = QLabel("翻译为")
            audio_bar.addWidget(self.max_segment_label)
            audio_bar.addWidget(self.record_seconds)
            audio_bar.addWidget(self.start_listen_btn)
            audio_bar.addWidget(self.stop_listen_btn)
            audio_bar.addWidget(self.record_btn)
            audio_bar.addWidget(self.clear_history_btn)
            audio_bar.addWidget(self.target_language_label)
            audio_bar.addWidget(self.target_language)
            audio_bar.addSpacing(12)
            audio_bar.addWidget(self.parse_text, 1)
            audio_bar.addWidget(self.parse_btn)

            flight_bar = QHBoxLayout()
            flight_bar.addWidget(QLabel("起飞机场"))
            flight_bar.addWidget(self.departure_airport)
            flight_bar.addWidget(QLabel("目标机场"))
            flight_bar.addWidget(self.arrival_airport)
            flight_bar.addStretch(1)

            self.conversation_history = QListWidget()
            self.audio_log = QListWidget()
            for list_widget in [self.conversation_history, self.audio_log]:
                list_widget.setWordWrap(True)
                list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
                list_widget.setTextElideMode(Qt.ElideNone)
                list_widget.setUniformItemSizes(False)
                list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
            self.instruction_detail = QTextEdit()
            self.instruction_detail.setReadOnly(True)
            self.instruction_detail.setLineWrapMode(QTextEdit.WidgetWidth)

            self.history_label = QLabel("历史对话")
            self.instructions_label = QLabel("空管对本机的指令")
            self.history_box = QGroupBox("历史记录")
            history_layout = QVBoxLayout()
            history_layout.addWidget(self.history_label)
            history_layout.addWidget(self.conversation_history, 1)
            self.history_box.setLayout(history_layout)

            self.instruction_box = QGroupBox("空管对本机的指令")
            instruction_layout = QVBoxLayout()
            instruction_layout.addWidget(self.instructions_label)
            instruction_layout.addWidget(self.audio_log, 1)
            self.instruction_box.setLayout(instruction_layout)

            self.detail_label = QLabel("当前指令详情")
            self.prev_instruction_btn = QPushButton("上一条")
            self.next_instruction_btn = QPushButton("下一条")
            self.detail_box = QGroupBox("详情")
            detail_layout = QVBoxLayout()
            detail_header = QHBoxLayout()
            detail_header.addWidget(self.detail_label)
            detail_header.addStretch(1)
            detail_header.addWidget(self.prev_instruction_btn)
            detail_header.addWidget(self.next_instruction_btn)
            detail_layout.addLayout(detail_header)
            detail_layout.addWidget(self.instruction_detail, 1)
            self.detail_box.setLayout(detail_layout)

            self.chat_log = QListWidget()
            self.chat_log.setWordWrap(True)
            self.chat_log.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.chat_log.setTextElideMode(Qt.ElideNone)
            self.chat_log.setUniformItemSizes(False)
            self.chat_input = QTextEdit()
            self.chat_input.setPlaceholderText("直接向大模型提问，或让它解释刚才的 ATC 指令")
            self.chat_input.setFixedHeight(96)
            self.chat_send_btn = QPushButton("发送")

            chat_controls = QHBoxLayout()
            chat_controls.addWidget(self.chat_input, 1)
            chat_controls.addWidget(self.chat_send_btn)

            self.right_box = QGroupBox("大模型对话")
            right_layout = QVBoxLayout()
            right_layout.addWidget(self.chat_log, 2)
            right_layout.addLayout(chat_controls)
            self.right_box.setLayout(right_layout)

            left_splitter = QSplitter(Qt.Vertical)
            left_splitter.addWidget(self.history_box)
            left_splitter.addWidget(self.instruction_box)
            left_splitter.setSizes([520, 260])

            right_splitter = QSplitter(Qt.Vertical)
            right_splitter.addWidget(self.detail_box)
            right_splitter.addWidget(self.right_box)
            right_splitter.setSizes([300, 460])

            splitter = QSplitter(Qt.Horizontal)
            splitter.addWidget(left_splitter)
            splitter.addWidget(right_splitter)
            splitter.setSizes([720, 400])

            root = QWidget()
            layout = QVBoxLayout()
            layout.addWidget(self.status)
            line = QFrame()
            line.setFrameShape(QFrame.HLine)
            layout.addWidget(line)
            layout.addLayout(flight_bar)
            layout.addLayout(audio_bar)
            layout.addWidget(splitter, 1)
            root.setLayout(layout)
            self.tabs.addTab(root, "主界面")

            self.parse_btn.clicked.connect(self.handle_parse_text)
            self.start_listen_btn.clicked.connect(self.start_auto_listen)
            self.stop_listen_btn.clicked.connect(self.stop_auto_listen)
            self.record_btn.clicked.connect(self.handle_record)
            self.clear_history_btn.clicked.connect(self.clear_history)
            self.chat_send_btn.clicked.connect(self.handle_chat)
            self.audio_log.currentItemChanged.connect(self.show_instruction_item)
            self.audio_log.itemDoubleClicked.connect(self.ask_readback_for_instruction)
            self.prev_instruction_btn.clicked.connect(lambda: self._select_relative_instruction(1))
            self.next_instruction_btn.clicked.connect(lambda: self._select_relative_instruction(-1))
            self.departure_airport.editingFinished.connect(self.save_flight_context)
            self.arrival_airport.editingFinished.connect(self.save_flight_context)

        def _build_settings_tab(self) -> None:
            self.ui_language = QComboBox()
            for value, label in UI_LANGUAGES.items():
                self.ui_language.addItem(label, value)

            self.input_device = QComboBox()
            self.loopback_device = QComboBox()
            self.output_device = QComboBox()
            self.refresh_devices_btn = QPushButton("刷新设备")
            self.sample_rate = QSpinBox()
            self.sample_rate.setRange(8000, 96000)
            self.channels = QSpinBox()
            self.channels.setRange(1, 8)
            self.frame_ms = QSpinBox()
            self.frame_ms.setRange(5, 200)
            self.vad_threshold = QLineEdit()
            self.vad_silence_ms = QSpinBox()
            self.vad_silence_ms.setRange(200, 3000)
            self.vad_min_voice_ms = QSpinBox()
            self.vad_min_voice_ms.setRange(80, 2000)
            self.vad_pre_roll_ms = QSpinBox()
            self.vad_pre_roll_ms.setRange(0, 1500)
            self.asr_provider = QComboBox()
            self.asr_provider.addItem("本地 faster-whisper", "local")
            self.asr_provider.addItem("云 ASR 大模型", "cloud")
            self.asr_model_size = QComboBox()
            for value in ["small", "medium", "large-v3"]:
                self.asr_model_size.addItem(value, value)
            self.asr_device = QComboBox()
            self.asr_device.addItem("CPU", "cpu")
            self.asr_device.addItem("NVIDIA GPU / CUDA", "cuda")
            self.asr_compute_type = QComboBox()
            for value in ["int8", "float16", "int8_float16", "float32"]:
                self.asr_compute_type.addItem(value, value)
            self.asr_language = QComboBox()
            self.asr_language.addItem("自动检测", None)
            self.asr_language.addItem("English", "en")
            self.cloud_asr_preset = QComboBox()
            self._add_endpoint_presets(self.cloud_asr_preset, CLOUD_ASR_PRESETS)
            self.cloud_asr_base_url = QLineEdit()
            self.cloud_asr_api_key_env = QLineEdit()
            self.cloud_asr_api_key = QLineEdit()
            self.cloud_asr_api_key.setEchoMode(QLineEdit.Password)
            self.cloud_asr_model = QLineEdit()
            self.cloud_asr_timeout = QSpinBox()
            self.cloud_asr_timeout.setRange(5, 300)
            self.cloud_asr_base_url.setMinimumWidth(360)

            ui_form = QFormLayout()
            self.ui_theme = QComboBox()
            self.ui_theme.addItem("白天模式", "day")
            self.ui_theme.addItem("夜晚模式", "night")
            self.ui_language_row_label = "界面语言"
            ui_form.addRow(self.ui_language_row_label, self.ui_language)
            ui_form.addRow("显示模式", self.ui_theme)
            self.ui_group = QGroupBox("界面")
            self.ui_group.setLayout(ui_form)

            audio_form = QFormLayout()
            audio_form.addRow("输入设备", self.input_device)
            audio_form.addRow("系统回环设备", self.loopback_device)
            audio_form.addRow("输出设备", self.output_device)
            audio_form.addRow("采样率", self.sample_rate)
            audio_form.addRow("声道数", self.channels)
            audio_form.addRow("帧长度 ms", self.frame_ms)
            audio_form.addRow("VAD 阈值", self.vad_threshold)
            audio_form.addRow("句末停顿 ms", self.vad_silence_ms)
            audio_form.addRow("最短语音 ms", self.vad_min_voice_ms)
            audio_form.addRow("预录缓冲 ms", self.vad_pre_roll_ms)
            audio_form.addRow("", self.refresh_devices_btn)
            audio_group = QGroupBox("音频配置")
            audio_group.setLayout(audio_form)

            asr_general_form = QFormLayout()
            asr_general_form.addRow("识别来源", self.asr_provider)
            asr_general_form.addRow("语言", self.asr_language)
            asr_general_group = QGroupBox("ASR 通用")
            asr_general_group.setLayout(asr_general_form)

            local_asr_form = QFormLayout()
            local_asr_form.addRow("模型", self.asr_model_size)
            local_asr_form.addRow("运行设备", self.asr_device)
            local_asr_form.addRow("计算精度", self.asr_compute_type)
            local_asr_group = QGroupBox("本地 ASR")
            local_asr_group.setLayout(local_asr_form)

            cloud_asr_form = QFormLayout()
            cloud_asr_form.addRow("预设", self.cloud_asr_preset)
            cloud_asr_form.addRow("Base URL", self.cloud_asr_base_url)
            cloud_asr_form.addRow("API Key 环境变量", self.cloud_asr_api_key_env)
            cloud_asr_form.addRow("API Key", self.cloud_asr_api_key)
            cloud_asr_form.addRow("模型", self.cloud_asr_model)
            cloud_asr_form.addRow("超时秒数", self.cloud_asr_timeout)
            cloud_asr_group = QGroupBox("云 ASR")
            cloud_asr_group.setLayout(cloud_asr_form)

            self.callsign = QLineEdit()
            self.alternates = QTextEdit()
            self.alternates.setFixedHeight(88)
            self.suggest_alternates_btn = QPushButton("大模型补充读法")
            pilot_form = QFormLayout()
            pilot_form.addRow("本机呼号", self.callsign)
            pilot_form.addRow("常见读法", self.alternates)
            pilot_form.addRow("", self.suggest_alternates_btn)
            pilot_group = QGroupBox("飞行员配置")
            pilot_group.setLayout(pilot_form)

            self.llm_provider = QLineEdit()
            self.llm_preset = QComboBox()
            self._add_endpoint_presets(self.llm_preset, LLM_PRESETS)
            self.llm_base_url = QLineEdit()
            self.llm_base_url.setMinimumWidth(360)
            self.llm_api_key_env = QLineEdit()
            self.llm_api_key = QLineEdit()
            self.llm_api_key.setEchoMode(QLineEdit.Password)
            self.llm_model = QLineEdit()
            self.llm_timeout = QSpinBox()
            self.llm_timeout.setRange(1, 120)
            self.translation_prompt_editor = QTextEdit()
            self.translation_prompt_editor.setFixedHeight(150)
            self.translation_prompt_editor.setPlaceholderText("翻译/结构化专用提示词")
            llm_form = QFormLayout()
            llm_form.addRow("预设", self.llm_preset)
            llm_form.addRow("服务商", self.llm_provider)
            llm_form.addRow("Base URL", self.llm_base_url)
            llm_form.addRow("API Key 环境变量", self.llm_api_key_env)
            llm_form.addRow("API Key", self.llm_api_key)
            llm_form.addRow("模型", self.llm_model)
            llm_form.addRow("超时秒数", self.llm_timeout)
            llm_form.addRow("翻译提示词", self.translation_prompt_editor)
            llm_group = QGroupBox("翻译大模型")
            llm_group.setLayout(llm_form)

            self.chat_llm_provider = QLineEdit()
            self.chat_llm_preset = QComboBox()
            self._add_endpoint_presets(self.chat_llm_preset, LLM_PRESETS)
            self.chat_llm_base_url = QLineEdit()
            self.chat_llm_base_url.setMinimumWidth(360)
            self.chat_llm_api_key_env = QLineEdit()
            self.chat_llm_api_key = QLineEdit()
            self.chat_llm_api_key.setEchoMode(QLineEdit.Password)
            self.chat_llm_model = QLineEdit()
            self.chat_llm_timeout = QSpinBox()
            self.chat_llm_timeout.setRange(1, 120)
            self.chat_prompt_editor = QTextEdit()
            self.chat_prompt_editor.setFixedHeight(120)
            self.chat_prompt_editor.setPlaceholderText("右侧对话专用提示词")
            chat_llm_form = QFormLayout()
            chat_llm_form.addRow("预设", self.chat_llm_preset)
            chat_llm_form.addRow("服务商", self.chat_llm_provider)
            chat_llm_form.addRow("Base URL", self.chat_llm_base_url)
            chat_llm_form.addRow("API Key 环境变量", self.chat_llm_api_key_env)
            chat_llm_form.addRow("API Key", self.chat_llm_api_key)
            chat_llm_form.addRow("模型", self.chat_llm_model)
            chat_llm_form.addRow("超时秒数", self.chat_llm_timeout)
            chat_llm_form.addRow("对话提示词", self.chat_prompt_editor)
            chat_llm_group = QGroupBox("对话大模型")
            chat_llm_group.setLayout(chat_llm_form)

            self.save_btn = QPushButton("保存设置")
            self.reload_btn = QPushButton("重新载入")
            self.reset_defaults_btn = QPushButton("恢复默认设置")
            self.model_config_help_btn = QPushButton("配置教程")
            buttons = QHBoxLayout()
            buttons.addWidget(self.model_config_help_btn)
            buttons.addStretch(1)
            buttons.addWidget(self.reset_defaults_btn)
            buttons.addWidget(self.reload_btn)
            buttons.addWidget(self.save_btn)

            content = QWidget()
            content_layout = QVBoxLayout()
            content_layout.setContentsMargins(12, 12, 12, 12)
            content_layout.setSpacing(10)
            for group in (
                self.ui_group,
                audio_group,
                pilot_group,
                asr_general_group,
                local_asr_group,
                cloud_asr_group,
                llm_group,
                chat_llm_group,
            ):
                content_layout.addWidget(group)
            content_layout.addStretch(1)
            content.setLayout(content_layout)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(content)
            root = QWidget()
            layout = QVBoxLayout()
            layout.addWidget(scroll, 1)
            layout.addLayout(buttons)
            root.setLayout(layout)
            self.tabs.addTab(root, "设置")

            self.refresh_devices_btn.clicked.connect(self.refresh_devices)
            self.save_btn.clicked.connect(self.save_settings)
            self.reload_btn.clicked.connect(self.reload_settings)
            self.reset_defaults_btn.clicked.connect(self.reset_settings_to_defaults)
            self.ui_language.currentIndexChanged.connect(self._apply_ui_language)
            self.ui_theme.currentIndexChanged.connect(self.apply_theme)
            self.asr_provider.currentIndexChanged.connect(self._sync_asr_provider_controls)
            self.suggest_alternates_btn.clicked.connect(self.suggest_callsign_alternates)
            self.cloud_asr_preset.currentIndexChanged.connect(
                lambda: self._apply_endpoint_preset(
                    self.cloud_asr_preset,
                    self.cloud_asr_base_url,
                    self.cloud_asr_api_key_env,
                    self.cloud_asr_model,
                )
            )
            self.llm_preset.currentIndexChanged.connect(
                lambda: self._apply_endpoint_preset(
                    self.llm_preset,
                    self.llm_base_url,
                    self.llm_api_key_env,
                    self.llm_model,
                    self.llm_provider,
                )
            )
            self.chat_llm_preset.currentIndexChanged.connect(
                lambda: self._apply_endpoint_preset(
                    self.chat_llm_preset,
                    self.chat_llm_base_url,
                    self.chat_llm_api_key_env,
                    self.chat_llm_model,
                    self.chat_llm_provider,
                )
            )
            self.model_config_help_btn.clicked.connect(self.show_model_config_help)
            for widget in [
                self.cloud_asr_base_url,
                self.cloud_asr_api_key_env,
                self.cloud_asr_model,
            ]:
                widget.textEdited.connect(lambda _text, combo=self.cloud_asr_preset: self._mark_endpoint_custom(combo))
            for widget in [
                self.llm_provider,
                self.llm_base_url,
                self.llm_api_key_env,
                self.llm_model,
            ]:
                widget.textEdited.connect(lambda _text, combo=self.llm_preset: self._mark_endpoint_custom(combo))
            for widget in [
                self.chat_llm_provider,
                self.chat_llm_base_url,
                self.chat_llm_api_key_env,
                self.chat_llm_model,
            ]:
                widget.textEdited.connect(lambda _text, combo=self.chat_llm_preset: self._mark_endpoint_custom(combo))
            self._populate_settings()

        def _add_endpoint_presets(self, combo: QComboBox, presets: list[dict[str, str]]) -> None:
            combo.clear()
            combo.addItem("自定义", None)
            for preset in presets:
                combo.addItem(preset["label"], preset)

        def _apply_endpoint_preset(
            self,
            combo: QComboBox,
            base_url: QLineEdit,
            api_key_env: QLineEdit,
            model: QLineEdit,
            provider: QLineEdit | None = None,
        ) -> None:
            preset = combo.currentData()
            if not isinstance(preset, dict):
                return
            self._applying_endpoint_preset = True
            try:
                if provider is not None:
                    provider.setText(str(preset.get("provider", "openai-compatible")))
                base_url.setText(str(preset.get("base_url", "")))
                api_key_env.setText(str(preset.get("api_key_env", "")))
                model.setText(str(preset.get("model", "")))
            finally:
                self._applying_endpoint_preset = False

        def _mark_endpoint_custom(self, combo: QComboBox) -> None:
            if self._applying_endpoint_preset:
                return
            if isinstance(combo.currentData(), dict):
                combo.setCurrentIndex(0)

        def _select_endpoint_preset(
            self,
            combo: QComboBox,
            base_url: str,
            api_key_env: str,
            model: str,
            provider: str | None = None,
        ) -> None:
            normalized = {
                "base_url": base_url.strip().rstrip("/"),
                "api_key_env": api_key_env.strip(),
                "model": model.strip(),
            }
            if provider is not None:
                normalized["provider"] = provider.strip()
            for idx in range(1, combo.count()):
                preset = combo.itemData(idx)
                if not isinstance(preset, dict):
                    continue
                preset_values = {
                    "base_url": str(preset.get("base_url", "")).strip().rstrip("/"),
                    "api_key_env": str(preset.get("api_key_env", "")).strip(),
                    "model": str(preset.get("model", "")).strip(),
                }
                if provider is not None:
                    preset_values["provider"] = str(preset.get("provider", "")).strip()
                if preset_values == normalized:
                    combo.setCurrentIndex(idx)
                    return
            combo.setCurrentIndex(0)

        def show_model_config_help(self) -> None:
            QMessageBox.information(self, "云 ASR / 大模型配置教程", MODEL_CONFIG_GUIDE)

        def _build_dependencies_tab(self) -> None:
            self.dependency_list = QListWidget()
            self.dependency_log = QTextEdit()
            self.dependency_log.setReadOnly(True)
            self.dependency_progress = QProgressBar()
            self.dependency_progress.setRange(0, 1)
            self.dependency_progress.setValue(0)
            self.dependency_refresh_btn = QPushButton("刷新检测")
            self.dependency_install_btn = QPushButton("自动安装")
            self.cuda_install_btn = QPushButton("安装 CUDA 运行库")

            controls = QHBoxLayout()
            controls.addWidget(self.dependency_refresh_btn)
            controls.addWidget(self.dependency_install_btn)
            controls.addWidget(self.cuda_install_btn)
            controls.addStretch(1)

            root = QWidget()
            layout = QVBoxLayout()
            layout.addLayout(controls)
            layout.addWidget(self.dependency_progress)
            layout.addWidget(QLabel("依赖状态"))
            layout.addWidget(self.dependency_list, 1)
            layout.addWidget(QLabel("安装进度"))
            layout.addWidget(self.dependency_log, 2)
            root.setLayout(layout)
            self.tabs.addTab(root, "依赖安装")

            self.dependency_refresh_btn.clicked.connect(self.refresh_dependency_status)
            self.dependency_install_btn.clicked.connect(self.install_dependencies)
            self.cuda_install_btn.clicked.connect(self.install_cuda_dependencies)
            self.refresh_dependency_status()

        def _build_acknowledgements_tab(self) -> None:
            acknowledgements = QTextEdit()
            acknowledgements.setReadOnly(True)
            acknowledgements.setLineWrapMode(QTextEdit.WidgetWidth)
            acknowledgements.setMarkdown(ACKNOWLEDGEMENTS_MARKDOWN)

            root = QWidget()
            layout = QVBoxLayout()
            layout.addWidget(acknowledgements, 1)
            root.setLayout(layout)
            self.tabs.addTab(root, "开源致谢")

        def _load_history(self) -> None:
            for row in self.store.list_conversation_entries(200):
                self._add_conversation_row(row)
            for row in reversed(self.store.list_instructions(100)):
                if self._is_own_instruction(row):
                    self._add_instruction_row(row)
            for msg in self.store.list_chat_messages(100):
                self._add_chat_row(str(msg["role"]), str(msg["content"]))

        def _start_text_worker(self) -> None:
            self._stop_text_worker()
            self.text_worker = TextProcessingWorker(self.config.database_path, _llm_config(self.config))
            self.text_worker.processed.connect(self._handle_processed_transcription)
            self.text_worker.status_changed.connect(self._set_listen_status)
            self.text_worker.error.connect(self._handle_processing_error)
            self.text_worker.start()

        def _stop_text_worker(self) -> None:
            if self.text_worker and self.text_worker.isRunning():
                self.text_worker.request_stop()
                self.text_worker.wait(2000)
            self.text_worker = None

        def _start_cleanup_worker(self) -> None:
            self._stop_cleanup_worker()
            self.cleanup_worker = CleanupWorker(self.config_path)
            self.cleanup_worker.status_changed.connect(self._set_listen_status)
            self.cleanup_worker.start()

        def _stop_cleanup_worker(self) -> None:
            if self.cleanup_worker and self.cleanup_worker.isRunning():
                self.cleanup_worker.request_stop()
                self.cleanup_worker.wait(3000)
            self.cleanup_worker = None

        def _handle_processed_transcription(
            self, conversation_row: dict[str, object], instruction_row: dict[str, object] | None
        ) -> None:
            self._add_conversation_row(conversation_row, select=True)
            if instruction_row and self._is_own_instruction(instruction_row):
                self._add_instruction_row(instruction_row, select=True)

        def _handle_processing_error(self, message: str) -> None:
            self.status.setText(f"后台翻译失败: {message} | {self._status_summary()}")

        def _require_llm_ready(self) -> bool:
            if self.llm_client.config.api_key:
                return True
            QMessageBox.warning(self, "大模型未配置", "请先在设置中填写并保存大模型 API Key，否则软件无法翻译和记录。")
            self.status.setText(f"未配置大模型 API Key，无法使用翻译功能 | {self._status_summary()}")
            return False

        def refresh_dependency_status(self) -> None:
            self.dependency_list.clear()
            for module, (package, purpose) in RUNTIME_DEPENDENCIES.items():
                installed = importlib.util.find_spec(module) is not None
                status = "已安装" if installed else "未安装"
                item = QListWidgetItem(f"{status} | {package} | {module} | {purpose}")
                item.setForeground(QColor("#15803d") if installed else QColor("#b91c1c"))
                self.dependency_list.addItem(item)
            for name, installed, detail in _cuda_status_lines():
                status = "GPU 可用" if installed else "GPU 缺失"
                item = QListWidgetItem(f"{status} | {name} | {detail}")
                item.setForeground(QColor("#15803d") if installed else QColor("#b91c1c"))
                self.dependency_list.addItem(item)
            if _cuda_ready():
                self.dependency_list.addItem("CUDA 检测通过。可在设置中把 ASR 运行设备改为 NVIDIA GPU / CUDA，计算精度建议 float16。")
            else:
                self.dependency_list.addItem("CUDA 未完全可用。先安装/更新 NVIDIA 驱动，再使用本页按钮安装 CUDA/cuDNN Python 运行库。")

        def install_dependencies(self) -> None:
            self._install_dependencies(include_cuda=False)

        def install_cuda_dependencies(self) -> None:
            self._install_dependencies(include_cuda=True)

        def _install_dependencies(self, include_cuda: bool) -> None:
            if self.dependency_worker and self.dependency_worker.isRunning():
                return
            self.dependency_log.clear()
            self.dependency_log.append("开始安装/修复 CUDA 运行依赖..." if include_cuda else "开始安装/修复运行依赖...")
            self.dependency_progress.setRange(0, 0)
            self.dependency_install_btn.setEnabled(False)
            self.cuda_install_btn.setEnabled(False)
            self.dependency_refresh_btn.setEnabled(False)
            self.dependency_worker = DependencyInstallWorker(include_cuda=include_cuda)
            self.dependency_worker.output.connect(self._append_dependency_output)
            self.dependency_worker.finished_with_status.connect(self._finish_dependency_install)
            self.dependency_worker.start()

        def _append_dependency_output(self, line: str) -> None:
            self.dependency_log.append(line)
            self.dependency_log.verticalScrollBar().setValue(self.dependency_log.verticalScrollBar().maximum())

        def _finish_dependency_install(self, success: bool) -> None:
            self.dependency_progress.setRange(0, 1)
            self.dependency_progress.setValue(1 if success else 0)
            self.dependency_install_btn.setEnabled(True)
            self.cuda_install_btn.setEnabled(True)
            self.dependency_refresh_btn.setEnabled(True)
            self.refresh_dependency_status()
            self.dependency_log.append("安装完成。" if success else "安装失败，请查看上方日志。")

        def suggest_callsign_alternates(self) -> None:
            if self.callsign_worker and self.callsign_worker.isRunning():
                return
            callsign = self.callsign.text().strip()
            if not callsign:
                QMessageBox.warning(self, "本机呼号", "请先填写本机呼号。")
                return
            llm_config = _llm_config(self.config)
            api_key = self.llm_api_key.text().strip()
            api_key_env = self.llm_api_key_env.text().strip() or llm_config.api_key_env
            if api_key:
                llm_config = LLMProviderConfig(
                    provider=self.llm_provider.text().strip() or llm_config.provider,
                    base_url=self.llm_base_url.text().strip() or llm_config.base_url,
                    api_key_env=api_key_env,
                    model=self.llm_model.text().strip() or llm_config.model,
                    timeout_seconds=self.llm_timeout.value(),
                    api_key_value=api_key,
                    system_prompt=self.translation_prompt_editor.toPlainText().strip() or DEFAULT_PROMPT,
                )
            if not llm_config.api_key:
                QMessageBox.warning(self, "大模型未配置", "请先填写并保存大模型 API Key，或在 API Key 输入框中临时填写。")
                return
            existing = [line.strip() for line in self.alternates.toPlainText().splitlines() if line.strip()]
            self.alternates.clear()
            self.suggest_alternates_btn.setEnabled(False)
            self.suggest_alternates_btn.setText("补充中...")
            self.callsign_worker = CallsignAlternatesWorker(llm_config, callsign, existing)
            self.callsign_worker.suggested.connect(self._apply_suggested_callsign_alternates)
            self.callsign_worker.error.connect(self._handle_callsign_alternates_error)
            self.callsign_worker.finished.connect(self._finish_callsign_alternates)
            self.callsign_worker.start()

        def _apply_suggested_callsign_alternates(self, alternates: object) -> None:
            values = [str(item).strip() for item in alternates] if isinstance(alternates, list) else []
            self.alternates.clear()
            self.alternates.setPlainText("\n".join([value for value in values if value][:10]))
            self.status.setText(f"已用大模型补充本机呼号常见读法 | {self._status_summary()}")

        def _handle_callsign_alternates_error(self, message: str) -> None:
            QMessageBox.warning(self, "常见读法补充失败", message)

        def _finish_callsign_alternates(self) -> None:
            self.suggest_alternates_btn.setEnabled(True)
            self.suggest_alternates_btn.setText("大模型补充读法")

        def _populate_settings(self) -> None:
            audio = self.config.raw.get("audio", {})
            pilot = self.config.raw.get("pilot", {})
            llm = self.config.raw.get("llm", {})
            chat_llm = self.config.raw.get("chat_llm", {})
            ui = self.config.raw.get("ui", {})
            translation = self.config.raw.get("translation", {})
            asr = self.config.raw.get("asr", {})
            if not isinstance(audio, dict):
                audio = {}
            if not isinstance(pilot, dict):
                pilot = {}
            if not isinstance(llm, dict):
                llm = {}
            if not isinstance(chat_llm, dict):
                chat_llm = {}
            if not isinstance(ui, dict):
                ui = {}
            if not isinstance(translation, dict):
                translation = {}
            if not isinstance(asr, dict):
                asr = {}
            self._set_combo_value(self.ui_language, ui.get("language", "zh-CN"))
            self._set_combo_value(self.ui_theme, ui.get("theme", "day"))
            self._set_combo_value(self.target_language, translation.get("target_language", "Chinese"))
            cloud_asr = asr.get("cloud", {})
            if not isinstance(cloud_asr, dict):
                cloud_asr = {}
            self._set_combo_value(self.asr_provider, asr.get("provider", "local"))
            self._set_combo_value(self.asr_model_size, asr.get("model_size", "medium"))
            self._set_combo_value(self.asr_device, asr.get("device", "cpu"))
            self._set_combo_value(self.asr_compute_type, asr.get("compute_type", "int8"))
            self._set_combo_value(self.asr_language, asr.get("language"))
            self.cloud_asr_base_url.setText(
                str(cloud_asr.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
            )
            self.cloud_asr_api_key_env.setText(str(cloud_asr.get("api_key_env", "DASHSCOPE_API_KEY")))
            self.cloud_asr_api_key.setText(str(cloud_asr.get("api_key", "")))
            self.cloud_asr_model.setText(str(cloud_asr.get("model", "qwen3-asr-flash")))
            self.cloud_asr_timeout.setValue(_to_int(cloud_asr.get("timeout_seconds", 60), 60))
            self._select_endpoint_preset(
                self.cloud_asr_preset,
                self.cloud_asr_base_url.text(),
                self.cloud_asr_api_key_env.text(),
                self.cloud_asr_model.text(),
            )
            self.sample_rate.setValue(_to_int(audio.get("sample_rate", 16000), 16000))
            self.channels.setValue(_to_int(audio.get("channels", 1), 1))
            self.frame_ms.setValue(_to_int(audio.get("frame_ms", 20), 20))
            self.vad_threshold.setText(str(audio.get("vad_threshold", 0.012)))
            self.vad_silence_ms.setValue(_to_int(audio.get("vad_silence_ms", 650), 650))
            self.vad_min_voice_ms.setValue(_to_int(audio.get("vad_min_voice_ms", 180), 180))
            self.vad_pre_roll_ms.setValue(_to_int(audio.get("vad_pre_roll_ms", 250), 250))
            self.callsign.setText(str(pilot.get("callsign", "BAW123")))
            alternates = pilot.get("alternate_callsigns", [])
            if isinstance(alternates, list):
                self.alternates.setPlainText("\n".join(str(item) for item in alternates))
            self.llm_provider.setText(str(llm.get("provider", "deepseek")))
            self.llm_base_url.setText(str(llm.get("base_url", "https://api.deepseek.com")))
            self.llm_api_key_env.setText(str(llm.get("api_key_env", "DEEPSEEK_API_KEY")))
            self.llm_api_key.setText(str(llm.get("api_key", "")))
            self.llm_model.setText(str(llm.get("model", "deepseek-chat")))
            self.llm_timeout.setValue(_to_int(llm.get("timeout_seconds", 10), 10))
            self.translation_prompt_editor.setPlainText(str(llm.get("system_prompt", DEFAULT_PROMPT)))
            self._select_endpoint_preset(
                self.llm_preset,
                self.llm_base_url.text(),
                self.llm_api_key_env.text(),
                self.llm_model.text(),
                self.llm_provider.text(),
            )
            chat_fallback = {**llm, **chat_llm}
            self.chat_llm_provider.setText(str(chat_fallback.get("provider", "deepseek")))
            self.chat_llm_base_url.setText(str(chat_fallback.get("base_url", "https://api.deepseek.com")))
            self.chat_llm_api_key_env.setText(str(chat_fallback.get("api_key_env", "DEEPSEEK_API_KEY")))
            self.chat_llm_api_key.setText(str(chat_llm.get("api_key", "")))
            self.chat_llm_model.setText(str(chat_fallback.get("model", "deepseek-chat")))
            self.chat_llm_timeout.setValue(_to_int(chat_fallback.get("timeout_seconds", 10), 10))
            self.chat_prompt_editor.setPlainText(str(chat_llm.get("system_prompt", DEFAULT_CHAT_PROMPT)))
            self._select_endpoint_preset(
                self.chat_llm_preset,
                self.chat_llm_base_url.text(),
                self.chat_llm_api_key_env.text(),
                self.chat_llm_model.text(),
                self.chat_llm_provider.text(),
            )
            self._sync_asr_provider_controls()
            self._apply_ui_language()
            self.apply_theme()

        def _sync_asr_provider_controls(self) -> None:
            is_cloud = self.asr_provider.currentData() == "cloud"
            for widget in [self.asr_model_size, self.asr_device, self.asr_compute_type]:
                widget.setEnabled(not is_cloud)
            for widget in [
                self.cloud_asr_preset,
                self.cloud_asr_base_url,
                self.cloud_asr_api_key_env,
                self.cloud_asr_api_key,
                self.cloud_asr_model,
                self.cloud_asr_timeout,
            ]:
                widget.setEnabled(is_cloud)

        def refresh_devices(self) -> None:
            try:
                self.devices = list_devices()
            except Exception as exc:
                self.devices = []
                QMessageBox.warning(self, "音频设备", f"读取音频设备失败：{exc}")
            for combo in [self.input_device, self.loopback_device, self.output_device]:
                combo.clear()
                combo.addItem("自动", None)
            for device in self.devices:
                label = self._device_label(device)
                if device.kind == "input":
                    self.input_device.addItem(label, device.index)
                    if device.is_loopback:
                        self.loopback_device.addItem(label, device.index)
                if device.kind == "output":
                    self.output_device.addItem(label, device.index)
            self._select_configured_devices()

        def _select_configured_devices(self) -> None:
            audio = self.config.raw.get("audio", {})
            if not isinstance(audio, dict):
                audio = {}
            self._set_combo_value(self.input_device, audio.get("input_device"))
            self._set_combo_value(self.loopback_device, audio.get("loopback_device"))
            tts = self.config.raw.get("tts", {})
            if isinstance(tts, dict):
                self._set_combo_value(self.output_device, tts.get("output_device"))

        def _set_combo_value(self, combo: QComboBox, value: object) -> None:
            if value is None:
                combo.setCurrentIndex(0)
                return
            for idx in range(combo.count()):
                if combo.itemData(idx) == value:
                    combo.setCurrentIndex(idx)
                    return

        def _flight_context_from_ui(self) -> dict[str, str]:
            return {
                "departure_airport": self.departure_airport.text().strip().upper(),
                "arrival_airport": self.arrival_airport.text().strip().upper(),
            }

        def save_flight_context(self) -> None:
            flight = _nested(self.config.raw, "flight")
            context = self._flight_context_from_ui()
            flight["departure_airport"] = context["departure_airport"]
            flight["arrival_airport"] = context["arrival_airport"]
            self.departure_airport.setText(context["departure_airport"])
            self.arrival_airport.setText(context["arrival_airport"])
            save_config(self.config, self.config_path)
            self._refresh_status()

        def _device_label(self, device: AudioDevice) -> str:
            tags = [device.kind]
            if device.is_loopback:
                tags.append("loopback")
            if device.host_api:
                tags.append(device.host_api)
            index = "-" if device.index is None else device.index
            return f"{index} | {'/'.join(tags)} | {device.name}"

        def save_settings(self) -> None:
            audio = _nested(self.config.raw, "audio")
            pilot = _nested(self.config.raw, "pilot")
            llm = _nested(self.config.raw, "llm")
            chat_llm = _nested(self.config.raw, "chat_llm")
            tts = _nested(self.config.raw, "tts")
            ui = _nested(self.config.raw, "ui")
            translation = _nested(self.config.raw, "translation")
            flight = _nested(self.config.raw, "flight")
            asr = _nested(self.config.raw, "asr")
            ui["language"] = self.ui_language.currentData() or "zh-CN"
            ui["theme"] = self.ui_theme.currentData() or "day"
            translation["target_language"] = self.target_language.currentData() or "Chinese"
            flight_context = self._flight_context_from_ui()
            flight["departure_airport"] = flight_context["departure_airport"]
            flight["arrival_airport"] = flight_context["arrival_airport"]
            cloud_asr = _nested(asr, "cloud")
            asr["provider"] = self.asr_provider.currentData() or "local"
            asr["model_size"] = self.asr_model_size.currentData() or "medium"
            asr["device"] = self.asr_device.currentData() or "cpu"
            asr["compute_type"] = self.asr_compute_type.currentData() or "int8"
            asr["language"] = self.asr_language.currentData()
            cloud_asr["base_url"] = self.cloud_asr_base_url.text().strip() or "https://dashscope.aliyuncs.com/compatible-mode/v1"
            cloud_asr["api_key_env"] = self.cloud_asr_api_key_env.text().strip() or "DASHSCOPE_API_KEY"
            cloud_asr["model"] = self.cloud_asr_model.text().strip() or "qwen3-asr-flash"
            cloud_asr["timeout_seconds"] = self.cloud_asr_timeout.value()
            if self.cloud_asr_api_key.text().strip():
                cloud_asr["api_key"] = self.cloud_asr_api_key.text().strip()
                os.environ[cloud_asr["api_key_env"]] = self.cloud_asr_api_key.text().strip()
            else:
                cloud_asr.pop("api_key", None)
            audio["input_device"] = self.input_device.currentData()
            audio["loopback_device"] = self.loopback_device.currentData()
            audio["sample_rate"] = self.sample_rate.value()
            audio["channels"] = self.channels.value()
            audio["frame_ms"] = self.frame_ms.value()
            audio["vad_threshold"] = _to_float(self.vad_threshold.text(), 0.012)
            audio["vad_silence_ms"] = self.vad_silence_ms.value()
            audio["vad_min_voice_ms"] = self.vad_min_voice_ms.value()
            audio["vad_pre_roll_ms"] = self.vad_pre_roll_ms.value()
            tts["output_device"] = self.output_device.currentData()
            pilot["callsign"] = self.callsign.text().strip() or "BAW123"
            pilot["alternate_callsigns"] = [
                line.strip() for line in self.alternates.toPlainText().splitlines() if line.strip()
            ]
            llm["provider"] = self.llm_provider.text().strip() or "openai-compatible"
            llm["base_url"] = self.llm_base_url.text().strip()
            llm["api_key_env"] = self.llm_api_key_env.text().strip() or "LLM_API_KEY"
            llm["model"] = self.llm_model.text().strip()
            llm["timeout_seconds"] = self.llm_timeout.value()
            llm["system_prompt"] = self.translation_prompt_editor.toPlainText().strip() or DEFAULT_PROMPT
            if self.llm_api_key.text().strip():
                llm["api_key"] = self.llm_api_key.text().strip()
                os.environ[llm["api_key_env"]] = self.llm_api_key.text().strip()
            else:
                llm.pop("api_key", None)
            chat_llm["provider"] = self.chat_llm_provider.text().strip() or "openai-compatible"
            chat_llm["base_url"] = self.chat_llm_base_url.text().strip()
            chat_llm["api_key_env"] = self.chat_llm_api_key_env.text().strip() or "LLM_API_KEY"
            chat_llm["model"] = self.chat_llm_model.text().strip()
            chat_llm["timeout_seconds"] = self.chat_llm_timeout.value()
            chat_llm["system_prompt"] = self.chat_prompt_editor.toPlainText().strip() or DEFAULT_CHAT_PROMPT
            if self.chat_llm_api_key.text().strip():
                chat_llm["api_key"] = self.chat_llm_api_key.text().strip()
                os.environ[chat_llm["api_key_env"]] = self.chat_llm_api_key.text().strip()
            else:
                chat_llm.pop("api_key", None)
            path = save_config(self.config, self.config_path)
            self.llm_client = LLMClient(_llm_config(self.config))
            self.asr = asr_from_config(asr, require_model=True)
            self.store = SessionStore(self.config.database_path)
            self._start_text_worker()
            self._refresh_status()
            QMessageBox.information(self, "设置", f"已保存到 {path}")

        def _current_model_endpoint_settings(self) -> dict[str, dict[str, str]]:
            asr = self.config.raw.get("asr", {})
            if not isinstance(asr, dict):
                asr = {}
            cloud_asr = asr.get("cloud", {})
            if not isinstance(cloud_asr, dict):
                cloud_asr = {}
            llm = self.config.raw.get("llm", {})
            if not isinstance(llm, dict):
                llm = {}
            chat_llm = self.config.raw.get("chat_llm", {})
            if not isinstance(chat_llm, dict):
                chat_llm = {}

            def current_or_config(widget: QLineEdit, config: dict[str, Any], key: str) -> str:
                return widget.text().strip() or str(config.get(key, "") or "").strip()

            return {
                "cloud_asr": {
                    "base_url": current_or_config(self.cloud_asr_base_url, cloud_asr, "base_url"),
                    "api_key_env": current_or_config(self.cloud_asr_api_key_env, cloud_asr, "api_key_env"),
                    "api_key": current_or_config(self.cloud_asr_api_key, cloud_asr, "api_key"),
                    "model": current_or_config(self.cloud_asr_model, cloud_asr, "model"),
                },
                "llm": {
                    "base_url": current_or_config(self.llm_base_url, llm, "base_url"),
                    "api_key_env": current_or_config(self.llm_api_key_env, llm, "api_key_env"),
                    "api_key": current_or_config(self.llm_api_key, llm, "api_key"),
                    "model": current_or_config(self.llm_model, llm, "model"),
                },
                "chat_llm": {
                    "base_url": current_or_config(self.chat_llm_base_url, chat_llm, "base_url"),
                    "api_key_env": current_or_config(self.chat_llm_api_key_env, chat_llm, "api_key_env"),
                    "api_key": current_or_config(self.chat_llm_api_key, chat_llm, "api_key"),
                    "model": current_or_config(self.chat_llm_model, chat_llm, "model"),
                },
            }

        def _apply_model_endpoint_settings(
            self, raw: dict[str, Any], endpoints: dict[str, dict[str, str]]
        ) -> None:
            cloud = _nested(_nested(raw, "asr"), "cloud")
            for key, value in endpoints.get("cloud_asr", {}).items():
                if value:
                    cloud[key] = value
                elif key == "api_key":
                    cloud.pop(key, None)

            llm = _nested(raw, "llm")
            for key, value in endpoints.get("llm", {}).items():
                if value:
                    llm[key] = value
                elif key == "api_key":
                    llm.pop(key, None)

            chat_llm = _nested(raw, "chat_llm")
            for key, value in endpoints.get("chat_llm", {}).items():
                if value:
                    chat_llm[key] = value
                elif key == "api_key":
                    chat_llm.pop(key, None)

        def reset_settings_to_defaults(self) -> None:
            reply = QMessageBox.question(
                self,
                "恢复默认设置",
                "将恢复推荐默认设置，但保留云 ASR、翻译大模型和对话大模型的 URL、API Key 环境变量、API Key 与模型名。是否继续？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

            endpoints = self._current_model_endpoint_settings()
            defaults = copy.deepcopy(load_config("settings.example.yaml").raw)
            self._apply_model_endpoint_settings(defaults, endpoints)
            self.config = AppConfig(defaults)
            path = save_config(self.config, self.config_path)

            self.llm_client = LLMClient(_llm_config(self.config))
            asr_config = self.config.raw.get("asr", {})
            self.asr = asr_from_config(asr_config if isinstance(asr_config, dict) else {}, require_model=True)
            self.store = SessionStore(self.config.database_path)
            self._start_text_worker()
            self._start_cleanup_worker()
            self._populate_settings()
            self.refresh_devices()
            self._refresh_status()
            QMessageBox.information(self, "恢复默认设置", f"已恢复推荐默认设置并保存到 {path}")

        def reload_settings(self) -> None:
            self.config = load_config(self.config_path)
            self.llm_client = LLMClient(_llm_config(self.config))
            asr_config = self.config.raw.get("asr", {})
            self.asr = asr_from_config(asr_config if isinstance(asr_config, dict) else {}, require_model=True)
            self.store = SessionStore(self.config.database_path)
            self._start_text_worker()
            self._populate_settings()
            flight = self.config.raw.get("flight", {})
            if not isinstance(flight, dict):
                flight = {}
            self.departure_airport.setText(str(flight.get("departure_airport", "")))
            self.arrival_airport.setText(str(flight.get("arrival_airport", "")))
            self.refresh_devices()
            self._refresh_status()

        def handle_parse_text(self) -> None:
            if not self._require_llm_ready():
                return
            text = self.parse_text.text().strip()
            if not text:
                return
            self._process_transcription(text, None)
            self.parse_text.clear()

        def start_auto_listen(self) -> None:
            if self.auto_worker and self.auto_worker.isRunning():
                return
            if not self._require_llm_ready():
                return
            audio = self.config.raw.get("audio", {})
            if not isinstance(audio, dict):
                audio = {}
            asr_config = self.config.raw.get("asr", {})
            if not isinstance(asr_config, dict):
                asr_config = {}
            self.auto_worker = AutoListenWorker(audio, asr_config, self.record_seconds.value())
            self.auto_worker.transcription_ready.connect(self._process_transcription)
            self.auto_worker.status_changed.connect(self._set_listen_status)
            self.auto_worker.error.connect(self._handle_auto_listen_error)
            self.auto_worker.finished.connect(self._auto_listen_finished)
            self.start_listen_btn.setEnabled(False)
            self.stop_listen_btn.setEnabled(True)
            self.record_btn.setEnabled(False)
            self._set_listen_status("自动监听已启动")
            self.auto_worker.start()

        def stop_auto_listen(self) -> None:
            if self.auto_worker and self.auto_worker.isRunning():
                self._set_listen_status("正在停止自动监听")
                self.auto_worker.request_stop()
                self.stop_listen_btn.setEnabled(False)

        def _set_listen_status(self, message: str) -> None:
            self.status.setText(f"{message} | {self._status_summary()}")

        def _handle_auto_listen_error(self, message: str) -> None:
            QMessageBox.warning(self, "自动监听", f"系统音频监听失败：{message}")

        def _auto_listen_finished(self) -> None:
            self.start_listen_btn.setEnabled(True)
            self.stop_listen_btn.setEnabled(False)
            self.record_btn.setEnabled(True)
            self._refresh_status()

        def clear_history(self) -> None:
            answer = QMessageBox.question(
                self,
                "清理历史",
                "确定要清理历史对话和空管指令记录吗？临时音频文件也会一并删除。",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            for audio_path in self.store.list_audio_paths():
                _delete_temp_audio(audio_path)
            self.store.clear_history()
            for folder in [Path("data/segments/auto"), Path("data/recordings/auto")]:
                if folder.exists():
                    for wav in folder.rglob("*.wav"):
                        _delete_temp_audio(str(wav))
            self.conversation_history.clear()
            self.audio_log.clear()
            self.instruction_detail.clear()
            self._refresh_status()

        def handle_record(self) -> None:
            if not self._require_llm_ready():
                return
            audio = self.config.raw.get("audio", {})
            if not isinstance(audio, dict):
                audio = {}
            sample_rate = _to_int(audio.get("sample_rate", 16000), 16000)
            device_index = audio.get("loopback_device")
            output = Path("data/recordings") / "ui-capture.wav"
            self.record_btn.setEnabled(False)
            self.record_btn.setText("录音中...")
            QApplication.processEvents()
            try:
                wav = AudioCaptureService(sample_rate=sample_rate).record_to_wav(
                    seconds=float(self.record_seconds.value()),
                    output=output,
                    device_index=device_index if isinstance(device_index, int) else None,
                )
                result = self.asr.transcribe_file(wav)
                self._process_transcription(result.text, str(wav))
            except Exception as exc:
                QMessageBox.warning(self, "录音识别", f"处理失败：{exc}")
            finally:
                self.record_btn.setEnabled(True)
                self.record_btn.setText("录音识别")

        def _process_transcription(self, text: str, audio_path: str | None) -> None:
            if not self.llm_client.config.api_key:
                _delete_temp_audio(audio_path)
                self.status.setText(f"未配置大模型 API Key，已丢弃待翻译音频 | {self._status_summary()}")
                return
            if self._looks_like_temp_filename(text):
                _delete_temp_audio(audio_path)
                self.status.setText(f"ASR 未生成有效文本，已丢弃该音频 | {self._status_summary()}")
                return
            pilot = self.config.raw.get("pilot", {})
            if not isinstance(pilot, dict):
                pilot = {}
            callsign = str(pilot.get("callsign", "BAW123"))
            alternates = pilot.get("alternate_callsigns", [])
            if not isinstance(alternates, list):
                alternates = []
            target_language = self.target_language.currentData() or "Chinese"
            if not self.text_worker or not self.text_worker.isRunning():
                self._start_text_worker()
            assert self.text_worker is not None
            self.text_worker.submit(
                text=text,
                audio_path=audio_path,
                callsign=callsign,
                alternates=[str(item) for item in alternates],
                target_language=str(target_language),
                flight_context=self._flight_context_from_ui(),
            )
            self.status.setText(f"ASR 已完成，文本已加入后台翻译队列 | {self._status_summary()}")

        def _looks_like_temp_filename(self, text: str) -> bool:
            normalized = text.strip().lower()
            return bool(re.fullmatch(r"(speech|capture|segment)[-\s_][0-9\-\s_]+", normalized))

        def _own_callsign(self) -> str:
            pilot = self.config.raw.get("pilot", {})
            if isinstance(pilot, dict):
                return CallsignNormalizer().canonical(str(pilot.get("callsign", self.config.callsign or "")))
            return CallsignNormalizer().canonical(self.config.callsign or "")

        def _is_own_instruction(self, row: dict[str, object]) -> bool:
            row_callsign = str(row.get("callsign") or "").strip()
            if not row_callsign:
                return False
            return CallsignNormalizer().canonical(row_callsign) == self._own_callsign()

        def _short_time(self, value: object) -> str:
            text = str(value or "").strip()
            if not text:
                return "--:--:--"
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                try:
                    return datetime.strptime(text[:19], fmt).strftime("%H:%M:%S")
                except ValueError:
                    pass
            match = re.search(r"\b(\d{2}:\d{2}:\d{2})\b", text)
            return match.group(1) if match else text[-8:]

        def _add_instruction_row(self, row: dict[str, object], select: bool = False) -> None:
            translated = row.get("translation_zh") or ""
            raw = row.get("raw_text") or ""
            stamp = self._short_time(row.get("created_at"))
            title = "\n".join(
                [
                    f"{stamp}  {row.get('intent')}  {row.get('status')}  呼号: {row.get('callsign') or '未标记'}",
                    f"原文: {raw or '-'}",
                    f"译文: {translated or '-'}",
                ]
            )
            item = QListWidgetItem(title)
            item.setData(Qt.UserRole, row)
            item.setSizeHint(QSize(0, 92))
            self.audio_log.insertItem(0, item)
            if select:
                self.audio_log.setCurrentItem(item)

        def _add_conversation_row(self, row: dict[str, object], select: bool = False) -> None:
            kind = str(row.get("speaker_kind") or "unknown")
            callsign = str(row.get("callsign") or "").strip()
            is_instruction = bool(row.get("is_instruction"))
            if kind == "own":
                speaker = f"本机 {callsign}".strip()
            elif kind == "other":
                speaker = f"其他航班 {callsign}".strip()
            else:
                speaker = "未标记"
            tag = "空管指令" if is_instruction else "对话"
            translation = row.get("translation") or row.get("raw_text")
            raw = str(row.get("raw_text") or "").strip()
            stamp = self._short_time(row.get("created_at"))
            title = "\n".join(
                [
                    f"{stamp}  {tag}  {speaker}",
                    f"原文: {raw or '-'}",
                    f"译文: {translation or '-'}",
                ]
            )
            item = QListWidgetItem(title)
            item.setData(Qt.UserRole, row)
            item.setSizeHint(QSize(0, 104))
            if kind == "own":
                item.setBackground(QColor("#fff4b8"))
            elif kind == "other":
                item.setBackground(QColor("#eef2f7"))
            if is_instruction:
                item.setForeground(QColor("#111827"))
            self.conversation_history.insertItem(0, item)
            if select:
                self.conversation_history.setCurrentItem(item)

        def show_instruction_item(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
            if not current:
                return
            row = current.data(Qt.UserRole)
            if not isinstance(row, dict):
                return
            values_html = self._format_values_html(row.get("values_json"))
            self.instruction_detail.setHtml(
                f"""
                <div style="font-family: Segoe UI, Microsoft YaHei, sans-serif; font-size: 10pt;">
                  <div style="color:#475569; margin-bottom:8px;">
                    {html.escape(self._short_time(row.get('created_at')))}
                    &nbsp;&nbsp; 呼号: <b>{html.escape(str(row.get('callsign') or '未标记'))}</b>
                    &nbsp;&nbsp; 状态: {html.escape(str(row.get('status') or '-'))}
                    &nbsp;&nbsp; 意图: {html.escape(str(row.get('intent') or '-'))}
                    &nbsp;&nbsp; 置信度: {html.escape(str(row.get('confidence') or '-'))}
                  </div>
                  <h3 style="margin:8px 0 4px 0;">译文</h3>
                  <div style="white-space:pre-wrap; padding:8px; background:#ecfdf5; border:1px solid #bbf7d0;">
                    {html.escape(str(row.get('translation_zh') or '-'))}
                  </div>
                  <h3 style="margin:12px 0 4px 0;">原文</h3>
                  <div style="white-space:pre-wrap; padding:8px; background:#f8fafc; border:1px solid #e2e8f0;">
                    {html.escape(str(row.get('raw_text') or '-'))}
                  </div>
                  <h3 style="margin:12px 0 4px 0;">操作数据</h3>
                  {values_html}
                  <div style="color:#64748b; margin-top:10px;">音频: {html.escape(str(row.get('audio_path') or '-'))}</div>
                </div>
                """
            )

        def _format_values_html(self, values_json: object) -> str:
            try:
                data = json.loads(str(values_json or "{}"))
            except json.JSONDecodeError:
                data = {}
            if not isinstance(data, dict) or not data:
                return '<div style="color:#64748b;">暂无结构化字段</div>'
            rows = []
            for key, value in data.items():
                rows.append(
                    "<tr>"
                    f"<td style='padding:4px 8px; border-bottom:1px solid #e2e8f0; color:#334155;'>{html.escape(str(key))}</td>"
                    f"<td style='padding:4px 8px; border-bottom:1px solid #e2e8f0;'>{html.escape(json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value))}</td>"
                    "</tr>"
                )
            return "<table cellspacing='0' cellpadding='0' style='width:100%; border:1px solid #e2e8f0; border-collapse:collapse;'>" + "".join(rows) + "</table>"

        def _select_relative_instruction(self, delta: int) -> None:
            current = self.audio_log.currentRow()
            if current < 0 and self.audio_log.count():
                self.audio_log.setCurrentRow(0)
                return
            target = current + delta
            if 0 <= target < self.audio_log.count():
                self.audio_log.setCurrentRow(target)

        def handle_chat(self) -> None:
            chat_config = _chat_llm_config(self.config)
            if not chat_config.api_key:
                QMessageBox.warning(self, "对话大模型未配置", "请先在设置中填写并保存对话大模型 API Key。")
                self.status.setText(f"未配置对话大模型 API Key，无法使用对话功能 | {self._status_summary()}")
                return
            text = self.chat_input.toPlainText().strip()
            if not text:
                return
            self.store.add_chat_message("user", text)
            self._add_chat_row("user", text)
            self.chat_input.clear()
            messages = [
                {"role": str(row["role"]), "content": str(row["content"])}
                for row in self.store.list_chat_messages(30)
                if row["role"] in {"user", "assistant"}
            ]
            try:
                answer = LLMClient(chat_config).chat(messages, chat_config.system_prompt or DEFAULT_CHAT_PROMPT)
            except Exception as exc:
                QMessageBox.warning(self, "大模型对话", f"大模型请求失败：{exc}")
                return
            self.store.add_chat_message("assistant", answer)
            self._add_chat_row("assistant", answer)

        def ask_readback_for_instruction(self, item: QListWidgetItem) -> None:
            row = item.data(Qt.UserRole)
            if not isinstance(row, dict):
                return
            raw_text = str(row.get("raw_text") or "")
            target_language = self._reply_language_from_raw(raw_text)
            prompt = "\n".join(
                [
                    "请根据下面这条模拟飞行 ATC 指令，生成标准航空通话回复。",
                    "",
                    f"目标回复语言: {target_language}",
                    f"本机呼号: {row.get('callsign') or self._own_callsign()}",
                    "",
                    "ATC 原文:",
                    str(row.get("raw_text") or "-"),
                    "",
                    "ATC 译文:",
                    str(row.get("translation_zh") or "-"),
                    "",
                    "结构化字段:",
                    str(row.get("values_json") or "{}"),
                    "",
                    "输出要求:",
                    "1. 给出对应目标语言的标准航空用语回复原文。",
                    "2. 给出中文翻译。",
                    "3. 给出使用汉语拼音标记的读法；如果回复原文不是中文，也要用汉语拼音近似标注每个词的读法。",
                    "4. 数字使用阿拉伯数字；呼号保持标准读法。",
                    "5. 只输出三段，标题分别为：回复原文、中文翻译、汉语拼音读法。",
                ]
            )
            self.chat_input.setPlainText(prompt)
            self.handle_chat()

        def _add_chat_row(self, role: str, content: str) -> None:
            label = "我" if role == "user" else "大模型"
            text = str(content or "").strip()
            item = QListWidgetItem(f"{label}\n{text}")
            item.setData(Qt.UserRole, role)
            item.setSizeHint(QSize(0, self._chat_item_height(text)))
            user_color, assistant_color = self._chat_item_colors()
            item.setBackground(user_color if role == "user" else assistant_color)
            self.chat_log.addItem(item)
            self.chat_log.scrollToBottom()

        def _chat_item_height(self, text: str) -> int:
            width = max(280, self.chat_log.viewport().width() - 28) if hasattr(self, "chat_log") else 360
            chars_per_line = max(18, width // 9)
            line_count = 1
            for paragraph in str(text or "").splitlines() or [""]:
                line_count += max(1, (len(paragraph) + chars_per_line - 1) // chars_per_line)
            return min(260, max(64, 26 + line_count * 22))

        def _reply_language_from_raw(self, raw_text: str) -> str:
            text = str(raw_text or "")
            if re.search(r"[\u4e00-\u9fff]", text):
                return "Chinese"
            ascii_letters = len(re.findall(r"[A-Za-z]", text))
            if ascii_letters >= 3:
                return "English"
            return "the same language as the ATC original text"

        def apply_theme(self, *_args: Any) -> None:
            theme = "day"
            if hasattr(self, "ui_theme"):
                theme = str(self.ui_theme.currentData() or "day")
            if theme not in THEME_STYLES:
                theme = "day"
            app_instance = QApplication.instance()
            if app_instance is not None:
                app_instance.setStyleSheet(THEME_STYLES[theme])
            self._refresh_chat_item_colors()

        def _chat_item_colors(self) -> tuple[QColor, QColor]:
            theme = str(self.ui_theme.currentData() or "day") if hasattr(self, "ui_theme") else "day"
            if theme == "night":
                return QColor("#1e3a5f"), QColor("#1f2937")
            return QColor("#eef6ff"), QColor("#f8fafc")

        def _refresh_chat_item_colors(self) -> None:
            if not hasattr(self, "chat_log"):
                return
            user_color, assistant_color = self._chat_item_colors()
            for idx in range(self.chat_log.count()):
                item = self.chat_log.item(idx)
                role = item.data(Qt.UserRole)
                item.setBackground(user_color if role == "user" else assistant_color)

        def _apply_ui_language(self, *_args: Any) -> None:
            language = self.ui_language.currentData() if hasattr(self, "ui_language") else "zh-CN"
            text = UI_TEXT.get(str(language), UI_TEXT["zh-CN"])
            self.setWindowTitle(text["window_title"])
            self.start_listen_btn.setText(text["start"])
            self.stop_listen_btn.setText(text["stop"])
            self.record_btn.setText(text["record"])
            self.clear_history_btn.setText(text["clear_history"])
            self.parse_btn.setText(text["parse"])
            self.max_segment_label.setText(text["max_segment"])
            self.target_language_label.setText(text["target"])
            if hasattr(self, "history_box"):
                self.history_box.setTitle(text["history"])
            if hasattr(self, "instruction_box"):
                self.instruction_box.setTitle(text["instructions"])
            if hasattr(self, "detail_box"):
                self.detail_box.setTitle(text["detail"])
            self.history_label.setText(text["history"])
            self.instructions_label.setText(text["instructions"])
            self.detail_label.setText(text["detail"])
            self.right_box.setTitle(text["chat_group"])
            self.chat_send_btn.setText(text["send"])
            if hasattr(self, "ui_group"):
                self.ui_group.setTitle(text["ui_language"])
            if hasattr(self, "dependency_refresh_btn"):
                self.dependency_refresh_btn.setText(text["dependency_check"])
                self.dependency_install_btn.setText(text["dependency_install"])
                if hasattr(self, "cuda_install_btn"):
                    self.cuda_install_btn.setText("安装 CUDA 运行库")
            self.tabs.setTabText(0, text["main_tab"])
            self.tabs.setTabText(1, text["settings_tab"])
            if self.tabs.count() > 2:
                self.tabs.setTabText(2, text["dependencies_tab"])
            if self.tabs.count() > 3:
                self.tabs.setTabText(3, text["acknowledgements_tab"])
            self._refresh_status()

        def _refresh_status(self) -> None:
            self.status.setText(self._status_summary())

        def _status_summary(self) -> str:
            llm = _llm_config(self.config)
            chat_llm = _chat_llm_config(self.config)
            key_state = "已设置" if llm.api_key else "未设置"
            chat_key_state = "已设置" if chat_llm.api_key else "未设置"
            return (
                f"配置: {self.config_path} | 数据库: {self.config.database_path} | "
                f"呼号: {self.config.callsign or self.callsign.text()} | "
                f"翻译: {llm.provider}/{llm.model} ({key_state}) | "
                f"对话: {chat_llm.provider}/{chat_llm.model} ({chat_key_state})"
            )

        def closeEvent(self, event: Any) -> None:
            if self.auto_worker and self.auto_worker.isRunning():
                self.auto_worker.request_stop()
                self.auto_worker.wait(3000)
            self._stop_text_worker()
            self._stop_cleanup_worker()
            _cleanup_runtime_files(self.config)
            if self.dependency_worker and self.dependency_worker.isRunning():
                self.dependency_worker.wait(1000)
            if self.callsign_worker and self.callsign_worker.isRunning():
                self.callsign_worker.wait(1000)
            super().closeEvent(event)

    app = QApplication(sys.argv[:1])
    app.setStyleSheet(THEME_STYLES["day"])
    window = MainWindow()
    window.show()
    result = app.exec()
    window.close()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
