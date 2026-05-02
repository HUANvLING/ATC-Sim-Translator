# Technical Design / 技术文档

This document describes the current ATC Assistant runtime flow so that future contributors can safely extend the project.

本文档记录 ATC Assistant 当前运行流程，方便后续开发者继续维护和扩展。

## 1. High-Level Architecture / 总体架构

```text
Audio loopback/manual text
        |
        v
AudioCaptureService / AutoListenWorker
        |
        v
ASR provider
  - WhisperAsrWorker for local faster-whisper
  - CloudAsrWorker for OpenAI-compatible ASR
        |
        v
TextProcessingWorker queue
        |
        v
LLMClient.translate_and_mark
        |
        v
SessionStore SQLite
        |
        v
PySide6 UI history, ownship instruction panel, chat panel
```

## 2. Entry Points / 入口

| Entry | File | Purpose |
| --- | --- | --- |
| Desktop app | `app/desktop/main.py` | Main PySide6 UI and worker orchestration |
| Config viewer | `services/config.py` | Print sanitized effective config |
| Device listing | `services/audio/devices.py` | Show input/output/loopback devices |
| Recording | `services/audio/capture.py` | Capture loopback audio to WAV |
| VAD split | `services/audio/vad.py` | Split WAV into speech-like segments |
| ASR | `services/asr/whisper.py` | Local and cloud ASR |
| Pipeline | `services/pipeline.py` | CLI WAV/text processing pipeline |
| Parser | `services/nlu/parser.py` | Rule-based fallback parser |

## 3. Configuration Model / 配置模型

Configuration is YAML-based. `settings.example.yaml` is safe to commit; `settings.yaml` is local-only and ignored by Git.

配置使用 YAML。`settings.example.yaml` 可以提交，`settings.yaml` 仅供本机使用并被 Git 忽略。

Important sections:

- `audio`: device indexes, sample rate, channels, VAD thresholds.
- `asr`: local/cloud provider, local model, CUDA mode, cloud endpoint.
- `pilot`: ownship callsign and alternate spoken forms.
- `llm`: translation, cleanup, and ATC data extraction model.
- `chat_llm`: separate model for the right-side chat panel.
- `runtime`: database path, logs, temp audio cleanup policy.

API keys should be read from environment variables or local-only `settings.yaml`; they must never be committed.

## 4. Audio and ASR Flow / 音频与识别流程

### Automatic listening

`AutoListenWorker` records short chunks from the selected loopback source. It immediately starts listening again after a chunk is captured, while ASR runs in a background queue. This avoids losing later radio calls when ASR or LLM processing is slow.

`AutoListenWorker` 会从系统回环音频持续录制短片段。录完一段后会立刻继续等待下一段，同时把上一段送入后台 ASR 队列，避免 ASR 或大模型较慢时漏听后续通话。

### ASR providers

- `WhisperAsrWorker`: uses `faster-whisper`. CPU is the conservative default; CUDA can be enabled after dependency checks pass.
- `CloudAsrWorker`: sends short audio to an OpenAI-compatible ASR endpoint.

Both providers return `TranscriptionResult`, which contains text, language, confidence, optional time range, and the source audio path.

## 5. Callsign and Translation Flow / 呼号与翻译流程

`TextProcessingWorker` receives recognized text and does the following:

1. Run local callsign gating with `CallsignGate`.
2. Send text to `LLMClient.translate_and_mark`.
3. Ask the LLM to translate and extract operational fields such as altitude, heading, runway, taxi route, speed, squawk, frequency, controller handoff, SID/STAR, approach, and restrictions.
4. Re-check ownship classification locally. If the returned callsign exactly matches the configured callsign or common spoken forms, the instruction is treated as ownship even if the LLM labeled it otherwise.
5. Store conversation history and ownship instructions in SQLite.

## 6. Storage / 存储

`SessionStore` manages a small SQLite database with three tables:

- `conversation_history`: every recognized/transcribed conversation item.
- `instructions`: structured ATC instructions for ownship.
- `chat_messages`: right-side LLM chat history.

Temporary audio paths are deleted after processing. A background cleanup worker also removes old leftover audio and logs after crashes or long sessions.

## 7. Desktop UI / 桌面界面

The desktop app is intentionally split into tabs:

- Main: listening controls, history, ownship instruction list, instruction details, chat.
- Settings: audio, ASR, pilot, translation LLM, chat LLM.
- Dependencies: Python package and CUDA/cuDNN status.
- Acknowledgements: open-source project credits.

The settings reset button restores recommended defaults while preserving cloud ASR, translation LLM, and chat LLM endpoint settings, API keys, and model names.

## 8. Cleanup Policy / 清理策略

Runtime cleanup is implemented in `app/desktop/main.py`:

- Processed temporary WAV files are deleted immediately after ASR/LLM processing.
- Old leftover WAV files under `data/segments/auto` and `data/recordings` are deleted after `runtime.temp_audio_max_age_seconds`.
- Old logs are deleted after `runtime.logs_max_age_seconds`.
- Cleanup runs every `runtime.cleanup_interval_seconds`.

## 9. Extension Points / 后续扩展点

- Replace the energy VAD with WebRTC VAD or Silero VAD behind the same `split_wav` interface.
- Add provider adapters for non-OpenAI-compatible ASR APIs.
- Move the large PySide6 UI file into smaller modules once the feature set stabilizes.
- Add migration support for SQLite schema changes.
- Add packaging scripts for PyInstaller or Nuitka.
- Add integration tests using recorded, non-private simulator audio samples.

## 10. Development Rules / 开发约定

- Do not commit `settings.yaml`, `.env`, `data/`, `logs/`, audio files, or model downloads.
- Keep provider API keys out of tests and documentation.
- Prefer structured parsers and pydantic models over free-form string handling.
- Keep prompt changes in `services/nlu/llm_client.py` or configuration so they are easy to review.
- Run `python -m pytest` before pushing changes.
