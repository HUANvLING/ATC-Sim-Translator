# ATC Assistant / 模拟飞行空管语音翻译助手

ATC Assistant is a desktop prototype for flight-simulation ATC monitoring. It captures simulator/system audio, runs ASR, sends the recognized text to an LLM for translation and ATC data extraction, and keeps a readable instruction history for the pilot.

ATC Assistant 是一个面向模拟飞行的桌面原型工具。它可以采集模拟器/系统音频，进行 ASR 识别，再通过大模型完成翻译和空管指令结构化，并在主界面保留便于飞行员查看的指令记录。

> Safety notice: this project is for flight simulation only. Do not use it for real aviation, real ATC communication, or any safety-critical workflow.
>
> 安全声明：本项目仅用于模拟飞行，不得用于真实航空、真实空管通信或任何安全关键场景。

## Features / 功能

- Windows system audio loopback capture.
- Local ASR through `faster-whisper`, with optional CUDA acceleration.
- Cloud ASR through OpenAI-compatible endpoints, for example `qwen3-asr-flash`.
- Translation and ATC data extraction through a separate OpenAI-compatible LLM.
- Separate chat LLM settings for asking follow-up questions.
- Ownship callsign and common spoken-form matching.
- Readable history with original text, translated text, timestamp, and instruction details.
- Background ASR/translation queue to reduce missed radio calls.
- Automatic cleanup of temporary audio and old runtime files.
- Built-in dependency/CUDA status page and acknowledgements page.

## Repository Layout / 目录结构

```text
app/desktop/           PySide6 desktop application / 桌面程序
services/audio/        device listing, capture, VAD, WAV helpers / 音频设备、采集、VAD、WAV 工具
services/asr/          local and cloud ASR clients / 本地与云 ASR
services/nlu/          callsign matching, LLM client, rule parser / 呼号匹配、大模型客户端、规则解析
services/tts/          readback phraseology and optional TTS / 回读短语与可选语音合成
services/storage.py    SQLite session storage / SQLite 会话存储
services/pipeline.py   CLI pipeline runner / 命令行处理流水线
packages/schema/       pydantic data models / pydantic 数据模型
scripts/               bootstrap and helper scripts / 初始化与辅助脚本
docs/                  technical documentation / 技术文档
tests/                 automated tests / 自动化测试
```

## Requirements / 环境要求

- Windows 10/11 is recommended for loopback audio capture.
- Python 3.11 or newer.
- Optional NVIDIA GPU with CUDA runtime, cuBLAS 12, and cuDNN 9 for faster local ASR.
- Optional OpenAI-compatible API keys for cloud ASR, translation LLM, and chat LLM.

## Installation / 安装

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,audio,asr,ui]"
```

For CUDA ASR runtime packages:

```powershell
python -m pip install --upgrade nvidia-cublas-cu12 nvidia-cudnn-cu12
```

The desktop dependency page can also install and check these dependencies.

## Configuration / 配置

Copy the example config and edit local settings:

```powershell
Copy-Item settings.example.yaml settings.yaml
```

`settings.yaml` is ignored by Git and should not be uploaded. API keys can be stored in environment variables:

```powershell
$env:DEEPSEEK_API_KEY="your-translation-or-chat-key"
$env:DASHSCOPE_API_KEY="your-cloud-asr-key"
```

You can also fill API keys in the desktop settings page for local use. Before publishing, use the reset/sanitize behavior and verify no key remains in tracked files.

主要配置项：

- `audio`: audio devices, sample rate, frame length, VAD parameters.
- `asr`: local/cloud ASR provider, local model, CUDA device, cloud ASR endpoint.
- `pilot`: ownship callsign and common spoken forms.
- `llm`: translation and ATC data-extraction model.
- `chat_llm`: right-side chat model.
- `runtime`: database, logs, cleanup interval, temporary file retention.

## Run / 运行

Desktop app:

```powershell
.\.venv\Scripts\python.exe -m app.desktop.main
```

Console entry point after editable install:

```powershell
atc-desktop
```

Common CLI tools:

```powershell
atc-list-devices
atc-record --seconds 30 --output data/recordings/test.wav
atc-transcribe data/recordings/test.wav
atc-parse-text "Speedbird one two three, climb flight level three five zero." --callsign BAW123
atc-run-pipeline --wav data/recordings/test.wav --callsign BAW123
```

## Development / 开发

Run tests:

```powershell
python -m pytest
```

Compile-check the desktop entry:

```powershell
python -m py_compile app\desktop\main.py
```

Useful docs:

- [Technical Design](docs/TECHNICAL.md)
- [Packaging](docs/PACKAGING.md)
- [Acknowledgements](docs/ACKNOWLEDGEMENTS.md)

## Privacy and GitHub Upload Checklist / 隐私与上传检查

Before pushing to GitHub:

1. Confirm `settings.yaml`, `.env`, `data/`, `logs/`, audio files, and model downloads are ignored.
2. Search for secrets:

   ```powershell
   Select-String -Path *.yaml,*.md,*.toml,app\**\*.py,services\**\*.py,packages\**\*.py -Pattern "sk-|api_key:"
   ```

3. Keep only `settings.example.yaml` and `.env.example` in the repository.
4. Never commit real flight audio, simulator logs containing private data, or API keys.

## License / 许可证

This project is released under the [MIT License](LICENSE).

本项目采用 [MIT License](LICENSE) 开源。
