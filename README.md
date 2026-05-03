# ATC Assistant

Desktop ATC monitoring and translation assistant for flight simulation.

> Safety notice: this project is for flight simulation only. Do not use it for real aviation, real ATC communication, or any safety-critical workflow.

## Languages

- [English](#english)
- [中文](#中文)

---

## English

### Overview

ATC Assistant captures simulator or system audio, runs ASR, sends recognized ATC speech to an LLM for translation and structured instruction extraction, and keeps a readable cockpit-focused history for the pilot.

It is designed for flight simulation scenarios where the pilot wants to monitor radio calls, identify messages addressed to their own callsign, and ask an LLM how to respond using the original ATC language.

### Interface Features

- **History**: shows recent recognized radio messages with source text, translated text, timestamp, and extracted instruction details.
- **Ownship ATC instructions**: highlights messages that match the configured aircraft callsign or common spoken callsign forms.
- **Instruction details**: displays structured fields such as altitude, heading, runway, frequency, squawk, speed, and controller handoff when the model extracts them.
- **Double-click reply help**: double-click an ownship ATC instruction to ask the right-side LLM how to reply in the pre-translation language.
- **Right-side LLM chat**: ask follow-up questions about ATC phraseology, recent instructions, readbacks, or simulator setup.
- **Audio controls**: choose input, loopback, and output devices, refresh device lists, and tune VAD settings.
- **ASR settings**: choose local faster-whisper or cloud ASR, configure model, device, language, and endpoint settings.
- **Model presets**: quickly fill cloud ASR, translation LLM, and chat LLM settings with common provider presets while still allowing full custom configuration.
- **Dependency page**: check Python package and optional CUDA dependency status from inside the app.

### Core Features

- Windows system audio loopback capture.
- Local ASR through `faster-whisper`, with optional CUDA acceleration.
- Cloud ASR through OpenAI-compatible endpoints, for example `qwen3-asr-flash`.
- Translation and ATC data extraction through a separate OpenAI-compatible LLM.
- Separate chat LLM settings for follow-up questions.
- Ownship callsign and common spoken-form matching.
- Background ASR and translation queue to reduce missed radio calls.
- Automatic cleanup of temporary audio and old runtime files.

### Requirements

- Windows 10/11 is recommended for loopback audio capture.
- Python 3.11 or newer.
- Optional NVIDIA GPU with CUDA runtime, cuBLAS 12, and cuDNN 9 for faster local ASR.
- Optional OpenAI-compatible API keys for cloud ASR, translation LLM, and chat LLM.

### Installation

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

### Run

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

### Configuration

Copy the example config and edit local settings:

```powershell
Copy-Item settings.example.yaml settings.yaml
```

`settings.yaml` is ignored by Git and should not be uploaded. API keys can be stored in environment variables:

```powershell
$env:DASHSCOPE_API_KEY="your-dashscope-key"
```

You can also fill API keys in the desktop settings page for local use. The app saves the current Base URL, API key environment variable, API key, and model name into `settings.yaml`, so the same settings are restored on the next launch.

Main configuration sections:

- `audio`: audio devices, sample rate, frame length, and VAD parameters.
- `asr`: local or cloud ASR provider, local model, CUDA device, and cloud ASR endpoint.
- `pilot`: ownship callsign and common spoken forms.
- `llm`: translation and ATC data-extraction model.
- `chat_llm`: right-side chat model.
- `runtime`: database, logs, cleanup interval, and temporary file retention.

### Qwen Model Setup Example

This example uses Alibaba Cloud Model Studio / DashScope / Qwen.

#### 1. Prepare API Key

1. Create an API key in Alibaba Cloud Model Studio.
2. Recommended: set it as `DASHSCOPE_API_KEY`.
3. Alternative: paste it directly into the desktop settings page `API Key` field.

#### 2. Cloud ASR: Qwen ASR

In `ASR General`, set the recognition source to cloud ASR. In `Cloud ASR`, choose the `Qwen ASR Flash (Beijing)` preset.

Expected settings:

```yaml
base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
api_key_env: "DASHSCOPE_API_KEY"
model: "qwen3-asr-flash"
```

#### 3. Translation LLM: Qwen 3.6 Pro / Plus

In `Translation LLM`, choose the `Qwen 3.6 Pro / Plus` preset.

Expected settings:

```yaml
provider: "qwen"
base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
api_key_env: "DASHSCOPE_API_KEY"
model: "qwen3.6-plus"
```

#### 4. Chat LLM: Qwen 3.6 Pro / Plus

In `Chat LLM`, choose the `Qwen 3.6 Pro / Plus` preset and use the same URL, API key environment variable, and model name as the translation model.

#### 5. Full Custom Configuration

Presets only fill the form. You can always choose `Custom` or manually edit:

- `Base URL`
- `API Key environment variable`
- `API Key`
- `Model`
- `Provider`

Click `Save Settings` after editing. The app writes these values into `settings.yaml` and reloads them on the next launch.

### Repository Layout

```text
app/desktop/           PySide6 desktop application
services/audio/        device listing, capture, VAD, WAV helpers
services/asr/          local and cloud ASR clients
services/nlu/          callsign matching, LLM client, rule parser
services/tts/          readback phraseology and optional TTS
services/storage.py    SQLite session storage
services/pipeline.py   CLI pipeline runner
packages/schema/       pydantic data models
scripts/               bootstrap and helper scripts
docs/                  technical documentation
tests/                 automated tests
```

### Development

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
- [Model Configuration](docs/MODEL_CONFIGURATION.md)
- [Packaging](docs/PACKAGING.md)
- [Acknowledgements](docs/ACKNOWLEDGEMENTS.md)

### Privacy and GitHub Upload Checklist

Before pushing to GitHub:

1. Confirm `settings.yaml`, `.env`, `data/`, `logs/`, audio files, and model downloads are ignored.
2. Search for secrets:

   ```powershell
   Select-String -Path *.yaml,*.md,*.toml,app\**\*.py,services\**\*.py,packages\**\*.py -Pattern "sk-|api_key:"
   ```

3. Keep only `settings.example.yaml` and `.env.example` in the repository.
4. Never commit real flight audio, simulator logs containing private data, or API keys.

### License

This project is released under the [MIT License](LICENSE).

---

## 中文

### 项目简介

ATC Assistant 是一个面向模拟飞行的桌面空管监听与翻译助手。它可以采集模拟器或系统音频，进行 ASR 语音识别，再把识别出的空管内容交给大模型翻译并提取结构化指令，最后在主界面保留便于飞行员查看的消息记录。

它适合模拟飞行场景：你可以监听无线电，识别哪些消息是空管发给本机呼号的，并让右侧大模型教你用翻译前的语言进行标准回复。

> 安全声明：本项目仅用于模拟飞行，不得用于真实航空、真实空管通信或任何安全关键场景。

### 界面功能介绍

- **历史消息**：显示最近识别到的无线电消息，包括原文、译文、时间戳和提取出的指令详情。
- **空管对本机的指令**：根据你配置的本机呼号和常见读法，筛选并突出显示空管发给本机的消息。
- **指令详情**：当大模型提取成功时，会展示高度、航向、跑道、频率、应答机、速度、移交管制单位等结构化字段。
- **双击回复帮助**：双击“空管对本机的指令”列表中的消息，右侧大模型会教你如何用翻译前语言回复。
- **右侧大模型对话**：可以追问空管术语、最近收到的指令、回读方式或模拟器设置。
- **音频控制**：选择输入设备、系统回环设备、输出设备，刷新设备列表，并调整 VAD 参数。
- **ASR 设置**：选择本地 faster-whisper 或云 ASR，配置模型、设备、语言和云端接口。
- **模型预设**：云 ASR、翻译大模型、对话大模型都提供常用预设；预设只是快速填表，仍然允许完全自定义。
- **依赖检查页**：在应用内检查 Python 包和可选 CUDA 依赖状态。

### 核心功能

- Windows 系统音频回环采集。
- 通过 `faster-whisper` 进行本地 ASR，可选 CUDA 加速。
- 通过 OpenAI 兼容接口使用云 ASR，例如 `qwen3-asr-flash`。
- 通过独立的大模型完成翻译和空管指令结构化提取。
- 单独配置右侧对话大模型，便于后续追问。
- 支持本机呼号和常见读法匹配。
- 后台 ASR / 翻译队列，降低漏听无线电的概率。
- 自动清理临时音频和旧运行文件。

### 环境要求

- 推荐 Windows 10/11，用于系统音频回环采集。
- Python 3.11 或更高版本。
- 可选 NVIDIA GPU、CUDA runtime、cuBLAS 12、cuDNN 9，用于加速本地 ASR。
- 可选 OpenAI 兼容 API Key，用于云 ASR、翻译大模型和对话大模型。

### 安装

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,audio,asr,ui]"
```

如需 CUDA ASR 运行库：

```powershell
python -m pip install --upgrade nvidia-cublas-cu12 nvidia-cudnn-cu12
```

桌面应用的依赖页面也可以检查并安装这些依赖。

### 运行

启动桌面应用：

```powershell
.\.venv\Scripts\python.exe -m app.desktop.main
```

可编辑安装后的控制台入口：

```powershell
atc-desktop
```

常用命令行工具：

```powershell
atc-list-devices
atc-record --seconds 30 --output data/recordings/test.wav
atc-transcribe data/recordings/test.wav
atc-parse-text "Speedbird one two three, climb flight level three five zero." --callsign BAW123
atc-run-pipeline --wav data/recordings/test.wav --callsign BAW123
```

### 配置

复制示例配置并编辑本地配置：

```powershell
Copy-Item settings.example.yaml settings.yaml
```

`settings.yaml` 已被 Git 忽略，不应上传。API Key 可以放在环境变量中：

```powershell
$env:DASHSCOPE_API_KEY="your-dashscope-key"
```

也可以直接在桌面设置页填写 API Key。程序会把当前输入框里的 Base URL、API Key 环境变量、API Key 和模型名写入 `settings.yaml`，所以下次启动会继续使用这些设置。

主要配置段：

- `audio`：音频设备、采样率、帧长和 VAD 参数。
- `asr`：本地或云 ASR、模型、CUDA 设备和云 ASR 接口。
- `pilot`：本机呼号和常见读法。
- `llm`：翻译与空管指令结构化大模型。
- `chat_llm`：右侧对话大模型。
- `runtime`：数据库、日志、清理间隔和临时文件保留时间。

### 千问模型配置教程

以下示例使用阿里云百炼 / DashScope / 千问。

#### 1. 准备 API Key

1. 进入阿里云百炼控制台创建 API Key。
2. 推荐把 API Key 写入环境变量 `DASHSCOPE_API_KEY`。
3. 也可以直接填到应用设置页的 `API Key` 输入框。

#### 2. 云 ASR：千问 ASR

在 `ASR 通用` 中把识别来源切换为云 ASR。在 `云 ASR` 中选择预设 `千问 ASR Flash（北京）`。

推荐配置：

```yaml
base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
api_key_env: "DASHSCOPE_API_KEY"
model: "qwen3-asr-flash"
```

#### 3. 翻译大模型：千问 3.6 Pro / Plus

在 `翻译大模型` 中选择预设 `千问 3.6 Pro / Plus`。

推荐配置：

```yaml
provider: "qwen"
base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
api_key_env: "DASHSCOPE_API_KEY"
model: "qwen3.6-plus"
```

#### 4. 对话大模型：千问 3.6 Pro / Plus

在 `对话大模型` 中选择预设 `千问 3.6 Pro / Plus`，使用和翻译大模型相同的 URL、API Key 环境变量和模型名即可。

#### 5. 完全自定义

预设只是快速填表。你可以随时选择 `自定义`，或者手动修改：

- `Base URL`
- `API Key 环境变量`
- `API Key`
- `模型`
- `服务商`

编辑后点击 `保存设置`。应用会把这些值写入 `settings.yaml`，下次启动时重新读取并恢复。

### 目录结构

```text
app/desktop/           PySide6 桌面应用
services/audio/        设备列表、音频采集、VAD、WAV 工具
services/asr/          本地和云 ASR 客户端
services/nlu/          呼号匹配、大模型客户端、规则解析
services/tts/          回读短语和可选 TTS
services/storage.py    SQLite 会话存储
services/pipeline.py   命令行流水线
packages/schema/       pydantic 数据模型
scripts/               初始化和辅助脚本
docs/                  技术文档
tests/                 自动化测试
```

### 开发

运行测试：

```powershell
python -m pytest
```

检查桌面入口语法：

```powershell
python -m py_compile app\desktop\main.py
```

相关文档：

- [技术设计](docs/TECHNICAL.md)
- [模型配置](docs/MODEL_CONFIGURATION.md)
- [打包说明](docs/PACKAGING.md)
- [开源致谢](docs/ACKNOWLEDGEMENTS.md)

### 隐私与 GitHub 上传检查

上传到 GitHub 前：

1. 确认 `settings.yaml`、`.env`、`data/`、`logs/`、音频文件和模型下载目录已被忽略。
2. 搜索密钥：

   ```powershell
   Select-String -Path *.yaml,*.md,*.toml,app\**\*.py,services\**\*.py,packages\**\*.py -Pattern "sk-|api_key:"
   ```

3. 仓库中只保留 `settings.example.yaml` 和 `.env.example`。
4. 不要提交真实飞行音频、包含隐私数据的模拟器日志或 API Key。

### 许可证

本项目基于 [MIT License](LICENSE) 开源。
