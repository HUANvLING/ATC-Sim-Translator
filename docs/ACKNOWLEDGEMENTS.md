# Acknowledgements / 开源致谢

ATC Assistant is built for flight-simulation workflows and depends on a number of open-source projects. Thank you to the maintainers and contributors of these projects.

ATC Assistant 面向模拟飞行场景构建，依赖多个开源项目。感谢这些项目的维护者和贡献者。

## Direct Dependencies / 直接依赖

| Project | Role in this project / 在本项目中的用途 | License |
| --- | --- | --- |
| [Python](https://www.python.org/) | Runtime / 程序运行时 | PSF License |
| [PySide6 / Qt for Python](https://pyside.org/) | Desktop UI / 桌面界面 | LGPL-3.0 or GPL |
| [PyYAML](https://pyyaml.org/) | YAML configuration / YAML 配置读写 | MIT |
| [pydantic](https://github.com/pydantic/pydantic) | Data schemas and validation / 数据模型与校验 | MIT |
| [NumPy](https://numpy.org/) | Audio array processing / 音频数组处理 | BSD |
| [soundcard](https://github.com/bastibe/SoundCard) | Audio device and loopback capture fallback / 音频设备与回环采集备用实现 | BSD-3-Clause |
| [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch/) | Windows WASAPI loopback capture / Windows 系统音频回环采集 | Apache-2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Local Whisper ASR / 本地 Whisper 语音识别 | MIT |
| [pytest](https://docs.pytest.org/) | Automated tests / 自动化测试 | MIT |

## Notable Transitive and Optional Components / 重要间接依赖与可选组件

| Project | Role / 用途 | License |
| --- | --- | --- |
| [CTranslate2](https://opennmt.net/CTranslate2/) | Inference backend used by faster-whisper / faster-whisper 推理后端 | MIT |
| [Hugging Face tokenizers](https://github.com/huggingface/tokenizers) | Tokenization stack used by ASR dependencies / ASR 依赖的分词组件 | Apache-2.0 |
| [PyAV](https://pyav.org/) | FFmpeg bindings used by media/ASR stack / 媒体与 ASR 栈使用的 FFmpeg 绑定 | BSD |
| [tqdm](https://tqdm.github.io/) | Progress utilities used by dependency stacks / 依赖栈中的进度工具 | MIT/MPL |
| [NVIDIA CUDA, cuBLAS, cuDNN](https://developer.nvidia.com/) | Optional GPU acceleration for local ASR / 本地 ASR 的可选 GPU 加速 | NVIDIA licenses |
| [Piper](https://github.com/rhasspy/piper) | Optional local TTS engine / 可选本地语音合成引擎 | MIT |

## External Services / 外部服务

The project can call OpenAI-compatible ASR and LLM endpoints when the user configures them. The repository does not include API keys.

用户配置后，本项目可以调用 OpenAI 兼容的 ASR 与大模型接口。仓库不会包含 API Key。

Examples include:

- DeepSeek-compatible chat completions
- DashScope/Qwen-compatible chat or ASR endpoints
- Local OpenAI-compatible services

## Safety Notice / 安全说明

This project is for flight simulation only. It must not be used for real aviation operations, real ATC communications, or any safety-critical workflow.

本项目仅用于模拟飞行，不得用于真实航空运行、真实空管通信或任何安全关键场景。
