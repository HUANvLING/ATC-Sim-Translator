# 开发步骤 0：项目初始化与设备枚举

## 目标

完成 MVP-0 的第一批可运行增量：项目骨架、配置文件、日志目录约定、音频设备枚举脚本和基础测试。

## 已完成

- 创建 Python 项目结构：`app/desktop`、`services/audio`、`services/asr`、`services/nlu`、`services/tts`、`packages/schema`、`tests`、`docs`。
- 创建 `pyproject.toml`，提供基础依赖、开发依赖和音频可选依赖。
- 创建 `settings.example.yaml`，覆盖音频、呼号、LLM、TTS、运行目录等初始配置。
- 实现 `atc-show-config`：打印脱敏后的有效配置。
- 实现 `atc-list-devices`：枚举 Windows 音频设备并标记 loopback 设备。
- 创建本地 `.venv` 并安装 `.[dev]` 与 `.[audio]`。

## 验收结果

```powershell
.\.venv\Scripts\python.exe -m pytest
```

结果：`3 passed`

```powershell
.\.venv\Scripts\atc-list-devices.exe
```

当前机器已识别到 WASAPI loopback 设备，例如：

- `扬声器 (Realtek(R) Audio) [Loopback]`
- `耳机 (Realtek(R) Audio) [Loopback]`
- `扬声器 (Steam Streaming Speakers) [Loopback]`
- `扬声器 (ToDesk Virtual Audio) [Loopback]`

## 下一步

开发步骤 1/Day 2：实现系统音频录制，把选定 loopback 设备采集为 16 kHz mono WAV，并提供 30 秒录音命令。
