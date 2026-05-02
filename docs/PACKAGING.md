# Packaging / 打包说明

The project uses PyInstaller to build a Windows portable directory release.

本项目使用 PyInstaller 构建 Windows 目录版便携包。

## Build / 构建

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install pyinstaller
python scripts\build_release.py
```

Outputs:

```text
dist/ATC-Assistant/
dist/ATC-Assistant.zip
```

## Why directory mode? / 为什么使用目录版

Directory mode is more reliable for PySide6, ASR runtimes, CUDA DLLs, and media dependencies. It starts faster and is easier to debug than a single-file executable.

目录版对 PySide6、ASR 运行库、CUDA DLL 和媒体依赖更可靠，启动更快，也更容易排查问题。

## What is included? / 包含内容

- `ATC-Assistant.exe`
- Python runtime libraries collected by PyInstaller
- PySide6 UI dependencies
- local ASR dependencies available in the build environment
- `settings.example.yaml`
- `.env.example`
- `README.md`
- `LICENSE`
- `docs/ACKNOWLEDGEMENTS.md`
- `docs/TECHNICAL.md`
- `使用说明.txt`

Local-only files are not included:

- `settings.yaml`
- `.env`
- `data/`
- `logs/`
- recorded audio
- SQLite databases
- API keys

## End-user notes / 用户注意事项

The packaged app reads `settings.yaml` from its current working directory. If it is missing, it falls back to `settings.example.yaml`.

打包后的程序会从当前目录读取 `settings.yaml`。如果不存在，则使用 `settings.example.yaml`。

Users can fill API keys in the Settings tab. They should not share a `settings.yaml` file that contains API keys.

用户可以在设置界面填写 API Key。请勿分享包含 API Key 的 `settings.yaml`。

The packaged release already contains the Python runtime dependencies collected during build. The dependency installation buttons are intended for the source checkout; in the packaged release they show a message instead of running `pip`.

打包版已经包含构建时收集到的 Python 运行依赖。“依赖安装”按钮主要用于源码版；在打包版中会显示提示，不会尝试运行 `pip`。
