from __future__ import annotations

"""Build a portable Windows release with PyInstaller.

使用 PyInstaller 构建 Windows 目录版发布包。
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "ATC-Sim-Translator"
RELEASE_VERSION = "V0.0.2"


def main(argv: list[str] | None = None) -> int:
    """Run PyInstaller and assemble release extras. / 运行 PyInstaller 并整理发布附加文件。"""

    parser = argparse.ArgumentParser(description="Build a portable ATC Assistant release.")
    parser.add_argument("--skip-zip", action="store_true", help="Do not create the final zip archive.")
    args = parser.parse_args(argv)

    _ensure_pyinstaller()
    _run_pyinstaller()
    release_dir = PROJECT_ROOT / "dist" / APP_NAME
    _copy_release_files(release_dir)
    _write_release_readme(release_dir)
    if not args.skip_zip:
        _zip_release(release_dir)
    print(f"Release directory: {release_dir}")
    return 0


def _ensure_pyinstaller() -> None:
    """Fail early if PyInstaller is missing. / 如果缺少 PyInstaller，提前报错。"""

    try:
        import PyInstaller  # noqa: F401
    except ImportError as exc:
        raise SystemExit("PyInstaller is not installed. Run: python -m pip install pyinstaller") from exc


def _run_pyinstaller() -> None:
    """Build the directory-mode executable. / 构建目录版可执行程序。"""

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        APP_NAME,
        "--collect-all",
        "faster_whisper",
        "--collect-all",
        "ctranslate2",
        "--collect-all",
        "tokenizers",
        "--hidden-import",
        "soundcard",
        "--hidden-import",
        "pyaudiowpatch",
        "--hidden-import",
        "numpy",
        "--exclude-module",
        "PySide6.QtWebEngineCore",
        "--exclude-module",
        "PySide6.QtWebEngineWidgets",
        "--exclude-module",
        "PySide6.QtWebEngineQuick",
        "--exclude-module",
        "PySide6.QtQml",
        "--exclude-module",
        "PySide6.QtQuick",
        "--exclude-module",
        "PySide6.QtQuickWidgets",
        "--exclude-module",
        "PySide6.Qt3DCore",
        "--exclude-module",
        "PySide6.Qt3DRender",
        "--exclude-module",
        "PySide6.Qt3DExtras",
        "--exclude-module",
        "PySide6.QtCharts",
        "--exclude-module",
        "PySide6.QtDataVisualization",
        "--exclude-module",
        "PySide6.QtGraphs",
        "--exclude-module",
        "PySide6.QtMultimedia",
        "--exclude-module",
        "PySide6.QtMultimediaWidgets",
        "--exclude-module",
        "PySide6.QtPdf",
        "--exclude-module",
        "PySide6.QtPdfWidgets",
        "--exclude-module",
        "pytest",
        "--add-data",
        f"{PROJECT_ROOT / 'settings.example.yaml'};.",
        "--add-data",
        f"{PROJECT_ROOT / 'README.md'};.",
        "--add-data",
        f"{PROJECT_ROOT / 'LICENSE'};.",
        "--add-data",
        f"{PROJECT_ROOT / 'docs' / 'ACKNOWLEDGEMENTS.md'};docs",
        "--add-data",
        f"{PROJECT_ROOT / 'docs' / 'TECHNICAL.md'};docs",
        "--add-data",
        f"{PROJECT_ROOT / 'docs' / 'MODEL_CONFIGURATION.md'};docs",
        str(PROJECT_ROOT / "app" / "desktop" / "main.py"),
    ]
    subprocess.check_call(command, cwd=PROJECT_ROOT)


def _copy_release_files(release_dir: Path) -> None:
    """Copy user-facing files next to the executable. / 把用户需要看的文件复制到 exe 旁边。"""

    for source in [
        PROJECT_ROOT / "settings.example.yaml",
        PROJECT_ROOT / ".env.example",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "LICENSE",
    ]:
        shutil.copy2(source, release_dir / source.name)
    docs_dir = release_dir / "docs"
    docs_dir.mkdir(exist_ok=True)
    for source in [
        PROJECT_ROOT / "docs" / "ACKNOWLEDGEMENTS.md",
        PROJECT_ROOT / "docs" / "TECHNICAL.md",
        PROJECT_ROOT / "docs" / "MODEL_CONFIGURATION.md",
    ]:
        shutil.copy2(source, docs_dir / source.name)


def _write_release_readme(release_dir: Path) -> None:
    """Write short end-user startup instructions. / 写入给最终用户看的简短启动说明。"""

    (release_dir / "使用说明.txt").write_text(
        "\n".join(
            [
                "ATC Assistant 便携版",
                "",
                "1. 双击 ATC-Assistant.exe 启动。",
                "2. 第一次启动后进入“设置”，填写云 ASR / 翻译大模型 / 对话大模型的 URL、模型名和 API Key。",
                "3. 如果使用本地 ASR，建议先在“依赖安装”页检查 CUDA/GPU 状态；没有 CUDA 时会使用 CPU。",
                "4. 本程序仅用于模拟飞行，不得用于真实航空运行。",
                "",
                "配置说明：",
                "- settings.example.yaml 是默认配置模板。",
                "- 程序会在当前目录读取 settings.yaml；如果没有，则使用 settings.example.yaml。",
                "- 请不要把填写了 API Key 的 settings.yaml 分享给他人。",
            ]
        ),
        encoding="utf-8",
    )


def _zip_release(release_dir: Path) -> None:
    """Create a zip archive for sharing. / 创建便于分享的 zip 包。"""

    zip_base = PROJECT_ROOT / "dist" / f"{APP_NAME} _{RELEASE_VERSION}"
    zip_path = zip_base.parent / f"{zip_base.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_base), "zip", release_dir.parent, release_dir.name)
    print(f"Release archive: {zip_path}")


if __name__ == "__main__":
    raise SystemExit(main())
