from __future__ import annotations

import importlib.util
import ctypes.util
import importlib
import shutil
import subprocess
import sys
from pathlib import Path


REQUIRED_MODULES = {
    "yaml": "PyYAML",
    "pydantic": "pydantic",
    "PySide6": "PySide6",
    "numpy": "numpy",
    "pyaudiowpatch": "PyAudioWPatch",
    "soundcard": "soundcard",
    "faster_whisper": "faster-whisper",
}

CUDA_PIP_PACKAGES = [
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
]


def missing_modules() -> list[str]:
    return [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]


def project_is_importable() -> bool:
    return importlib.util.find_spec("app") is not None and importlib.util.find_spec("services") is not None


def install_project(project_root: Path) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-e", ".[audio,asr,ui]"],
        cwd=project_root,
    )


def cuda_status_lines() -> list[tuple[str, bool, str]]:
    nvidia_smi = shutil.which("nvidia-smi")
    return [
        ("NVIDIA driver / nvidia-smi", bool(nvidia_smi), nvidia_smi or "not found in PATH"),
        (
            "NVIDIA CUDA cuBLAS 12 / cublas64_12.dll",
            find_dll("cublas64_12") is not None,
            find_dll("cublas64_12") or "required for GPU ASR",
        ),
        (
            "NVIDIA cuDNN 9 / cudnn64_9.dll",
            find_dll("cudnn64_9") is not None,
            find_dll("cudnn64_9") or "required for GPU ASR",
        ),
    ]


def cuda_package_dirs() -> list[Path]:
    dirs: list[Path] = []
    for package in ["nvidia.cublas.lib", "nvidia.cudnn.lib"]:
        try:
            module = importlib.import_module(package)
        except ImportError:
            continue
        path = Path(module.__file__).resolve().parent
        if path.exists():
            dirs.append(path)
    return dirs


def find_dll(dll_stem: str) -> str | None:
    found = ctypes.util.find_library(dll_stem)
    if found:
        return str(found)
    for folder in cuda_package_dirs():
        for name in [dll_stem, f"{dll_stem}.dll"]:
            candidate = folder / name
            if candidate.exists():
                return str(candidate)
    return None


def print_cuda_status() -> None:
    print("CUDA/GPU status:")
    for name, installed, detail in cuda_status_lines():
        print(f"  - {'OK' if installed else 'MISSING'} | {name} | {detail}")


def main() -> int:
    install_cuda = "--cuda" in sys.argv[1:]
    project_root = Path(__file__).resolve().parents[1]
    missing = missing_modules()
    if not missing:
        print("All runtime dependencies are installed.")
        if not project_is_importable():
            print("Project package is not importable. Installing editable project package...")
            install_project(project_root)
        if install_cuda:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", *CUDA_PIP_PACKAGES])
        print_cuda_status()
        if not all(installed for _name, installed, _detail in cuda_status_lines()):
            print("GPU ASR is not fully available. CPU ASR mode will be used unless Settings uses device=cpu.")
        return 0

    print("Missing runtime dependencies:")
    for module in missing:
        print(f"  - {module} ({REQUIRED_MODULES[module]})")
    print()
    print("Installing project runtime dependencies. This may take several minutes on first run.")

    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "pip",
    ]
    subprocess.check_call(command, cwd=project_root)
    install_project(project_root)
    if install_cuda:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", *CUDA_PIP_PACKAGES])

    still_missing = missing_modules()
    if still_missing:
        print("Some dependencies are still missing:")
        for module in still_missing:
            print(f"  - {module}")
        return 1

    print("Dependency installation complete.")
    print_cuda_status()
    if not all(installed for _name, installed, _detail in cuda_status_lines()):
        print("GPU ASR is not fully available. CPU ASR mode will be used unless Settings uses device=cpu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
