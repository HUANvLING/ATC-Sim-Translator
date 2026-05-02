from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class AudioDevice:
    name: str
    kind: str
    host_api: str | None = None
    index: int | None = None
    is_loopback: bool = False
    channels: int | None = None
    sample_rate: int | None = None


def list_devices() -> list[AudioDevice]:
    devices = _list_with_pyaudiowpatch()
    if devices:
        return devices
    return _list_with_soundcard()


def _list_with_pyaudiowpatch() -> list[AudioDevice]:
    try:
        pyaudio = importlib.import_module("pyaudiowpatch")
    except ImportError:
        return []

    result: list[AudioDevice] = []
    pa = pyaudio.PyAudio()
    try:
        for index in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(index)
            host = pa.get_host_api_info_by_index(info["hostApi"]).get("name")
            name = str(info.get("name", ""))
            max_input = int(info.get("maxInputChannels", 0))
            max_output = int(info.get("maxOutputChannels", 0))
            is_loopback = bool(info.get("isLoopbackDevice")) or "loopback" in name.lower()
            if max_input <= 0 and max_output <= 0:
                continue
            result.append(
                AudioDevice(
                    name=name,
                    kind="input" if max_input > 0 else "output",
                    host_api=host,
                    index=index,
                    is_loopback=is_loopback,
                    channels=max(max_input, max_output),
                    sample_rate=int(info.get("defaultSampleRate", 0)) or None,
                )
            )
    finally:
        pa.terminate()
    return result


def _list_with_soundcard() -> list[AudioDevice]:
    try:
        soundcard = importlib.import_module("soundcard")
    except ImportError:
        return []

    result: list[AudioDevice] = []
    for mic in soundcard.all_microphones(include_loopback=True):
        name = getattr(mic, "name", str(mic))
        is_loopback = "loopback" in name.lower()
        result.append(AudioDevice(name=name, kind="input", host_api="soundcard", is_loopback=is_loopback))
    for speaker in soundcard.all_speakers():
        name = getattr(speaker, "name", str(speaker))
        result.append(AudioDevice(name=name, kind="output", host_api="soundcard"))
    return result


def format_devices(devices: Iterable[AudioDevice]) -> str:
    rows = list(devices)
    if not rows:
        return (
            "No audio devices were discovered. Install optional audio dependencies with "
            "`python -m pip install -e .[audio]` and run again on Windows."
        )

    lines = ["index | kind   | loopback | host api | channels | sample rate | name"]
    lines.append("-" * 86)
    for device in rows:
        lines.append(
            f"{_fmt(device.index):>5} | {device.kind:<6} | "
            f"{'yes' if device.is_loopback else 'no ':<8} | "
            f"{_fmt(device.host_api):<8} | {_fmt(device.channels):>8} | "
            f"{_fmt(device.sample_rate):>11} | {device.name}"
        )
    return "\n".join(lines)


def _fmt(value: object) -> str:
    return "-" if value is None else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List audio devices and mark loopback-capable devices.")
    parser.parse_args(argv)
    print(format_devices(list_devices()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
