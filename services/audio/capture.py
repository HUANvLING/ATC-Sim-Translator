from __future__ import annotations

import argparse
import importlib
import math
import re
from pathlib import Path

import numpy as np

from services.audio.devices import AudioDevice, list_devices
from services.audio.wav import resample_linear, write_wav_mono


class AudioCaptureService:
    """Capture Windows output audio through loopback devices.

    通过 Windows 回环设备采集系统/模拟器输出音频。
    """

    def __init__(self, sample_rate: int = 16000, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels

    def record_to_wav(self, seconds: float, output: str | Path, device_index: int | None = None) -> Path:
        """Record audio and save a mono WAV. / 录制音频并保存为单声道 WAV。"""

        try:
            return self._record_soundcard(seconds, output, device_index)
        except Exception as exc:
            try:
                return self._record_pyaudiowpatch(seconds, output, device_index)
            except Exception as fallback_exc:
                raise RuntimeError(f"Audio capture failed: {exc}; PyAudio fallback failed: {fallback_exc}") from fallback_exc

    def _record_soundcard(self, seconds: float, output: str | Path, device_index: int | None) -> Path:
        """Try the soundcard backend first. / 优先尝试 soundcard 后端。"""

        soundcard = importlib.import_module("soundcard")
        source_rate = 48000
        mic = _soundcard_loopback_microphone(soundcard, device_index)
        frames = max(1, int(seconds * source_rate))
        with mic.recorder(samplerate=source_rate, channels=2) as recorder:
            data = recorder.record(numframes=frames)
        audio = np.asarray(data, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = resample_linear(audio, source_rate, self.sample_rate)
        return write_wav_mono(output, self.sample_rate, audio)

    def _record_pyaudiowpatch(self, seconds: float, output: str | Path, device_index: int | None) -> Path:
        """Fallback to PyAudioWPatch WASAPI loopback. / 回退到 PyAudioWPatch WASAPI 回环。"""

        pyaudio = importlib.import_module("pyaudiowpatch")
        pa = pyaudio.PyAudio()
        try:
            index = device_index if device_index is not None else _default_loopback_index(list_devices())
            if index is None:
                raise RuntimeError("No WASAPI loopback device found. Run atc-list-devices first.")
            info = pa.get_device_info_by_index(index)
            source_rate = int(info.get("defaultSampleRate", 48000))
            channels = int(info.get("maxInputChannels", 2)) or 2
            chunk = 1024
            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=source_rate,
                input=True,
                input_device_index=index,
                frames_per_buffer=chunk,
            )
            frames: list[np.ndarray] = []
            try:
                for _ in range(math.ceil(seconds * source_rate / chunk)):
                    data = stream.read(chunk, exception_on_overflow=False)
                    block = np.frombuffer(data, dtype=np.float32)
                    if channels > 1:
                        block = block.reshape(-1, channels).mean(axis=1)
                    frames.append(block)
            finally:
                stream.stop_stream()
                stream.close()
        finally:
            pa.terminate()

        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        audio = resample_linear(audio, source_rate, self.sample_rate)
        return write_wav_mono(output, self.sample_rate, audio)


def _default_loopback_index(devices: list[AudioDevice]) -> int | None:
    for device in devices:
        if device.is_loopback and device.index is not None:
            return device.index
    return None


def _soundcard_loopback_microphone(soundcard, device_index: int | None):
    target_name = _loopback_base_name(device_index)
    microphones = list(soundcard.all_microphones(include_loopback=True))
    if target_name:
        for mic in microphones:
            if _clean_device_name(getattr(mic, "name", "")) == target_name:
                return mic
    for mic in microphones:
        name = _clean_device_name(getattr(mic, "name", ""))
        if not _looks_like_microphone(name):
            return mic
    if microphones:
        return microphones[0]
    raise RuntimeError("No loopback-capable soundcard microphone found.")


def _loopback_base_name(device_index: int | None) -> str | None:
    if device_index is None:
        return None
    for device in list_devices():
        if device.index == device_index:
            return _clean_device_name(device.name)
    return None


def _clean_device_name(name: str) -> str:
    return re.sub(r"\s*\[Loopback\]\s*$", "", name).strip()


def _looks_like_microphone(name: str) -> bool:
    lowered = name.lower()
    return "microphone" in lowered or "mic" in lowered or name.startswith("麦克风")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record a loopback device to a 16 kHz mono WAV file.")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--output", default="data/recordings/capture.wav")
    parser.add_argument("--device-index", type=int, default=None)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args(argv)

    out = AudioCaptureService(sample_rate=args.sample_rate).record_to_wav(
        seconds=args.seconds,
        output=args.output,
        device_index=args.device_index,
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
