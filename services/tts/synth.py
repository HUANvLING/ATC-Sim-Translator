from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np

from services.audio.wav import write_wav_mono


class TtsService:
    """TTS facade. Piper is used when configured; otherwise a clear test tone WAV is created."""

    def __init__(self, piper_exe: str | None = None, voice_path: str | None = None, sample_rate: int = 22050) -> None:
        self.piper_exe = piper_exe
        self.voice_path = voice_path
        self.sample_rate = sample_rate

    def synthesize_to_wav(self, text: str, output: str | Path) -> Path:
        out = Path(output)
        if self.piper_exe and self.voice_path:
            return self._synthesize_with_piper(text, out)
        return self._synthesize_fallback_tone(text, out)

    def _synthesize_with_piper(self, text: str, output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [self.piper_exe, "--model", self.voice_path, "--output_file", str(output)],
            input=text,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Piper synthesis failed.")
        return output

    def _synthesize_fallback_tone(self, text: str, output: Path) -> Path:
        duration = min(4.0, max(0.8, len(text) / 28.0))
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        envelope = np.minimum(1.0, np.linspace(0, 8, len(t))) * np.minimum(1.0, np.linspace(8, 0, len(t)))
        audio = 0.18 * np.sin(2 * math.pi * 660 * t) * envelope
        return write_wav_mono(output, self.sample_rate, audio.astype(np.float32))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize readback text to WAV.")
    parser.add_argument("text")
    parser.add_argument("--output", default="data/tts/readback.wav")
    parser.add_argument("--piper-exe", default=None)
    parser.add_argument("--voice", default=None)
    args = parser.parse_args(argv)

    out = TtsService(args.piper_exe, args.voice).synthesize_to_wav(args.text, args.output)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
