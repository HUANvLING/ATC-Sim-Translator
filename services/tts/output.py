from __future__ import annotations

import argparse
import platform
import subprocess
from pathlib import Path


class AudioOutputService:
    """Playback helper; virtual microphone routing is handled by the selected Windows output device."""

    def play_wav(self, wav_path: str | Path) -> None:
        path = Path(wav_path)
        if not path.exists():
            raise FileNotFoundError(path)
        if platform.system() == "Windows":
            import winsound

            winsound.PlaySound(str(path), winsound.SND_FILENAME)
        else:
            subprocess.run(["ffplay", "-nodisp", "-autoexit", str(path)], check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play a WAV file through the default output device.")
    parser.add_argument("wav")
    args = parser.parse_args(argv)
    AudioOutputService().play_wav(args.wav)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
