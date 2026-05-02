from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from packages.schema.atc import AudioSegment
from services.audio.wav import read_wav_mono, write_wav_mono


class VadSegmenter:
    """Energy-based VAD fallback.

    基于能量阈值的语音分段器；后续可在同一接口后替换为 Silero/WebRTC VAD。
    """

    def __init__(self, frame_ms: int = 30, threshold: float = 0.012, min_duration_ms: int = 350, hangover_ms: int = 250):
        self.frame_ms = frame_ms
        self.threshold = threshold
        self.min_duration_ms = min_duration_ms
        self.hangover_ms = hangover_ms

    def split_wav(self, wav_path: str | Path, output_dir: str | Path) -> list[AudioSegment]:
        """Split one WAV into speech-like segments. / 将一个 WAV 切分为疑似语音片段。"""

        sample_rate, audio = read_wav_mono(wav_path)
        frame_len = max(1, int(sample_rate * self.frame_ms / 1000))
        voiced = []
        for start in range(0, len(audio), frame_len):
            frame = audio[start : start + frame_len]
            rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
            voiced.append((start, min(start + frame_len, len(audio)), rms >= self.threshold, rms))

        spans = self._merge_voiced(voiced, sample_rate)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        result: list[AudioSegment] = []
        for i, (start, end, rms) in enumerate(spans, start=1):
            duration_ms = int((end - start) * 1000 / sample_rate)
            if duration_ms < self.min_duration_ms:
                continue
            out = out_dir / f"segment-{i:03d}.wav"
            write_wav_mono(out, sample_rate, audio[start:end])
            result.append(
                AudioSegment(
                    wav_path=str(out),
                    start_ms=int(start * 1000 / sample_rate),
                    end_ms=int(end * 1000 / sample_rate),
                    duration_ms=duration_ms,
                    rms=rms,
                )
            )
        return result

    def _merge_voiced(self, frames: list[tuple[int, int, bool, float]], sample_rate: int) -> list[tuple[int, int, float]]:
        """Merge voiced frames with hangover padding. / 按句末延迟合并连续有声帧。"""

        spans: list[tuple[int, int, float]] = []
        active_start: int | None = None
        last_voice_end: int | None = None
        max_rms = 0.0
        hangover_samples = int(sample_rate * self.hangover_ms / 1000)

        for start, end, is_voice, rms in frames:
            if is_voice:
                if active_start is None:
                    active_start = start
                last_voice_end = end
                max_rms = max(max_rms, rms)
            elif active_start is not None and last_voice_end is not None and start - last_voice_end > hangover_samples:
                spans.append((active_start, last_voice_end, max_rms))
                active_start = None
                last_voice_end = None
                max_rms = 0.0

        if active_start is not None and last_voice_end is not None:
            spans.append((active_start, last_voice_end, max_rms))
        return spans


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split a WAV file into speech-like segments.")
    parser.add_argument("wav")
    parser.add_argument("--output-dir", default="data/segments")
    parser.add_argument("--threshold", type=float, default=0.012)
    args = parser.parse_args(argv)

    segments = VadSegmenter(threshold=args.threshold).split_wav(args.wav, args.output_dir)
    for segment in segments:
        print(segment.model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
