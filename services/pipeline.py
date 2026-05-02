from __future__ import annotations

import argparse
from pathlib import Path

from services.asr.whisper import WhisperAsrWorker
from services.audio.vad import VadSegmenter
from services.nlu.callsign import CallsignGate
from services.nlu.parser import AtcInstructionParser
from services.storage import SessionStore


class ReplayPipeline:
    """Replay pipeline: WAV -> VAD -> ASR -> callsign gate -> parser -> SQLite."""

    def __init__(self, callsign: str, alternates: list[str] | None = None, store: SessionStore | None = None) -> None:
        self.vad = VadSegmenter()
        self.asr = WhisperAsrWorker()
        self.gate = CallsignGate(callsign, alternates)
        self.parser = AtcInstructionParser()
        self.store = store or SessionStore()

    def run_wav(self, wav_path: str | Path, segments_dir: str | Path = "data/segments") -> list[int]:
        ids: list[int] = []
        for segment in self.vad.split_wav(wav_path, segments_dir):
            transcription = self.asr.transcribe_file(segment.wav_path)
            decision = self.gate.decide(transcription.text, segment.start_ms)
            instruction = self.parser.parse(transcription.text, decision.canonical_callsign, decision.status)
            instruction.audio_path = segment.wav_path
            instruction.start_ms = segment.start_ms
            instruction.end_ms = segment.end_ms
            ids.append(self.store.add_instruction(instruction))
            print(instruction.model_dump_json())
        return ids

    def run_text(self, text: str) -> int:
        decision = self.gate.decide(text)
        instruction = self.parser.parse(text, decision.canonical_callsign, decision.status)
        row_id = self.store.add_instruction(instruction)
        print(instruction.model_dump_json())
        return row_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the prototype ATC processing pipeline.")
    parser.add_argument("--wav", default=None)
    parser.add_argument("--text", default=None)
    parser.add_argument("--callsign", default="BAW123")
    parser.add_argument("--db", default="data/atc_assistant.sqlite3")
    args = parser.parse_args(argv)
    pipeline = ReplayPipeline(args.callsign, store=SessionStore(args.db))
    if args.text:
        pipeline.run_text(args.text)
    elif args.wav:
        pipeline.run_wav(args.wav)
    else:
        parser.error("Provide --text or --wav.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
