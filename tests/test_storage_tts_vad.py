import numpy as np

from packages.schema.atc import ATCInstruction, InstructionIntent
from services.audio.vad import VadSegmenter
from services.audio.wav import write_wav_mono
from services.storage import SessionStore
from services.tts.synth import TtsService


def test_store_round_trip(tmp_path):
    store = SessionStore(tmp_path / "events.sqlite3")
    row_id = store.add_instruction(ATCInstruction(raw_text="test", intent=InstructionIntent.OTHER))

    rows = store.list_instructions()

    assert row_id == 1
    assert rows[0]["raw_text"] == "test"


def test_store_chat_messages_returns_latest_in_order(tmp_path):
    store = SessionStore(tmp_path / "events.sqlite3")
    for index in range(5):
        store.add_chat_message("user", f"message {index}")

    rows = store.list_chat_messages(limit=3)

    assert [row["content"] for row in rows] == ["message 2", "message 3", "message 4"]


def test_store_conversation_history(tmp_path):
    store = SessionStore(tmp_path / "events.sqlite3")

    row_id = store.add_conversation_entry(
        raw_text="Speedbird one two three climb flight level three five zero",
        translation="Speedbird 123 climb to flight level 350",
        speaker_kind="own",
        callsign="BAW123",
        is_instruction=True,
        audio_path="segment.wav",
    )
    rows = store.list_conversation_entries()

    assert row_id == 1
    assert rows[0]["speaker_kind"] == "own"
    assert rows[0]["callsign"] == "BAW123"
    assert rows[0]["is_instruction"] == 1


def test_store_clear_history(tmp_path):
    store = SessionStore(tmp_path / "events.sqlite3")
    store.add_instruction(ATCInstruction(raw_text="test", intent=InstructionIntent.OTHER))
    store.add_conversation_entry("raw", "translated", "unknown")

    store.clear_history()

    assert store.list_instructions() == []
    assert store.list_conversation_entries() == []


def test_tts_fallback_creates_wav(tmp_path):
    out = TtsService().synthesize_to_wav("Roger, Speedbird one two three.", tmp_path / "readback.wav")

    assert out.exists()
    assert out.stat().st_size > 44


def test_vad_splits_tone(tmp_path):
    sample_rate = 16000
    silence = np.zeros(sample_rate // 2, dtype=np.float32)
    tone = np.sin(np.linspace(0, 120, sample_rate, endpoint=False)).astype(np.float32) * 0.2
    wav = write_wav_mono(tmp_path / "sample.wav", sample_rate, np.concatenate([silence, tone, silence]))

    segments = VadSegmenter(threshold=0.01).split_wav(wav, tmp_path / "segments")

    assert len(segments) == 1
    assert segments[0].duration_ms >= 900
