from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class InstructionIntent(str, Enum):
    """Instruction category extracted from ATC text. / 从空管文本中提取的指令类别。"""

    CLEARANCE = "clearance"
    ALTITUDE = "altitude"
    HEADING = "heading"
    SPEED = "speed"
    FREQUENCY = "frequency"
    SQUAWK = "squawk"
    RUNWAY = "runway"
    TAXI = "taxi"
    OTHER = "other"


class InstructionStatus(str, Enum):
    """Processing status for an instruction. / 指令处理状态。"""

    CONFIRMED = "confirmed"
    PENDING = "pending"
    IGNORED_OTHER_CALLSIGN = "ignored_other_callsign"
    REJECTED = "rejected"


class ATCInstruction(BaseModel):
    """Structured ATC instruction stored in SQLite and shown in the UI.

    SQLite 与界面使用的结构化空管指令模型。
    """

    callsign: str | None = None
    language: str = "en"
    raw_text: str
    translation_zh: str | None = None
    intent: InstructionIntent = InstructionIntent.OTHER
    values: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, str] = Field(default_factory=dict)
    readback_suggestion: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: InstructionStatus = InstructionStatus.PENDING
    audio_path: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None


class TranscriptionResult(BaseModel):
    """ASR output for one audio segment. / 单段音频的语音识别结果。"""

    text: str
    language: str = "en"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    start_ms: int | None = None
    end_ms: int | None = None
    audio_path: str | None = None


class AudioSegment(BaseModel):
    """VAD-produced speech segment metadata. / VAD 输出的语音片段元数据。"""

    wav_path: str
    start_ms: int
    end_ms: int
    duration_ms: int
    rms: float = 0.0
