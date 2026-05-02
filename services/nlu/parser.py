from __future__ import annotations

import argparse
import re

from packages.schema.atc import ATCInstruction, InstructionIntent, InstructionStatus
from services.nlu.callsign import CallsignGate
from services.tts.phraseology import build_readback


NUMBER_WORDS = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "to": 2,
    "too": 2,
    "three": 3,
    "tree": 3,
    "four": 4,
    "for": 4,
    "five": 5,
    "fife": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "niner": 9,
}


class AtcInstructionParser:
    def parse(self, text: str, callsign: str | None = None, gate_status: str = "pending") -> ATCInstruction:
        lowered = text.lower()
        values: dict[str, object] = {}
        evidence: dict[str, str] = {}
        intent = InstructionIntent.OTHER

        if match := re.search(r"\b(?:climb|descend|maintain).*?(?:flight level|fl)\s+([a-z0-9 ]{3,20})", lowered):
            intent = InstructionIntent.ALTITUDE
            values["altitude_ft"] = _parse_flight_level(match.group(1))
            evidence["altitude_ft"] = match.group(0)
        elif match := re.search(r"\b(?:climb|descend|maintain).*?\b(\d{4,5})\b", lowered):
            intent = InstructionIntent.ALTITUDE
            values["altitude_ft"] = int(match.group(1))
            evidence["altitude_ft"] = match.group(0)

        if match := re.search(r"\bturn\s+(?:left|right)?\s*heading\s+([a-z0-9 ]{3,20})", lowered):
            intent = InstructionIntent.HEADING
            values["heading_deg"] = _parse_digits(match.group(1), max_digits=3)
            evidence["heading_deg"] = match.group(0)

        if match := re.search(r"\b(?:contact|monitor)\s+([a-z ]+)?\s*(\d{3}[.]\d{1,3})", lowered):
            intent = InstructionIntent.FREQUENCY
            values["frequency_mhz"] = float(match.group(2))
            evidence["frequency_mhz"] = match.group(0)

        if match := re.search(r"\bsquawk\s+([a-z0-9 ]{4,20})", lowered):
            intent = InstructionIntent.SQUAWK
            values["squawk"] = f"{_parse_digits(match.group(1), max_digits=4):04d}"
            evidence["squawk"] = match.group(0)

        if match := re.search(r"\brunway\s+([0-3]?\d[lr c]?)", lowered):
            intent = InstructionIntent.RUNWAY
            values["runway"] = match.group(1).replace(" ", "").upper()
            evidence["runway"] = match.group(0)

        if match := re.search(r"\b(?:speed|maintain)\s+([12]\d{2}|[a-z ]{5,20})\s+knots?", lowered):
            intent = InstructionIntent.SPEED
            values["speed_kt"] = _parse_digits(match.group(1), max_digits=3)
            evidence["speed_kt"] = match.group(0)

        status = InstructionStatus.CONFIRMED if gate_status == "accepted" else InstructionStatus.PENDING
        if gate_status == "ignored_other_callsign":
            status = InstructionStatus.IGNORED_OTHER_CALLSIGN

        confidence = 0.85 if values and status == InstructionStatus.CONFIRMED else 0.55 if values else 0.25
        instruction = ATCInstruction(
            callsign=callsign,
            raw_text=text,
            translation_zh=_basic_translation(intent, values),
            intent=intent,
            values=values,
            evidence=evidence,
            confidence=confidence,
            status=status,
        )
        instruction.readback_suggestion = build_readback(instruction)
        return instruction


def parse_with_gate(text: str, callsign: str = "BAW123", alternates: list[str] | None = None) -> ATCInstruction:
    gate = CallsignGate(callsign, alternates)
    decision = gate.decide(text)
    return AtcInstructionParser().parse(text, decision.canonical_callsign, decision.status)


def _parse_flight_level(text: str) -> int | None:
    digits = _parse_digits(text, max_digits=3)
    return digits * 100 if digits is not None else None


def _parse_digits(text: str, max_digits: int) -> int | None:
    raw_digits = re.findall(r"\d", text)
    if raw_digits:
        return int("".join(raw_digits[:max_digits]))
    words = re.findall(r"[a-z]+", text.lower())
    digits = [str(NUMBER_WORDS[word]) for word in words if word in NUMBER_WORDS]
    if not digits:
        return None
    return int("".join(digits[:max_digits]))


def _basic_translation(intent: InstructionIntent, values: dict[str, object]) -> str:
    if intent == InstructionIntent.ALTITUDE:
        return f"高度指令：{values.get('altitude_ft')} 英尺"
    if intent == InstructionIntent.HEADING:
        return f"航向指令：{values.get('heading_deg')} 度"
    if intent == InstructionIntent.FREQUENCY:
        return f"联系频率：{values.get('frequency_mhz')} MHz"
    if intent == InstructionIntent.SQUAWK:
        return f"应答机编码：{values.get('squawk')}"
    if intent == InstructionIntent.RUNWAY:
        return f"跑道：{values.get('runway')}"
    if intent == InstructionIntent.SPEED:
        return f"速度：{values.get('speed_kt')} 节"
    return "未识别到明确空管指令"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse ATC text into structured JSON.")
    parser.add_argument("text")
    parser.add_argument("--callsign", default="BAW123")
    args = parser.parse_args(argv)
    print(parse_with_gate(args.text, args.callsign).model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
