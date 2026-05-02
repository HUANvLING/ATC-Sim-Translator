from __future__ import annotations

import argparse

from packages.schema.atc import ATCInstruction, InstructionIntent


DIGIT_SPOKEN = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "niner",
}


def speak_digits(value: object) -> str:
    return " ".join(DIGIT_SPOKEN.get(ch, ch) for ch in str(value))


def build_readback(instruction: ATCInstruction) -> str:
    callsign = _spoken_callsign(instruction.callsign)
    values = instruction.values
    if instruction.intent == InstructionIntent.ALTITUDE and values.get("altitude_ft"):
        altitude = int(values["altitude_ft"])
        if altitude >= 18000 and altitude % 100 == 0:
            return f"Climb and maintain flight level {speak_digits(altitude // 100)}, {callsign}."
        return f"Climb and maintain {altitude} feet, {callsign}."
    if instruction.intent == InstructionIntent.HEADING and values.get("heading_deg") is not None:
        return f"Turn heading {speak_digits(int(values['heading_deg']))}, {callsign}."
    if instruction.intent == InstructionIntent.FREQUENCY and values.get("frequency_mhz"):
        return f"Contact on {values['frequency_mhz']}, {callsign}."
    if instruction.intent == InstructionIntent.SQUAWK and values.get("squawk"):
        return f"Squawk {speak_digits(values['squawk'])}, {callsign}."
    if instruction.intent == InstructionIntent.SPEED and values.get("speed_kt"):
        return f"Maintain {values['speed_kt']} knots, {callsign}."
    if instruction.intent == InstructionIntent.RUNWAY and values.get("runway"):
        return f"Runway {values['runway']}, {callsign}."
    return f"Roger, {callsign}." if callsign else "Roger."


def validate_readback(text: str, callsign: str | None, required_values: dict[str, object]) -> list[str]:
    errors: list[str] = []
    lowered = text.lower()
    if callsign and callsign.lower() not in lowered.replace(" ", ""):
        spoken_tail = " ".join(DIGIT_SPOKEN.get(ch, ch.lower()) for ch in callsign[3:])
        if spoken_tail not in lowered:
            errors.append("readback_missing_callsign")
    for key, value in required_values.items():
        if value is None:
            continue
        if str(value).lower() not in lowered and speak_digits(value) not in lowered:
            errors.append(f"readback_missing_{key}")
    return errors


def _spoken_callsign(callsign: str | None) -> str:
    if not callsign:
        return ""
    if len(callsign) >= 4 and callsign[:3].isalpha():
        return " ".join(DIGIT_SPOKEN.get(ch, ch.lower()) for ch in callsign[3:])
    return callsign


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a standard English readback from parsed text.")
    parser.add_argument("text")
    parser.add_argument("--callsign", default="BAW123")
    args = parser.parse_args(argv)
    from services.nlu.parser import parse_with_gate

    instruction = parse_with_gate(args.text, args.callsign)
    print(instruction.readback_suggestion)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
