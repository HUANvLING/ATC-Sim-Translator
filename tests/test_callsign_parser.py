from services.nlu.callsign import CallsignGate, CallsignNormalizer
from services.nlu.parser import parse_with_gate


def test_callsign_normalizer_maps_spoken_airline_to_canonical():
    assert CallsignNormalizer().canonical("Speedbird one two three") == "BAW123"


def test_callsign_gate_accepts_full_callsign():
    decision = CallsignGate("BAW123", ["Speedbird 123"]).decide(
        "Speedbird one two three, climb flight level three five zero."
    )

    assert decision.status == "accepted"
    assert decision.canonical_callsign == "BAW123"


def test_parser_extracts_altitude_and_readback():
    instruction = parse_with_gate("Speedbird one two three, climb flight level three five zero.", "BAW123")

    assert instruction.values["altitude_ft"] == 35000
    assert instruction.intent.value == "altitude"
    assert "flight level three five zero" in instruction.readback_suggestion.lower()
