from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from difflib import SequenceMatcher


AIRLINE_CALLSIGNS = {
    "BAW": "speedbird",
    "AAL": "american",
    "DAL": "delta",
    "UAL": "united",
    "DLH": "lufthansa",
    "AFR": "air france",
    "CPA": "cathay",
}

DIGIT_WORDS = {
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

WORD_DIGITS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "to": "2",
    "too": "2",
    "three": "3",
    "tree": "3",
    "four": "4",
    "for": "4",
    "five": "5",
    "fife": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "ate": "8",
    "nine": "9",
    "niner": "9",
}


@dataclass(frozen=True)
class CallsignDecision:
    """Result of ownship callsign gating. / 本机呼号门控判断结果。"""

    status: str
    score: float
    canonical_callsign: str
    matched_text: str | None = None
    reason: str = ""


class CallsignNormalizer:
    """Normalize noisy ASR callsign text into comparable forms.

    将 ASR 中可能出错的呼号文本规范化，便于比较。
    """

    def normalize(self, text: str) -> str:
        """Map digit words and remove punctuation. / 映射数字读法并移除标点。"""

        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        merged: list[str] = []
        for token in tokens:
            if token in WORD_DIGITS:
                merged.append(WORD_DIGITS[token])
            else:
                merged.append(token)
        return " ".join(merged)

    def canonical(self, callsign: str) -> str:
        """Convert a callsign to ICAO-like compact form. / 转为类似 ICAO 的紧凑呼号。"""

        compact = re.sub(r"[^A-Za-z0-9]", "", callsign).upper()
        if len(compact) >= 4 and compact[:3].isalpha() and compact[3:].isdigit():
            return compact
        normalized = self.normalize(callsign)
        words = normalized.split()
        if not words:
            return compact
        for code, spoken in AIRLINE_CALLSIGNS.items():
            spoken_words = spoken.split()
            if words[: len(spoken_words)] == spoken_words:
                digits = "".join(w for w in words[len(spoken_words) :] if w.isdigit())
                if digits:
                    return f"{code}{digits}"
        return compact or normalized.upper()

    def spoken_forms(self, canonical_callsign: str, alternates: list[str] | None = None) -> list[str]:
        """Generate accepted spoken variants. / 生成可接受的常见读法。"""

        forms = set()
        canonical = self.canonical(canonical_callsign)
        forms.add(self.normalize(canonical))
        if len(canonical) >= 4 and canonical[:3] in AIRLINE_CALLSIGNS:
            digits = " ".join(DIGIT_WORDS.get(ch, ch.lower()) for ch in canonical[3:])
            forms.add(f"{AIRLINE_CALLSIGNS[canonical[:3]]} {digits}")
            forms.add(f"{AIRLINE_CALLSIGNS[canonical[:3]]} {canonical[3:]}")
            forms.add(" ".join(canonical[3:]))
        for alt in alternates or []:
            forms.add(self.normalize(alt))
        return sorted(forms, key=len, reverse=True)


class CallsignGate:
    """Decide whether ASR text is addressed to ownship.

    判断识别文本是否是在呼叫本机。
    """

    def __init__(self, own_callsign: str, alternates: list[str] | None = None, lock_seconds: int = 30) -> None:
        self.normalizer = CallsignNormalizer()
        self.canonical_callsign = self.normalizer.canonical(own_callsign)
        self.forms = self.normalizer.spoken_forms(self.canonical_callsign, alternates)
        self.lock_seconds = lock_seconds
        self._last_full_hit_ms: int | None = None

    def decide(self, text: str, timestamp_ms: int | None = None) -> CallsignDecision:
        """Return accepted/pending/ignored status for one phrase. / 返回一句话的呼号判断状态。"""

        normalized = self.normalizer.normalize(text)
        for form in self.forms:
            if form and form in normalized:
                if len(form.split()) > 1 or any(ch.isalpha() for ch in form):
                    self._last_full_hit_ms = timestamp_ms
                return CallsignDecision("accepted", 1.0, self.canonical_callsign, form, "full_or_alternate_callsign")

        tail = self.canonical_callsign[3:] if len(self.canonical_callsign) > 3 else ""
        tail_words = " ".join(DIGIT_WORDS.get(ch, ch) for ch in tail)
        if tail and (tail in normalized.split() or tail_words in normalized):
            if self._is_context_locked(timestamp_ms):
                return CallsignDecision("accepted", 0.72, self.canonical_callsign, tail, "tail_number_context_lock")
            return CallsignDecision("pending", 0.45, self.canonical_callsign, tail, "tail_number_without_context")

        if _looks_like_other_callsign(normalized, self.canonical_callsign):
            return CallsignDecision("ignored_other_callsign", 0.9, self.canonical_callsign, None, "other_callsign_detected")

        ratio = max((SequenceMatcher(None, normalized, form).ratio() for form in self.forms), default=0.0)
        if ratio >= 0.82:
            return CallsignDecision("pending", ratio, self.canonical_callsign, None, "fuzzy_callsign_match")
        return CallsignDecision("pending", 0.0, self.canonical_callsign, None, "no_callsign")

    def _is_context_locked(self, timestamp_ms: int | None) -> bool:
        if self._last_full_hit_ms is None:
            return False
        if timestamp_ms is None:
            return True
        return 0 <= timestamp_ms - self._last_full_hit_ms <= self.lock_seconds * 1000


def _looks_like_other_callsign(normalized: str, own: str) -> bool:
    airline_words = "|".join(re.escape(v) for v in AIRLINE_CALLSIGNS.values())
    return bool(re.search(rf"\b({airline_words})\b\s+(zero|one|two|three|tree|four|five|six|seven|eight|nine|niner|\d)", normalized)) and own.lower() not in normalized


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test callsign normalization and gating.")
    parser.add_argument("text")
    parser.add_argument("--callsign", default="BAW123")
    args = parser.parse_args(argv)
    print(CallsignGate(args.callsign).decide(args.text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
