from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from packages.schema.atc import ATCInstruction
from services.nlu.callsign import AIRLINE_CALLSIGNS, CallsignNormalizer


ATC_TRANSLATION_PROMPT = (
    "You are a flight-simulation ATC transcription cleanup, translation, and data extraction assistant. "
    "The ASR text is noisy: callsigns and digits are often misrecognized. "
    "Infer the most plausible aviation callsign from context instead of giving up. "
    "Use real-world style ICAO callsign conventions when possible: airline telephony plus digits should be normalized "
    "to an ICAO-style callsign, for example Speedbird -> BAW, American -> AAL, Delta -> DAL, United -> UAL, "
    "Lufthansa -> DLH, Air France -> AFR, Cathay -> CPA. "
    "Treat common ASR confusions as equivalent for digits and callsigns, such as to/too/two=2, for/four=4, "
    "tree/three=3, fife/five=5, niner/nine=9, oh/zero=0. "
    "If the callsign is incomplete, use the best plausible callsign from the heard airline name and tail digits; "
    "do not translate the callsign into Chinese. "
    "Translate ATC instructions into the requested target language directly; if the target language is Chinese, "
    "use clear operational Chinese. Translation is only one task: you must also extract structured operational data. "
    "In the values object, mark every ATC-relevant item that appears, using stable snake_case keys. "
    "Extract and label at least these categories when present: altitude_ft, flight_level, assigned_altitude, "
    "climb_or_descend, heading_deg, magnetic_heading_deg, turn_direction, course_deg, speed_kt, mach, "
    "speed_restriction, frequency_mhz, next_frequency_mhz, next_controller, squawk, runway, runway_side, "
    "takeoff_runway, landing_runway, departure_runway, arrival_runway, sid, star, transition, departure_procedure, "
    "arrival_procedure, approach_type, approach_clearance, taxi_route, taxiways, hold_short, crossing_clearance, "
    "line_up_and_wait, takeoff_clearance, landing_clearance, go_around, missed_approach, direct_to, waypoint, route, "
    "clearance_limit, departure_contact, tower_contact, ground_contact, approach_contact, center_contact, qnh_hpa, "
    "altimeter_inhg, transponder_mode, pushback, startup, readback_required, conditional_clearance, restriction, "
    "time_or_expect_time, and any other operational field that a pilot must act on. "
    "For each extracted value, include short evidence text in the evidence object when possible. "
    "All numeric values in the translation must use Arabic numerals, not Chinese numerals or English number words. "
    "Examples: flight level three five zero -> FL350; heading two seven zero -> 航向270; "
    "squawk four two one seven -> 应答机4217; one two four decimal eight -> 124.8; "
    "runway two seven left -> 跑道27L; maintain two five zero knots -> 保持250节. "
    "This is for flight simulation only."
)

ICAO_SPELLING_ALPHABET = {
    "alfa": "A",
    "alpha": "A",
    "bravo": "B",
    "charlie": "C",
    "delta": "D",
    "echo": "E",
    "foxtrot": "F",
    "golf": "G",
    "hotel": "H",
    "india": "I",
    "juliett": "J",
    "juliet": "J",
    "kilo": "K",
    "lima": "L",
    "mike": "M",
    "november": "N",
    "oscar": "O",
    "papa": "P",
    "quebec": "Q",
    "romeo": "R",
    "sierra": "S",
    "tango": "T",
    "uniform": "U",
    "victor": "V",
    "whiskey": "W",
    "x-ray": "X",
    "xray": "X",
    "yankee": "Y",
    "zulu": "Z",
}

PROCEDURE_AND_TAXIWAY_PROMPT = (
    "Flight context may include departure_airport and arrival_airport. "
    "When noisy ASR mentions a SID, STAR, transition, arrival, departure, approach, or runway procedure, "
    "use the provided airports as strong context and use your aviation knowledge of likely published procedures "
    "for those airports to infer the most plausible correct procedure name. "
    "Do not treat a guess as certain: put the normalized best guess in values.procedure_guess, the type in "
    "values.procedure_guess_type (sid/star/approach/transition/unknown), the airport used in "
    "values.procedure_guess_airport, and a conservative confidence in values.procedure_guess_confidence. "
    "If the heard text is too ambiguous, still provide the best plausible guess with low confidence and preserve "
    "the noisy source phrase in evidence.procedure_guess. "
    "For taxiways, normalize ICAO radiotelephony spelling words to taxiway letters: Alfa=A, Bravo=B, Charlie=C, "
    "Delta=D, Echo=E, Foxtrot=F, Golf=G, Hotel=H, India=I, Juliett=J, Kilo=K, Lima=L, Mike=M, November=N, "
    "Oscar=O, Papa=P, Quebec=Q, Romeo=R, Sierra=S, Tango=T, Uniform=U, Victor=V, Whiskey=W, X-ray=X, "
    "Yankee=Y, Zulu=Z. Correct likely ASR confusions such as alpha/alfa, Juliet/Juliett, x ray/X-ray, "
    "and output taxi_route/taxiways as normalized letters and numbers while keeping spoken evidence."
)

REALTIME_TRANSLATION_PROMPT = (
    "You are a low-latency flight-simulation ATC translator. Handle one noisy ASR radio message only. "
    "Return compact JSON only with keys: translation, callsign, speaker_kind, is_instruction, intent, values, "
    "evidence, readback_suggestion, confidence, language. "
    "speaker_kind is own, other, or unknown. intent is one of clearance, altitude, heading, speed, frequency, "
    "squawk, runway, taxi, other. Translate non-callsign content into the target language. Use Arabic numerals. "
    "Use Arabic numerals for every number. Infer the most plausible aviation callsign from noisy ASR. "
    "Normalize noisy aviation numbers and callsigns: to/too/two=2, tree/three=3, fife/five=5, niner/nine=9, "
    "oh/zero=0. Put extracted operational fields in values using snake_case keys, with short source snippets in "
    "evidence. Include runway, SID, STAR, approach, taxi route, heading, altitude, speed, frequency, squawk, "
    "handoff/controller, QNH/altimeter, restrictions, departure_procedure, arrival_procedure, takeoff_runway, "
    "and readback-relevant fields when present. "
    + PROCEDURE_AND_TAXIWAY_PROMPT
)


@dataclass(frozen=True)
class LLMProviderConfig:
    """Connection settings for an OpenAI-compatible LLM.

    OpenAI 兼容大模型接口的连接配置。
    """

    provider: str
    base_url: str
    api_key_env: str
    model: str
    timeout_seconds: int = 10
    api_key_value: str | None = None
    system_prompt: str = ATC_TRANSLATION_PROMPT

    @property
    def api_key(self) -> str | None:
        return self.api_key_value or os.getenv(self.api_key_env)


class LLMClient:
    """OpenAI-compatible Chat Completions client.

    OpenAI 兼容 Chat Completions 客户端，用于翻译、结构化与对话。
    """

    def __init__(self, config: LLMProviderConfig) -> None:
        self.config = config

    def parse_instruction(self, text: str, callsign: str, gate_status: str = "accepted") -> ATCInstruction:
        return self.parse_instruction_for_language(text, callsign, gate_status, "Chinese")

    def parse_instruction_for_language(
        self,
        text: str,
        callsign: str,
        gate_status: str = "accepted",
        target_language: str = "Chinese",
        alternates: list[str] | None = None,
        flight_context: dict[str, str] | None = None,
    ) -> ATCInstruction:
        self._require_api_key()
        return self._parse_remote(text, callsign, gate_status, target_language, alternates, flight_context)

    def chat(self, messages: list[dict[str, str]], system_prompt: str | None = None) -> str:
        """Send chat messages to the configured model. / 向配置的大模型发送对话消息。"""

        self._require_api_key()
        url = self._chat_completions_url()
        payload = {
            "model": self.config.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt or self.config.system_prompt},
                *messages,
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()

    def translate_text(self, text: str, target_language: str) -> str:
        """Translate text through the structured pipeline. / 通过结构化流程翻译文本。"""

        return self.translate_and_mark(text, target_language, own_callsign="").get("translation", "")

    def suggest_callsign_alternates(self, callsign: str, existing: list[str] | None = None) -> list[str]:
        """Suggest spoken callsign variants with local and online context.

        结合本地规则与在线航司信息，生成呼号常见读法。
        """

        self._require_api_key()
        normalized = str(callsign or "").strip().upper()
        if not normalized:
            return []
        airline_info = _lookup_airline_info(normalized)
        local_variants = _local_callsign_variants(normalized, airline_info)
        payload = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You generate spoken callsign variants for flight-simulation ATC ASR cleanup. "
                        "Return only JSON with key alternate_callsigns. "
                        "Use the provided online airline lookup when available. "
                        "Include concise realistic spoken forms, airline telephony callsign, ICAO/IATA abbreviations, "
                        "airline name variants, common ASR-friendly variants, and useful multilingual variants. "
                        "If the input has no flight number, do not invent one; generate airline/callsign variants only. "
                        "Do not include explanations. Do not include more than 8 variants. "
                        "The UI will replace the user's old list with your returned list. "
                        "Use aviation phraseology and keep each variant short."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "callsign": normalized,
                            "online_airline_lookup": airline_info,
                            "locally_generated_seed_variants": local_variants,
                            "previous_alternate_callsigns": existing or [],
                            "examples": {
                                "BAW123": [
                                    "Speedbird 123",
                                    "Speedbird one two three",
                                    "British Airways 123",
                                    "BAW 123",
                                    "BA 123",
                                    "英航 123",
                                ],
                                "CPA456": ["Cathay 456", "Cathay four five six", "CPA 456", "国泰 456"],
                            },
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self._chat_completions_url(),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = str(data["choices"][0]["message"]["content"]).strip()
        parsed = json.loads(content)
        values = parsed.get("alternate_callsigns", [])
        if not isinstance(values, list):
            return []
        return _dedupe_variants([*local_variants, *[str(value).strip() for value in values]])[:10]

    def translate_and_mark(
        self,
        text: str,
        target_language: str,
        own_callsign: str,
        alternates: list[str] | None = None,
        flight_context: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self._require_api_key()
        url = self._chat_completions_url()
        payload = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        REALTIME_TRANSLATION_PROMPT
                        + " "
                        f"Target language: {target_language}. "
                        f"{_callsign_prompt_context(own_callsign, alternates)} "
                        f"{_flight_context_prompt(flight_context)} "
                        "If callsign equals the configured own callsign or an alternate form, speaker_kind must be own. "
                        "Never return timestamps or metadata as the translation."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "raw_text": text,
                            "target_language": target_language,
                            "own_callsign": own_callsign,
                            "alternate_callsigns": alternates or [],
                            "flight_context": _clean_flight_context(flight_context),
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = str(data["choices"][0]["message"]["content"]).strip()
        parsed = json.loads(content)
        translation = str(parsed.get("translation", "")).strip()
        if not translation:
            raise ValueError("LLM returned an empty translation.")
        speaker_kind = str(parsed.get("speaker_kind", "unknown")).strip().lower()
        if speaker_kind not in {"own", "other", "unknown"}:
            speaker_kind = "unknown"
        returned_callsign = str(parsed.get("callsign") or "").strip() or None
        if returned_callsign and _matches_own_or_alternate(returned_callsign, own_callsign, alternates):
            speaker_kind = "own"
        return {
            "translation": translation,
            "callsign": returned_callsign,
            "speaker_kind": speaker_kind,
            "is_instruction": bool(parsed.get("is_instruction", False)),
            "intent": str(parsed.get("intent", "other")).strip().lower() or "other",
            "values": parsed.get("values") if isinstance(parsed.get("values"), dict) else {},
            "evidence": parsed.get("evidence") if isinstance(parsed.get("evidence"), dict) else {},
            "readback_suggestion": str(parsed.get("readback_suggestion") or "").strip() or None,
            "confidence": _clamp_confidence(parsed.get("confidence")),
            "language": str(parsed.get("language") or "en").strip() or "en",
        }

    def _parse_remote(
        self,
        text: str,
        callsign: str,
        gate_status: str,
        target_language: str,
        alternates: list[str] | None = None,
        flight_context: dict[str, str] | None = None,
    ) -> ATCInstruction:
        url = self._chat_completions_url()
        schema = ATCInstruction.model_json_schema()
        payload = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        self.config.system_prompt
                        + f" Translate the instruction into {target_language}. "
                        + " Return only JSON that matches the schema. "
                        + " Put the translated text in the translation_zh field even when the target is not Chinese. "
                        "Use Arabic numerals for every number in translation_zh and extracted values. "
                        "For callsign only, infer the best plausible normalized aviation callsign from noisy ASR. "
                        + _callsign_prompt_context(callsign, alternates)
                        + " "
                        "Put all extracted ATC operational fields into values with snake_case keys, and put the exact "
                        "source phrase for each field into evidence. Include multiple fields from the same instruction; "
                        "do not reduce a clearance to only one intent when it contains runway, SID, altitude, heading, "
                        "speed, frequency, squawk, taxi route, or contact instructions. "
                        "For instruction values, do not invent missing values; use null and lower confidence when unsure."
                        + " "
                        + _flight_context_prompt(flight_context)
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "callsign": callsign,
                            "alternate_callsigns": alternates or [],
                            "raw_text": text,
                            "target_language": target_language,
                            "flight_context": _clean_flight_context(flight_context),
                            "schema": schema,
                        }
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        parsed["callsign"] = callsign
        parsed["raw_text"] = text
        parsed["status"] = "confirmed" if gate_status == "accepted" else "pending"
        return ATCInstruction.model_validate(parsed)

    def _require_api_key(self) -> None:
        if not self.config.api_key:
            raise RuntimeError("LLM API key is required. Configure it in Settings before using translation.")

    def _chat_completions_url(self) -> str:
        base_url = self.config.base_url.rstrip("/")
        if base_url.endswith("/chat/completions"):
            return base_url
        if base_url.endswith("/v1"):
            return base_url + "/chat/completions"
        return base_url + "/v1/chat/completions"


def _callsign_prompt_context(own_callsign: str, alternates: list[str] | None = None) -> str:
    own = str(own_callsign or "").strip() or "unknown"
    cleaned_alternates = [str(item).strip() for item in alternates or [] if str(item).strip()]
    if cleaned_alternates:
        return (
            f"The user's configured own callsign is {own}. "
            f"Configured spoken/alternate forms are: {', '.join(cleaned_alternates)}. "
            "When ASR is ambiguous, compare the heard text against these configured forms first, "
            "then infer whether the speaker is own, other, or unknown. "
            "Hard rule: if the normalized callsign you output is exactly the configured own callsign, "
            "or if the heard callsign matches any configured spoken/alternate form, speaker_kind must be own. "
            "Never label the configured own callsign as other."
        )
    return (
        f"The user's configured own callsign is {own}. "
        "When ASR is ambiguous, compare the heard text against this configured callsign first, "
        "then infer whether the speaker is own, other, or unknown. "
        "Hard rule: if the normalized callsign you output is exactly the configured own callsign, "
        "speaker_kind must be own. Never label the configured own callsign as other."
    )


def _clean_flight_context(flight_context: dict[str, str] | None = None) -> dict[str, str]:
    if not isinstance(flight_context, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key in ("departure_airport", "arrival_airport"):
        value = str(flight_context.get(key, "") or "").strip().upper()
        if value:
            cleaned[key] = value
    return cleaned


def _flight_context_prompt(flight_context: dict[str, str] | None = None) -> str:
    cleaned = _clean_flight_context(flight_context)
    if not cleaned:
        return PROCEDURE_AND_TAXIWAY_PROMPT
    departure = cleaned.get("departure_airport", "unknown")
    arrival = cleaned.get("arrival_airport", "unknown")
    return (
        f"The user's flight context is departure_airport={departure}, arrival_airport={arrival}. "
        + PROCEDURE_AND_TAXIWAY_PROMPT
    )


def _clamp_confidence(value: object) -> float:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, number))


def _same_callsign(left: str, right: str) -> bool:
    normalizer = CallsignNormalizer()
    return bool(left and right and normalizer.canonical(left) == normalizer.canonical(right))


def _matches_own_or_alternate(value: str, own_callsign: str, alternates: list[str] | None = None) -> bool:
    normalizer = CallsignNormalizer()
    normalized_value = normalizer.normalize(value)
    if _same_callsign(value, own_callsign):
        return True
    for alternate in alternates or []:
        if normalized_value == normalizer.normalize(str(alternate)):
            return True
        if normalizer.canonical(value) == normalizer.canonical(str(alternate)):
            return True
    return False


def _lookup_airline_info(callsign: str) -> dict[str, Any]:
    normalized = callsign.upper().replace(" ", "")
    code = _airline_code_from_input(normalized)
    candidates = []
    if callsign:
        candidates.append(f"https://api.adsbdb.com/v0/callsign/{callsign}")
    if code:
        candidates.append(f"https://api.adsbdb.com/v0/airline/{code}")
    for url in candidates:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "atc-assistant/0.1"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        airline = _extract_airline_info(data)
        if airline:
            airline["lookup_url"] = url
            return airline
    return {"icao": code} if code else {}


def _airline_code_from_input(value: str) -> str:
    if match := re.match(r"^([A-Z]{3})\d+", value):
        return match.group(1)
    if value in AIRLINE_CALLSIGNS:
        return value
    lowered = value.lower()
    for code, telephony in AIRLINE_CALLSIGNS.items():
        if lowered == telephony.replace(" ", "") or lowered == telephony:
            return code
    airline_aliases = {
        "CATHAY": "CPA",
        "CATHAYPACIFIC": "CPA",
        "国泰": "CPA",
        "國泰": "CPA",
        "BRITISHAIRWAYS": "BAW",
        "SPEEDBIRD": "BAW",
        "英航": "BAW",
        "AIRFRANCE": "AFR",
        "法航": "AFR",
        "LUFTHANSA": "DLH",
        "汉莎": "DLH",
    }
    return airline_aliases.get(value, "")


def _extract_airline_info(data: object) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    response = data.get("response")
    if isinstance(response, list) and response:
        item = response[0]
        return dict(item) if isinstance(item, dict) else {}
    if isinstance(response, dict):
        route = response.get("flightroute")
        if isinstance(route, dict) and isinstance(route.get("airline"), dict):
            return dict(route["airline"])
        airline = response.get("airline")
        if isinstance(airline, dict):
            return dict(airline)
    return {}


def _local_callsign_variants(callsign: str, airline_info: dict[str, Any]) -> list[str]:
    compact = callsign.upper().replace(" ", "")
    match = re.match(r"^([A-Z]{2,3})(\d+)$", compact)
    if not match:
        code = str(airline_info.get("icao") or _airline_code_from_input(compact)).strip().upper()
        telephony = str(airline_info.get("callsign") or AIRLINE_CALLSIGNS.get(code, "")).strip().title()
        name = str(airline_info.get("name") or "").strip()
        iata = str(airline_info.get("iata") or "").strip().upper()
        variants = [telephony, compact, code, iata, name]
        variants.extend(_localized_airline_variants(code, name, telephony))
        return _dedupe_variants(variants)
    code, digits = match.groups()
    spaced_digits = " ".join(digits)
    spoken_digits = _spoken_digits(digits)
    number = str(int(digits)) if digits.isdigit() else digits
    telephony = str(airline_info.get("callsign") or "").strip().title()
    name = str(airline_info.get("name") or "").strip()
    iata = str(airline_info.get("iata") or "").strip().upper()
    icao = str(airline_info.get("icao") or code).strip().upper()
    variants = [
        compact,
        f"{icao} {digits}",
        f"{icao} {spaced_digits}",
    ]
    if iata:
        variants.extend([f"{iata} {digits}", f"{iata} {spaced_digits}"])
    if telephony:
        variants.extend([f"{telephony} {digits}", f"{telephony} {spoken_digits}", f"{telephony} {number}"])
    if name:
        variants.extend([f"{name} {digits}", f"{name} {number}"])
        for localized in _localized_airline_variants(icao, name, telephony):
            variants.append(f"{localized} {digits}")
    return _dedupe_variants(variants)


def _localized_airline_variants(code: str, name: str, telephony: str) -> list[str]:
    haystack = f"{code} {name} {telephony}".lower()
    variants: list[str] = []
    if code == "CPA" or "cathay" in haystack:
        variants.extend(["国泰", "國泰", "国泰航空", "國泰航空"])
    if code == "BAW" or "british airways" in haystack or "speedbird" in haystack:
        variants.extend(["英航", "英国航空"])
    if code == "AFR" or "air france" in haystack:
        variants.extend(["法航", "法国航空"])
    if code == "DLH" or "lufthansa" in haystack:
        variants.extend(["汉莎", "汉莎航空"])
    return variants


def _spoken_digits(digits: str) -> str:
    words = {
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
    return " ".join(words.get(ch, ch) for ch in digits)


def _dedupe_variants(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result
