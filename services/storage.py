from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from packages.schema.atc import ATCInstruction


class SessionStore:
    """Small SQLite event store used by CLI and desktop UI.

    CLI 与桌面界面共用的轻量 SQLite 会话存储。
    """

    def __init__(self, db_path: str | Path = "data/atc_assistant.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS instructions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    callsign TEXT,
                    raw_text TEXT NOT NULL,
                    translation_zh TEXT,
                    intent TEXT NOT NULL,
                    values_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL,
                    audio_path TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    raw_text TEXT NOT NULL,
                    translation TEXT,
                    speaker_kind TEXT NOT NULL,
                    callsign TEXT,
                    is_instruction INTEGER NOT NULL DEFAULT 0,
                    audio_path TEXT
                )
                """
            )

    def add_instruction(self, instruction: ATCInstruction) -> int:
        """Persist one structured instruction. / 保存一条结构化指令。"""

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO instructions (
                    callsign, raw_text, translation_zh, intent, values_json,
                    confidence, status, audio_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    instruction.callsign,
                    instruction.raw_text,
                    instruction.translation_zh,
                    instruction.intent.value,
                    json.dumps(instruction.values, ensure_ascii=False),
                    instruction.confidence,
                    instruction.status.value,
                    instruction.audio_path,
                ),
            )
            return int(cur.lastrowid)

    def list_instructions(self, limit: int = 100) -> list[dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM instructions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_chat_message(self, role: str, content: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO chat_messages (role, content) VALUES (?, ?)",
                (role, content),
            )
            return int(cur.lastrowid)

    def list_chat_messages(self, limit: int = 100) -> list[dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM chat_messages ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_conversation_entry(
        self,
        raw_text: str,
        translation: str | None,
        speaker_kind: str,
        callsign: str | None = None,
        is_instruction: bool = False,
        audio_path: str | None = None,
    ) -> int:
        """Persist one raw conversation/history row. / 保存一条原始对话/历史记录。"""

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversation_history (
                    raw_text, translation, speaker_kind, callsign, is_instruction, audio_path
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (raw_text, translation, speaker_kind, callsign, int(is_instruction), audio_path),
            )
            return int(cur.lastrowid)

    def list_conversation_entries(self, limit: int = 200) -> list[dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM conversation_history ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def clear_history(self) -> None:
        """Clear user-visible history tables. / 清空界面可见历史表。"""

        with self._connect() as conn:
            conn.execute("DELETE FROM conversation_history")
            conn.execute("DELETE FROM instructions")

    def list_audio_paths(self) -> list[str]:
        """Return audio paths still referenced by history. / 返回历史中仍引用的音频路径。"""

        paths: list[str] = []
        with self._connect() as conn:
            for table in ["conversation_history", "instructions"]:
                rows = conn.execute(
                    f"SELECT audio_path FROM {table} WHERE audio_path IS NOT NULL AND audio_path != ''"
                ).fetchall()
                paths.extend(str(row["audio_path"]) for row in rows if row["audio_path"])
        return paths
