from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class PipelineEvent:
    """A simple event envelope keeps CLI, storage, and UI integration consistent."""

    kind: str
    payload: dict[str, Any]
    created_at: str = datetime.now(timezone.utc).isoformat()
