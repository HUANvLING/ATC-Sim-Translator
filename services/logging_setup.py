from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path


def configure_logging(logs_dir: str | Path = "logs") -> Path:
    root = Path(logs_dir)
    session_dir = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    log_path = session_dir / "atc-assistant.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return session_dir
