from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("settings.yaml")
EXAMPLE_CONFIG_PATH = Path("settings.example.yaml")


@dataclass(frozen=True)
class AppConfig:
    """Typed wrapper around raw YAML configuration.

    YAML 原始配置的轻量封装，集中提供常用路径与脱敏输出。
    """

    raw: dict[str, Any]

    @property
    def logs_dir(self) -> Path:
        return Path(self.raw.get("runtime", {}).get("logs_dir", "logs"))

    @property
    def callsign(self) -> str:
        return str(self.raw.get("pilot", {}).get("callsign", "")).strip()

    @property
    def llm_api_key_env(self) -> str:
        return str(self.raw.get("llm", {}).get("api_key_env", "")).strip()

    def sanitized(self) -> dict[str, Any]:
        """Return config without API secrets. / 返回移除 API 密钥后的配置。"""

        data = _deep_copy(self.raw)
        llm = data.get("llm")
        if isinstance(llm, dict):
            env_name = str(llm.get("api_key_env", "")).strip()
            direct_key = str(llm.get("api_key", "")).strip()
            if env_name or direct_key:
                llm["api_key_present"] = bool(direct_key or os.getenv(env_name))
            llm.pop("api_key", None)
        return data

    @property
    def database_path(self) -> Path:
        return Path(self.raw.get("runtime", {}).get("database_path", "data/atc_assistant.sqlite3"))


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load YAML config from disk. / 从磁盘读取 YAML 配置。"""

    config_path = Path(path)
    if not config_path.exists():
        if config_path == DEFAULT_CONFIG_PATH and EXAMPLE_CONFIG_PATH.exists():
            config_path = EXAMPLE_CONFIG_PATH
        else:
            raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")
    return AppConfig(raw=raw)


def save_config(config: AppConfig | dict[str, Any], path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    """Write YAML config to disk. / 将 YAML 配置写回磁盘。"""

    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    raw = config.raw if isinstance(config, AppConfig) else config
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False, allow_unicode=True)
    return config_path


def _deep_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _deep_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deep_copy(v) for v in value]
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the effective sanitized configuration.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    args = parser.parse_args(argv)

    config = load_config(args.config)
    print(yaml.safe_dump(config.sanitized(), sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
