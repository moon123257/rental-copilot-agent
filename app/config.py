from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE pairs without overriding real environment variables."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    db_path: Path
    trace_dir: Path
    planner_mode: str
    ai_base_url: str
    ai_api_key: str
    ai_model: str
    ai_timeout_seconds: float = 30.0
    max_steps: int = 6

    @classmethod
    def from_env(cls) -> "Settings":
        _load_env_file(ROOT / ".env")
        db_value = os.getenv("AGENT_DB_PATH", "data/rental_copilot.db")
        trace_value = os.getenv("AGENT_TRACE_DIR", "traces")
        db_path = Path(db_value)
        trace_dir = Path(trace_value)
        if not db_path.is_absolute():
            db_path = ROOT / db_path
        if not trace_dir.is_absolute():
            trace_dir = ROOT / trace_dir
        return cls(
            db_path=db_path,
            trace_dir=trace_dir,
            planner_mode=os.getenv("AGENT_PLANNER", "auto").strip().lower(),
            ai_base_url=os.getenv("AI_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
            ai_api_key=os.getenv("AI_API_KEY", "").strip(),
            ai_model=os.getenv("AI_MODEL", "deepseek-chat").strip(),
            ai_timeout_seconds=float(os.getenv("AI_TIMEOUT_SECONDS", "30")),
            max_steps=int(os.getenv("AGENT_MAX_STEPS", "6")),
        )
