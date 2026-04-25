import json
import os
from datetime import datetime, timezone
from pathlib import Path


def _default_log_path() -> Path:
    return Path(os.getenv("APP_LOG_PATH", "logs/app_events.jsonl"))


def log_event(event_type: str, payload: dict):
    path = _default_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "payload": payload,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
