"""Small event bus and append-only audit writer."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class RuntimeEvent:
    event_type: str
    message: str
    step_key: str = ""
    data: dict[str, Any] | None = None
    timestamp: str = ""

    def __post_init__(self) -> None:
        if self.data is None:
            object.__setattr__(self, "data", {})
        if not self.timestamp:
            object.__setattr__(self, "timestamp", datetime.now(timezone.utc).isoformat())

    @property
    def time_text(self) -> str:
        """Return a compact local time string for UI event feeds.

        RuntimeEvent stores an ISO timestamp for audit logs. Older UI code expects
        a preformatted ``time_text`` field, so keeping this as a property makes
        the event contract stable without duplicating state in the audit record.
        """
        try:
            value = self.timestamp
            if value.endswith("Z"):
                value = value[:-1] + "+00:00"
            dt = datetime.fromisoformat(value)
            return dt.astimezone().strftime("%H:%M:%S")
        except (TypeError, ValueError):
            return datetime.now().strftime("%H:%M:%S")


class EventSink:
    def __init__(
        self,
        callback: Callable[[RuntimeEvent], None] | None = None,
        audit_path: Path | None = None,
    ) -> None:
        self.callback = callback
        self.audit_path = audit_path
        if audit_path:
            audit_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        event_type: str,
        message: str,
        *,
        step_key: str = "",
        data: dict[str, Any] | None = None,
        audit: bool = True,
    ) -> None:
        event = RuntimeEvent(event_type=event_type, message=message, step_key=step_key, data=data or {})
        if self.audit_path and audit:
            with self.audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(event), ensure_ascii=False, default=str) + "\n")
        if self.callback:
            self.callback(event)
