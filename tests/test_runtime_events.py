from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime

from src.events import RuntimeEvent


def test_runtime_event_exposes_ui_time_text() -> None:
    event = RuntimeEvent(
        event_type="step_started",
        message="Starting",
        timestamp="2026-07-13T12:34:56+00:00",
    )

    parsed = datetime.strptime(event.time_text, "%H:%M:%S")
    assert parsed.hour >= 0
    assert parsed.minute == 34
    assert parsed.second == 56


def test_runtime_event_defaults_data_to_dict_for_ui_handlers() -> None:
    event = RuntimeEvent(event_type="observation", message="Observed", data=None)

    assert event.data == {}
    assert event.data.get("missing") is None


def test_runtime_event_audit_json_does_not_need_duplicate_time_text() -> None:
    event = RuntimeEvent(event_type="verification", message="OK")
    payload = json.loads(json.dumps(asdict(event), ensure_ascii=False))

    assert "timestamp" in payload
    assert "time_text" not in payload
