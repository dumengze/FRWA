"""Load persisted mission runs so Stop can be followed by Continue."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.models import (
    Capability,
    ExecutionReceipt,
    FailureKind,
    MissionPlan,
    RiskLevel,
    StepContract,
    StepKind,
    StepRecord,
    StepStatus,
    VerificationReport,
)
from src.operator_data import initialize_operator_inputs


def load_plan(run_dir: str | Path) -> MissionPlan:
    path = Path(run_dir) / "plan.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("plan.json is not an object.")
    steps_raw = raw.get("steps") or []
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ValueError("plan.json has no steps.")
    steps = tuple(_step_from_dict(item) for item in steps_raw if isinstance(item, dict))
    params = initialize_operator_inputs(dict(raw.get("parameters") or {}))
    return MissionPlan(
        mission_id=str(raw.get("mission_id") or Path(run_dir).name),
        profile=str(raw.get("profile") or ""),
        instruction=str(raw.get("instruction") or ""),
        summary=str(raw.get("summary") or ""),
        parameters=params,
        steps=steps,
        planning_context=dict(raw.get("planning_context") or {}),
    )


def load_records(run_dir: str | Path) -> list[StepRecord]:
    path = Path(run_dir) / "records.jsonl"
    if not path.exists():
        return []
    records: list[StepRecord] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            records.append(_record_from_dict(raw))
    return records


def passed_step_keys(records: list[StepRecord]) -> set[str]:
    return {record.step_key for record in records if record.verification.passed}


def resume_index(plan: MissionPlan, records: list[StepRecord]) -> int:
    """Index of the first step that has not passed yet."""
    done = passed_step_keys(records)
    for index, step in enumerate(plan.steps):
        if step.key not in done:
            return index
    return len(plan.steps)


def can_continue(run_dir: str | Path | None) -> bool:
    if run_dir is None:
        return False
    root = Path(run_dir)
    if not (root / "plan.json").exists():
        return False
    try:
        plan = load_plan(root)
        records = load_records(root)
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return resume_index(plan, records) < len(plan.steps)


def load_resume(run_dir: str | Path) -> tuple[MissionPlan, list[StepRecord], int]:
    root = Path(run_dir)
    plan = load_plan(root)
    records = load_records(root)
    index = resume_index(plan, records)
    if index >= len(plan.steps):
        raise ValueError("Every step in this run already passed; nothing left to continue.")
    return plan, records, index


def write_run_state(
    run_dir: str | Path,
    *,
    status: str,
    resume_at: int,
    step_key: str = "",
    failure: str = "",
) -> None:
    payload = {
        "status": status,
        "resume_index": int(resume_at),
        "resume_step_key": step_key,
        "can_continue": status in {"stopped", "failed"} and bool(step_key or resume_at >= 0),
        "failure": failure,
    }
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "run_state.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _step_from_dict(data: dict[str, Any]) -> StepContract:
    caps_raw = data.get("required_capabilities") or []
    capabilities: list[Capability] = []
    for item in caps_raw:
        text = str(item).strip()
        if not text:
            continue
        try:
            capabilities.append(Capability(text))
        except ValueError:
            continue
    return StepContract(
        key=str(data["key"]),
        title=str(data.get("title") or data["key"]),
        description=str(data.get("description") or ""),
        kind=StepKind(str(data.get("kind") or "cli")),
        action=str(data.get("action") or ""),
        verification=str(data.get("verification") or ""),
        risk=RiskLevel(str(data.get("risk") or "LOW")),
        target_key=str(data.get("target_key") or ""),
        depends_on=tuple(str(item) for item in (data.get("depends_on") or []) if str(item).strip()),
        required_params=tuple(
            str(item) for item in (data.get("required_params") or []) if str(item).strip()
        ),
        required_capabilities=tuple(capabilities),
        timeout_s=int(data.get("timeout_s") or 60),
        safe_to_retry=bool(data.get("safe_to_retry", True)),
        physical_motion=bool(data.get("physical_motion", False)),
        skippable=bool(data.get("skippable", True)),
        skip_param=str(data.get("skip_param") or ""),
    )


def _record_from_dict(data: dict[str, Any]) -> StepRecord:
    receipt_raw = data.get("receipt") if isinstance(data.get("receipt"), dict) else {}
    verification_raw = data.get("verification") if isinstance(data.get("verification"), dict) else {}
    failure_kind_text = str(verification_raw.get("failure_kind") or FailureKind.NONE.value)
    try:
        failure_kind = FailureKind(failure_kind_text)
    except ValueError:
        failure_kind = FailureKind.ACTION_FAILED
    status_text = str(data.get("status") or StepStatus.FAILED.value)
    try:
        status = StepStatus(status_text)
    except ValueError:
        status = StepStatus.FAILED
    return StepRecord(
        step_key=str(data.get("step_key") or ""),
        title=str(data.get("title") or ""),
        status=status,
        attempt=int(data.get("attempt") or 1),
        receipt=ExecutionReceipt(
            bool(receipt_raw.get("ok")),
            bool(receipt_raw.get("executed")),
            str(receipt_raw.get("message") or ""),
            dict(receipt_raw.get("evidence") or {}),
        ),
        verification=VerificationReport(
            bool(verification_raw.get("passed")),
            failure_kind,
            str(verification_raw.get("explanation") or ""),
            dict(verification_raw.get("evidence") or {}),
        ),
    )
