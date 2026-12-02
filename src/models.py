"""Typed contracts shared by planning, execution, verification, and the UI.

The runtime uses immutable mission contracts and append-only execution records.
The language model may interpret intent, but executable actions come only from the
workflow catalog.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class StepKind(str, Enum):
    WAIT = "wait"
    CLI = "cli"
    VERIFY = "verify"
    HANDOFF = "handoff"


class Capability(str, Enum):
    COMMAND_EXECUTION = "command_execution"
    FILESYSTEM_WRITE = "filesystem_write"
    EXTERNAL_TOOL = "external_tool"
    HUMAN_HANDOFF = "human_handoff"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    BLOCKED = "blocked"


class FailureKind(str, Enum):
    NONE = "none"
    INPUT_INVALID = "input_invalid"
    PERMISSION_DENIED = "permission_denied"
    ACTION_FAILED = "action_failed"
    COMMAND_FAILED = "command_failed"
    ARTIFACT_MISSING = "artifact_missing"
    QUALITY_INSUFFICIENT = "quality_insufficient"
    TIMEOUT = "timeout"
    STATE_MISMATCH = "state_mismatch"
    MODEL_UNAVAILABLE = "model_unavailable"
    EXTERNAL_SOFTWARE_ERROR = "external_software_error"


@dataclass(frozen=True)
class StepContract:
    key: str
    title: str
    description: str
    kind: StepKind
    action: str
    verification: str
    risk: RiskLevel = RiskLevel.LOW
    target_key: str = ""
    depends_on: tuple[str, ...] = ()
    required_params: tuple[str, ...] = ()
    required_capabilities: tuple[Capability, ...] = ()
    timeout_s: int = 60
    safe_to_retry: bool = True
    physical_motion: bool = False
    skippable: bool = True
    skip_param: str = ""


@dataclass(frozen=True)
class MissionPlan:
    mission_id: str
    profile: str
    instruction: str
    summary: str
    parameters: dict[str, Any]
    steps: tuple[StepContract, ...]
    planning_context: dict[str, Any] = field(default_factory=dict)

    @property
    def requested_capabilities(self) -> tuple[Capability, ...]:
        ordered: list[Capability] = []
        for step in self.steps:
            for capability in step.required_capabilities:
                if capability not in ordered:
                    ordered.append(capability)
        return tuple(ordered)


@dataclass(frozen=True)
class ExecutionReceipt:
    ok: bool
    executed: bool
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationReport:
    passed: bool
    failure_kind: FailureKind
    explanation: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepRecord:
    step_key: str
    title: str
    status: StepStatus
    attempt: int
    receipt: ExecutionReceipt
    verification: VerificationReport

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data["verification"]["failure_kind"] = self.verification.failure_kind.value
        return data


@dataclass(frozen=True)
class MissionResult:
    mission_id: str
    status: str
    summary: str
    records: tuple[StepRecord, ...]
    artifacts: dict[str, str] = field(default_factory=dict)
    failure: str = ""
    report_path: str = ""


@dataclass(frozen=True)
class TaskIntent:
    profile: str
    confidence: float
    summary: str
    parameter_overrides: dict[str, Any] = field(default_factory=dict)
    clarification: str = ""
    selected_step_ids: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()
    decision_summary: str = ""
    ignored_model_fields: tuple[str, ...] = ()
    plan_markdown: str = ""
    generated_steps: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ToolProposal:
    """Engineer proposal for one immutable step before Planner audit."""

    tool_name: str
    summary: str
    parameters: dict[str, Any] = field(default_factory=dict)
    expected_inputs: dict[str, str] = field(default_factory=dict)
    expected_outputs: dict[str, str] = field(default_factory=dict)
    argv_preview: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditDecision:
    """Planner pass/fail gate for a tool proposal or execution receipt."""

    passed: bool
    confidence: float
    explanation: str
    missing_evidence: tuple[str, ...] = ()
    suggested_fixes: tuple[str, ...] = ()
    next_step_allowed: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)
