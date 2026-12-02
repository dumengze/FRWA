"""Mission-scoped capability authorization.

Permissions are derived from the immutable plan. The runtime checks the same
capability contract at every step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.models import Capability, FailureKind, RiskLevel, StepContract, VerificationReport


CAPABILITY_LABELS: dict[Capability, str] = {
    Capability.COMMAND_EXECUTION: "Run Conda and Nerfstudio commands",
    Capability.FILESYSTEM_WRITE: "Create reconstruction outputs, logs, and reports",
    Capability.EXTERNAL_TOOL: "Run configured local external-tool commands",
    Capability.HUMAN_HANDOFF: "Pause execution and wait for an operator-provided data path",
}


@dataclass(frozen=True)
class MissionAuthorization:
    granted: frozenset[Capability] = field(default_factory=frozenset)
    operator_confirmed: bool = False
    environment_clear: bool = False
    emergency_stop_ready: bool = False

    @classmethod
    def dry_run(cls) -> "MissionAuthorization":
        return cls()

    @classmethod
    def for_frwa(cls) -> "MissionAuthorization":
        return cls(
            granted=frozenset(
                {
                    Capability.COMMAND_EXECUTION,
                    Capability.FILESYSTEM_WRITE,
                    Capability.HUMAN_HANDOFF,
                    Capability.EXTERNAL_TOOL,
                }
            ),
            operator_confirmed=True,
        )

    def verify(self, step: StepContract, *, dry_run: bool) -> VerificationReport:
        if dry_run:
            return VerificationReport(
                True,
                FailureKind.NONE,
                "Simulation mode: no real command or handoff action will be sent.",
                {"dry_run": True},
            )

        missing = [cap for cap in step.required_capabilities if cap not in self.granted]
        if missing:
            return VerificationReport(
                False,
                FailureKind.PERMISSION_DENIED,
                "The mission authorization does not grant all capabilities required by this step.",
                {"missing_capabilities": [cap.value for cap in missing]},
            )

        if step.risk in {RiskLevel.HIGH, RiskLevel.CRITICAL} and not self.operator_confirmed:
            return VerificationReport(
                False,
                FailureKind.PERMISSION_DENIED,
                "The operator has not confirmed this high-risk mission.",
            )

        if step.physical_motion:
            missing_safety: list[str] = []
            if not self.environment_clear:
                missing_safety.append("work area clear")
            if not self.emergency_stop_ready:
                missing_safety.append("independent emergency stop ready")
            if missing_safety:
                return VerificationReport(
                    False,
                    FailureKind.PERMISSION_DENIED,
                    "Physical motion is blocked because safety confirmations are incomplete.",
                    {"missing_safety_confirmations": missing_safety},
                )

        return VerificationReport(
            True,
            FailureKind.NONE,
            "The mission-scoped capability grant satisfies this step.",
            {"granted_capabilities": [cap.value for cap in sorted(self.granted, key=lambda item: item.value)]},
        )
