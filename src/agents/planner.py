"""Planner agent: plan, audit tool proposals, and write the final report."""

from __future__ import annotations

from typing import Any

from src.model_clients import StructuredModelError
from src.models import AuditDecision, ExecutionReceipt, FailureKind, MissionPlan, StepContract, ToolProposal, VerificationReport
from src.operator_data import is_ready
from src.prompts import (
    FINAL_REPORT_SCHEMA,
    STEP_AUDIT_SCHEMA,
    final_report_system_prompt,
    final_report_user_prompt,
    step_audit_system_prompt,
    step_audit_user_prompt,
)

_OPERATOR_DATA_KEYS = ("global_map_path", "nerfstudio_input_path", "segmented_ply_path")


class PlannerAgent:
    def __init__(self, text_model: Any, settings: dict[str, Any] | None = None) -> None:
        self.text_model = text_model
        self.settings = settings or {}
        audit_cfg = self.settings.get("audit", {}) if isinstance(self.settings.get("audit"), dict) else {}
        self.min_confidence = float(audit_cfg.get("min_confidence", 0.55))
        self.require_llm = bool(audit_cfg.get("require_llm", False))

    def audit_proposal(
        self,
        plan: MissionPlan,
        step: StepContract,
        proposal: ToolProposal,
        *,
        attempt: int,
        max_attempts: int,
        history_keys: list[str],
        receipt: ExecutionReceipt | None = None,
        deterministic: VerificationReport | None = None,
    ) -> AuditDecision:
        if deterministic is not None and not deterministic.passed:
            missing = self._missing_operator_data(step, proposal, plan.parameters)
            if missing:
                return self._missing_data_decision(missing)
            recovery_target = self._recovery_target(step, deterministic)
            evidence = {
                "stage": "deterministic_veto",
                "failure_kind": deterministic.failure_kind.value,
            }
            if recovery_target:
                evidence["needs_human_input"] = True
                evidence["target_param"] = recovery_target
            for key in ("pose_count", "min_pose_count", "transforms_path"):
                if key in deterministic.evidence:
                    evidence[key] = deterministic.evidence[key]
            if deterministic.failure_kind == FailureKind.QUALITY_INSUFFICIENT and recovery_target:
                fixes = (
                    (
                        f"Provide a better UAV PNG folder for `{recovery_target}` "
                        "(the same folder will likely fail again), or Stop and Skip this step "
                        "on a later run with an existing good `nerfstudio_output_dir`."
                    ),
                )
            else:
                fixes = (
                    (f"Provide a corrected path for `{recovery_target}`.",)
                    if recovery_target
                    else ("Fix the failing deterministic check before advancing.",)
                )
            return AuditDecision(
                passed=False,
                confidence=1.0,
                explanation=deterministic.explanation,
                missing_evidence=("deterministic_verification",),
                suggested_fixes=fixes,
                next_step_allowed=False,
                evidence=evidence,
            )

        if receipt is None:
            missing = self._missing_operator_data(step, proposal, plan.parameters)
            if missing:
                return self._missing_data_decision(missing)
            pose_block = self._pose_gate_for_train(step, proposal, plan.parameters)
            if pose_block is not None:
                return pose_block

        use_llm = self.require_llm and self.text_model is not None and getattr(self.text_model, "configured", False)
        if not use_llm:
            if deterministic is not None:
                return AuditDecision(
                    True,
                    1.0,
                    "Deterministic verification passed.",
                    (),
                    (),
                    True,
                    {"stage": "offline_deterministic"},
                )
            if proposal.tool_name and "error" not in proposal.evidence:
                return AuditDecision(
                    True,
                    0.9,
                    "Engineer proposal is consistent with the step contract.",
                    (),
                    (),
                    True,
                    {"stage": "offline_proposal"},
                )
            return AuditDecision(
                False,
                0.0,
                "The Engineer proposal is incomplete.",
                ("tool_proposal",),
                ("Repair the Engineer proposal.",),
                False,
                {"stage": "offline_reject"},
            )

        step_payload = {
            "key": step.key,
            "title": step.title,
            "description": step.description,
            "action": step.action,
            "verification": step.verification,
            "required_params": list(step.required_params),
            "target_key": step.target_key,
        }
        proposal_payload = {
            "tool_name": proposal.tool_name,
            "summary": proposal.summary,
            "parameters": proposal.parameters,
            "expected_inputs": proposal.expected_inputs,
            "expected_outputs": proposal.expected_outputs,
            "argv_preview": list(proposal.argv_preview),
            "evidence": proposal.evidence,
        }
        receipt_payload = None
        if receipt is not None:
            receipt_payload = {
                "ok": receipt.ok,
                "executed": receipt.executed,
                "message": receipt.message,
                "evidence": receipt.evidence,
            }
        deterministic_payload = None
        if deterministic is not None:
            deterministic_payload = {
                "passed": deterministic.passed,
                "failure_kind": deterministic.failure_kind.value,
                "explanation": deterministic.explanation,
                "evidence": deterministic.evidence,
            }

        try:
            raw = self.text_model.chat_json(
                step_audit_system_prompt(),
                step_audit_user_prompt(
                    instruction=plan.instruction,
                    step=step_payload,
                    proposal=proposal_payload,
                    receipt=receipt_payload,
                    deterministic=deterministic_payload,
                    history_keys=history_keys,
                    attempt=attempt,
                    max_attempts=max_attempts,
                ),
                schema=STEP_AUDIT_SCHEMA,
            )
        except StructuredModelError:
            if deterministic is not None and deterministic.passed:
                return AuditDecision(True, 0.8, "Audit model unavailable; deterministic checks passed.", (), (), True, {"stage": "llm_fallback"})
            if receipt is None and proposal.tool_name and "error" not in proposal.evidence:
                return AuditDecision(True, 0.8, "Audit model unavailable; Engineer proposal accepted.", (), (), True, {"stage": "llm_fallback"})
            return AuditDecision(
                False,
                0.0,
                "Planner audit model contract failed.",
                ("model_contract",),
                ("Fix the text LLM response format and retry.",),
                False,
                {"stage": "model_contract_error"},
            )

        passed = bool(raw.get("passed")) and bool(raw.get("next_step_allowed", False))
        confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.0))))
        missing = tuple(str(item) for item in (raw.get("missing_evidence") or []) if str(item).strip())
        fixes = tuple(str(item) for item in (raw.get("suggested_fixes") or []) if str(item).strip())
        if passed and confidence < self.min_confidence:
            passed = False
            missing = missing + ("audit_confidence",)
            fixes = fixes + (f"Raise audit confidence above {self.min_confidence}.",)
        if passed and missing:
            passed = False
        explanation = str(raw.get("explanation") or "").strip() or "No audit explanation was returned."
        operator_missing = [item for item in missing if item in _OPERATOR_DATA_KEYS]
        if operator_missing:
            return self._missing_data_decision(operator_missing)
        return AuditDecision(
            passed=passed,
            confidence=confidence,
            explanation=explanation,
            missing_evidence=missing,
            suggested_fixes=fixes,
            next_step_allowed=passed,
            evidence={"stage": "llm_audit", "raw": raw},
        )

    @staticmethod
    def _missing_data_decision(missing: list[str] | tuple[str, ...]) -> AuditDecision:
        names = tuple(str(item) for item in missing if str(item).strip())
        target = names[0] if names else "path"
        return AuditDecision(
            passed=False,
            confidence=1.0,
            explanation=f"This step needs a confirmed `{target}` path from the operator.",
            missing_evidence=names,
            suggested_fixes=(f"Provide a valid path for `{target}`.",),
            next_step_allowed=False,
            evidence={
                "stage": "missing_operator_data",
                "needs_human_input": True,
                "target_param": target,
            },
        )

    @staticmethod
    def _missing_operator_data(
        step: StepContract,
        proposal: ToolProposal,
        params: dict[str, Any],
    ) -> list[str]:
        missing: list[str] = []
        if step.action == "wait_for_manual_path":
            target = step.target_key or str(
                proposal.parameters.get("manual_handoff_target_param") or "nerfstudio_input_path"
            )
            if not is_ready(params, target):
                missing.append(target)
            return missing
        if step.action == "process_nerfstudio_data" and not is_ready(params, "nerfstudio_input_path"):
            missing.append("nerfstudio_input_path")
        return missing

    @staticmethod
    def _recovery_target(step: StepContract, deterministic: VerificationReport) -> str:
        kind = deterministic.failure_kind
        if kind not in {
            FailureKind.COMMAND_FAILED,
            FailureKind.QUALITY_INSUFFICIENT,
            FailureKind.ARTIFACT_MISSING,
            FailureKind.INPUT_INVALID,
            FailureKind.TIMEOUT,
        }:
            return ""
        if step.verification == "poses_sufficient" or step.action == "process_nerfstudio_data":
            # Only ask for a new capture folder when poses/input are the problem.
            # COMMAND_FAILED (e.g. WinError 2 / conda missing) must not bounce to
            # nerfstudio_input_path after Stage 2 already confirmed it.
            if kind in {FailureKind.QUALITY_INSUFFICIENT, FailureKind.INPUT_INVALID}:
                return "nerfstudio_input_path"
            return ""
        if step.action == "train_nerfacto":
            return "nerfstudio_output_dir"
        if step.action == "export_pointcloud":
            return "nerfstudio_export_config_path" if kind == FailureKind.ARTIFACT_MISSING else "ply_path"
        if step.key.startswith("segmentation."):
            return "segmented_ply_path"
        if step.action == "verify_final_result":
            return "ply_path"
        return ""

    @staticmethod
    def _pose_gate_for_train(
        step: StepContract,
        proposal: ToolProposal,
        params: dict[str, Any],
    ) -> AuditDecision | None:
        if step.action != "train_nerfacto":
            return None
        raw = proposal.evidence.get("pose_count")
        if raw in (None, ""):
            raw = params.get("last_pose_count")
        if raw in (None, ""):
            return None
        try:
            pose_count = int(raw)
        except (TypeError, ValueError):
            return None
        min_poses = int(params.get("min_pose_count") or 20)
        if pose_count >= min_poses:
            return None
        return AuditDecision(
            passed=False,
            confidence=1.0,
            explanation=(
                f"Previous COLMAP matching produced only {pose_count} poses; "
                f"at least {min_poses} are required before training."
            ),
            missing_evidence=("pose_count",),
            suggested_fixes=("Provide a better UAV PNG folder, then re-run COLMAP processing.",),
            next_step_allowed=False,
            evidence={
                "stage": "pose_gate",
                "needs_human_input": True,
                "target_param": "nerfstudio_input_path",
                "pose_count": pose_count,
                "min_pose_count": min_poses,
            },
        )

    def write_final_report(
        self,
        plan: MissionPlan,
        *,
        status: str,
        failure: str,
        records: list[dict[str, Any]],
        artifacts: dict[str, str],
    ) -> str:
        if not self.require_llm or self.text_model is None or not getattr(self.text_model, "configured", False):
            return self._fallback_report(plan, status=status, failure=failure, records=records, artifacts=artifacts)

        try:
            raw = self.text_model.chat_json(
                final_report_system_prompt(),
                final_report_user_prompt(
                    instruction=plan.instruction,
                    plan_summary=plan.summary,
                    status=status,
                    failure=failure,
                    records=records,
                    artifacts=artifacts,
                    parameters=plan.parameters,
                ),
                schema=FINAL_REPORT_SCHEMA,
            )
        except StructuredModelError:
            return self._fallback_report(plan, status=status, failure=failure, records=records, artifacts=artifacts)

        title = str(raw.get("title") or "FRWA Mission Report").strip()
        body = str(raw.get("markdown_body") or "").strip()
        if not body:
            body = str(raw.get("executive_summary") or "").strip()
        lines = [
            f"# {title}",
            "",
            f"- Mission ID: `{plan.mission_id}`",
            f"- Profile: `{plan.profile}`",
            f"- Status: `{status}`",
            f"- Instruction: {plan.instruction}",
            "",
            body,
        ]
        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def _fallback_report(
        plan: MissionPlan,
        *,
        status: str,
        failure: str,
        records: list[dict[str, Any]],
        artifacts: dict[str, str],
    ) -> str:
        lines = [
            "# FRWA Mission Report",
            "",
            f"- Mission ID: `{plan.mission_id}`",
            f"- Profile: `{plan.profile}`",
            f"- Status: `{status}`",
            f"- Instruction: {plan.instruction}",
            "",
            "## Planning decision",
            "",
            f"- Summary: {plan.planning_context.get('decision_summary', plan.summary)}",
            "",
            "## Execution record",
            "",
        ]
        for record in records:
            lines.append(
                f"- `{record.get('step_key')}` attempt {record.get('attempt')}: "
                f"{'passed' if record.get('verification', {}).get('passed') else 'failed'} — "
                f"{record.get('verification', {}).get('explanation', '')}"
            )
        lines.extend(["", "## Artifacts", ""])
        if artifacts:
            lines.extend(f"- **{key}**: `{value}`" for key, value in sorted(artifacts.items()))
        else:
            lines.append("- None")
        if failure:
            lines.extend(["", "## Stop reason", "", failure])
        return "\n".join(lines).strip() + "\n"
