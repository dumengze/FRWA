"""Dual-agent workflow runtime: Planner audit + Engineer CLI/handoff."""

from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Event
from typing import Any

from src.agents.engineer import EngineerAgent
from src.agents.planner import PlannerAgent
from src.agents.step_verifier import StepVerifier
from src.authorization import MissionAuthorization
from src.events import EventSink
from src.models import (
    AuditDecision,
    ExecutionReceipt,
    FailureKind,
    MissionPlan,
    MissionResult,
    StepContract,
    StepRecord,
    StepStatus,
    ToolProposal,
    VerificationReport,
)
from src.operator_data import (
    CONFIRMED_PATHS_KEY,
    OPERATOR_RESULT_TARGETS,
    SKIPPED_STEPS_KEY,
    candidate_path,
    gate_needed,
    path_exists,
    skip_evidence,
    skip_hints,
    skip_param_for,
    validate_result_path,
)


class WorkflowEngine:
    def __init__(
        self,
        engineer: EngineerAgent,
        planner: PlannerAgent,
        verifier: StepVerifier,
        event_sink: EventSink,
        run_dir: Path,
        *,
        dry_run: bool,
        stop_event: Event | None = None,
        settings: dict[str, Any] | None = None,
    ) -> None:
        self.engineer = engineer
        self.planner = planner
        self.verifier = verifier
        self.events = event_sink
        self.run_dir = run_dir
        self.dry_run = dry_run
        self.stop_event = stop_event or Event()
        self.settings = settings or {}
        runtime_settings = self.settings.get("runtime", {}) if isinstance(self.settings, dict) else {}
        raw_attempts = runtime_settings.get("max_step_attempts", 3)
        if isinstance(raw_attempts, bool):
            raise ValueError("runtime.max_step_attempts must be a positive integer, not a boolean.")
        try:
            self.max_step_attempts = int(raw_attempts)
        except (TypeError, ValueError) as exc:
            raise ValueError("runtime.max_step_attempts must be a positive integer.") from exc
        if self.max_step_attempts < 1:
            raise ValueError("runtime.max_step_attempts must be at least 1.")
        self.intervention_poll_s = float(runtime_settings.get("intervention_poll_s", 1.0) or 1.0)
        # After operator intervention (retry/new path), skip the Continue/Skip gate once
        # so the step does not freeze again immediately.
        self._bypass_skip_gate_keys: set[str] = set()

    def run(
        self,
        plan: MissionPlan,
        authorization: MissionAuthorization,
        *,
        prior_records: list[StepRecord] | None = None,
        start_index: int = 0,
    ) -> MissionResult:
        records: list[StepRecord] = list(prior_records or [])
        steps = plan.steps
        index = max(0, min(int(start_index), len(steps)))
        failure = ""
        resumed = bool(prior_records) or index > 0
        self.events.emit(
            "mission_started" if not resumed else "mission_resumed",
            plan.summary if not resumed else f"Continuing mission from step {index + 1}/{len(steps)}.",
            data={
                "mission_id": plan.mission_id,
                "profile": plan.profile,
                "dry_run": self.dry_run,
                "resume_index": index,
                "resumed": resumed,
                "prior_passed": sorted({r.step_key for r in records if r.verification.passed}),
            },
        )
        if self.dry_run:
            self.events.emit(
                "simulation_notice",
                "Plan-only simulation is ON. The step list is recorded, but no step is executed.",
                data={"dry_run": True, "plan_only": True, "steps_not_executed": [step.key for step in steps]},
            )
            self._write_plan(plan)
            report_path = self._write_report(
                plan, records, "simulation_only", "Plan-only simulation: no operational step was executed.", {}
            )
            self.events.emit(
                "mission_finished",
                "Plan-only simulation finished. No handoff, Nerfstudio, or visualization step was completed.",
                data={"status": "simulation_only", "artifacts": {}, "report_path": str(report_path)},
            )
            return MissionResult(
                mission_id=plan.mission_id,
                status="simulation_only",
                summary="Plan-only simulation finished without executing operational steps.",
                records=tuple(records),
                artifacts={},
                failure="Plan-only simulation: no operational step was executed.",
                report_path=str(report_path),
            )

        self._write_plan(plan)

        while index < len(steps):
            if self.stop_event.is_set():
                failure = "The mission was stopped by the operator."
                self.events.emit("mission_stopped", failure)
                break

            step = steps[index]
            # Already passed in a prior session — keep moving without re-running.
            if any(item.step_key == step.key and item.verification.passed for item in records):
                index += 1
                continue

            missing_dependencies = self._missing_dependencies(step, records)
            if missing_dependencies:
                failure = (
                    f"{step.title} is blocked because prerequisite step(s) have not passed: "
                    + ", ".join(missing_dependencies)
                )
                receipt = ExecutionReceipt(False, False, failure, {"missing_dependencies": missing_dependencies})
                verification = VerificationReport(
                    False,
                    FailureKind.STATE_MISMATCH,
                    failure,
                    {"missing_dependencies": missing_dependencies, "blocked_before_execution": True},
                )
                record = StepRecord(
                    step_key=step.key,
                    title=step.title,
                    status=StepStatus.BLOCKED,
                    attempt=1 + sum(1 for item in records if item.step_key == step.key),
                    receipt=receipt,
                    verification=verification,
                )
                records.append(record)
                self._append_record(record)
                self.events.emit(
                    "step_blocked",
                    failure,
                    step_key=step.key,
                    data={"missing_dependencies": missing_dependencies},
                )
                break

            attempt = 1 + sum(1 for item in records if item.step_key == step.key)
            self.events.emit(
                "step_started",
                f"{step.title} (attempt {attempt})",
                step_key=step.key,
                data={
                    "step_index": index + 1,
                    "step_count": len(steps),
                    "title": step.title,
                    "description": step.description,
                    "risk": step.risk.value,
                    "action": step.action,
                    "verification": step.verification,
                    "capabilities": [cap.value for cap in step.required_capabilities],
                },
            )

            permission = authorization.verify(step, dry_run=self.dry_run)
            if not permission.passed:
                receipt = ExecutionReceipt(False, False, permission.explanation, permission.evidence)
                verification = permission
                record = self._make_record(step, attempt, receipt, verification)
                records.append(record)
                self._append_record(record)
                failure = permission.explanation
                break

            outcome = self._run_step_with_audit(
                plan,
                step,
                history=tuple(records),
                attempt_offset=attempt - 1,
            )
            records.append(outcome["record"])
            self._append_record(outcome["record"])

            if outcome["passed"]:
                self._apply_parameter_updates(plan, outcome["record"])
                index += 1
                continue

            if outcome.get("aborted"):
                failure = outcome.get("failure") or outcome["record"].verification.explanation
                break

            failure_kind = outcome["record"].verification.failure_kind
            if outcome.get("needs_human_input"):
                if failure_kind == FailureKind.QUALITY_INSUFFICIENT:
                    kind = "quality_insufficient"
                else:
                    kind = "missing_data"
            else:
                kind = "audit_exhausted"
            target = str(
                outcome.get("target_param")
                or outcome["record"].verification.evidence.get("target_param")
                or ""
            )
            intervention = self._wait_for_human_intervention(
                plan,
                step,
                outcome["record"],
                kind=kind,
                target_param=target,
            )
            if intervention.get("abort"):
                failure = str(intervention.get("reason") or "Operator aborted after audit failures.")
                break
            if intervention.get("parameter_updates"):
                self._apply_raw_parameter_updates(plan, step.key, intervention["parameter_updates"])
            # Retry the same step without re-asking Continue/Skip immediately.
            self._bypass_skip_gate_keys.add(step.key)
            continue

        success = index >= len(steps) and not failure
        artifacts = self._collect_artifacts(records)
        operator_stopped = bool(
            self.stop_event.is_set()
            or "stopped by the operator" in failure.lower()
            or "stopped while waiting" in failure.lower()
        )
        if success:
            status = "completed"
            summary = "FRWA mission completed."
        elif operator_stopped:
            status = "stopped"
            summary = "Mission paused by Stop. Press Continue to resume from the unfinished step."
        else:
            status = "failed"
            summary = "Mission stopped."
        report_path = self._write_report(plan, records, status, failure, artifacts)
        resume_at = index if index < len(steps) else max(0, len(steps) - 1)
        resume_key = steps[resume_at].key if steps and resume_at < len(steps) and not success else ""
        try:
            from src.run_store import write_run_state

            write_run_state(
                self.run_dir,
                status=status,
                resume_at=resume_at if not success else len(steps),
                step_key=resume_key,
                failure=failure,
            )
        except OSError:
            pass
        self.events.emit(
            "mission_finished",
            summary if success else f"{summary} {failure}".strip(),
            data={
                "status": status,
                "artifacts": artifacts,
                "report_path": str(report_path),
                "ply_path": artifacts.get("ply_path", ""),
                "segmented_ply_path": artifacts.get("segmented_ply_path", ""),
                "viewer_url": artifacts.get("viewer_url", ""),
                "can_continue": status in {"stopped", "failed"} and bool(resume_key),
                "resume_index": resume_at if not success else len(steps),
                "resume_step_key": resume_key,
            },
        )
        return MissionResult(
            mission_id=plan.mission_id,
            status=status,
            summary=summary,
            records=tuple(records),
            artifacts=artifacts,
            failure=failure,
            report_path=str(report_path),
        )

    def _run_step_with_audit(
        self,
        plan: MissionPlan,
        step: StepContract,
        history: tuple[StepRecord, ...],
        *,
        attempt_offset: int = 0,
    ) -> dict[str, Any]:
        history_keys = [record.step_key for record in history if record.verification.passed]
        last_record: StepRecord | None = None

        for local_attempt in range(1, self.max_step_attempts + 1):
            display_attempt = attempt_offset + local_attempt
            if self.stop_event.is_set():
                receipt = ExecutionReceipt(False, False, "Stopped by operator.")
                verification = VerificationReport(False, FailureKind.ACTION_FAILED, receipt.message)
                record = self._make_record(step, display_attempt, receipt, verification)
                return {"passed": False, "aborted": True, "failure": receipt.message, "record": record}

            proposal = self.engineer.propose(step, plan.parameters, history)
            self.events.emit(
                "tool_proposal",
                proposal.summary,
                step_key=step.key,
                data={
                    "tool_name": proposal.tool_name,
                    "parameters": proposal.parameters,
                    "expected_inputs": proposal.expected_inputs,
                    "expected_outputs": proposal.expected_outputs,
                    "argv_preview": list(proposal.argv_preview),
                    "attempt": display_attempt,
                },
            )

            pre_audit = self.planner.audit_proposal(
                plan,
                step,
                proposal,
                attempt=local_attempt,
                max_attempts=self.max_step_attempts,
                history_keys=history_keys,
            )
            self._emit_audit(step, pre_audit, stage="proposal", attempt=display_attempt)
            if not pre_audit.passed:
                needs_input = bool(pre_audit.evidence.get("needs_human_input"))
                target = str(pre_audit.evidence.get("target_param") or "")
                receipt = ExecutionReceipt(
                    False,
                    False,
                    f"Planner rejected the tool proposal: {pre_audit.explanation}",
                    {
                        "audit": pre_audit.evidence,
                        "suggested_fixes": list(pre_audit.suggested_fixes),
                        "needs_human_input": needs_input,
                        "target_param": target,
                    },
                )
                verification = VerificationReport(
                    False,
                    FailureKind.STATE_MISMATCH,
                    pre_audit.explanation,
                    {
                        "audit_failed": True,
                        "missing_evidence": list(pre_audit.missing_evidence),
                        "suggested_fixes": list(pre_audit.suggested_fixes),
                        "needs_human_input": needs_input,
                        "target_param": target,
                    },
                )
                last_record = self._make_record(step, display_attempt, receipt, verification)
                self.events.emit(
                    "audit_failed",
                    pre_audit.explanation,
                    step_key=step.key,
                    data={
                        "attempt": local_attempt,
                        "max_attempts": self.max_step_attempts,
                        "stage": "proposal",
                        "needs_human_input": needs_input,
                        "target_param": target,
                    },
                )
                if needs_input:
                    return {
                        "passed": False,
                        "aborted": False,
                        "needs_human_input": True,
                        "target_param": target,
                        "record": last_record,
                    }
                if local_attempt >= self.max_step_attempts:
                    return {"passed": False, "aborted": False, "record": last_record}
                self.events.emit(
                    "retry_scheduled",
                    f"Retrying {step.title}: attempt {local_attempt + 1}/{self.max_step_attempts}.",
                    step_key=step.key,
                    data={"next_attempt": local_attempt + 1, "max_attempts": self.max_step_attempts},
                )
                continue

            bypass_gate = step.key in self._bypass_skip_gate_keys
            if bypass_gate:
                self._bypass_skip_gate_keys.discard(step.key)
                self.events.emit(
                    "stage_gate_cleared",
                    f"Retrying `{step.title}` after operator input (Continue/Skip not asked again).",
                    step_key=step.key,
                    data={"choice": "bypass_after_intervention", "step_title": step.title},
                )
            if self._skip_gate_enabled() and gate_needed(step, plan.parameters) and not bypass_gate:
                choice = self._wait_for_skip_gate(plan, step)
                if choice.get("abort"):
                    receipt = ExecutionReceipt(False, False, str(choice.get("reason") or "Operator aborted."))
                    verification = VerificationReport(False, FailureKind.ACTION_FAILED, receipt.message)
                    record = self._make_record(step, display_attempt, receipt, verification)
                    return {"passed": False, "aborted": True, "failure": receipt.message, "record": record}
                if choice.get("skip"):
                    supplied = str(choice.get("path") or "")
                    target = skip_param_for(step)
                    if target:
                        ok, reason = validate_result_path(target, supplied) if supplied else (False, f"Skip requires an existing `{target}` path.")
                        if not ok:
                            receipt = ExecutionReceipt(
                                False,
                                False,
                                reason,
                                {"needs_human_input": True, "target_param": target},
                            )
                            verification = VerificationReport(
                                False,
                                FailureKind.INPUT_INVALID,
                                receipt.message,
                                {"needs_human_input": True, "target_param": target},
                            )
                            last_record = self._make_record(step, display_attempt, receipt, verification)
                            return {
                                "passed": False,
                                "aborted": False,
                                "needs_human_input": True,
                                "target_param": target,
                                "record": last_record,
                            }
                    receipt = ExecutionReceipt(
                        True,
                        False,
                        f"Operator skipped `{step.title}`.",
                        skip_evidence(step, plan.parameters, supplied, history),
                    )
                    updates = receipt.evidence.get("parameter_updates")
                    if isinstance(updates, dict) and updates:
                        self._apply_raw_parameter_updates(plan, step.key, updates)
                    self.events.emit(
                        "action",
                        receipt.message,
                        step_key=step.key,
                        data=self._receipt_event_data(receipt),
                    )
                    deterministic = self.verifier.verify(plan, step, receipt, history)
                    self.events.emit(
                        "verification",
                        deterministic.explanation,
                        step_key=step.key,
                        data={
                            "passed": deterministic.passed,
                            "failure_kind": deterministic.failure_kind.value,
                            "stage": "deterministic_verification",
                            **deterministic.evidence,
                        },
                    )
                    post_audit = self.planner.audit_proposal(
                        plan,
                        step,
                        proposal,
                        attempt=local_attempt,
                        max_attempts=self.max_step_attempts,
                        history_keys=history_keys,
                        receipt=receipt,
                        deterministic=deterministic,
                    )
                    self._emit_audit(step, post_audit, stage="receipt", attempt=display_attempt)
                    passed = deterministic.passed and post_audit.passed
                    verification = VerificationReport(
                        passed,
                        deterministic.failure_kind if not deterministic.passed else (
                            FailureKind.NONE if passed else FailureKind.STATE_MISMATCH
                        ),
                        deterministic.explanation if not deterministic.passed else post_audit.explanation,
                        {
                            **deterministic.evidence,
                            "audit_passed": post_audit.passed,
                            "operator_skipped": True,
                        },
                    )
                    last_record = self._make_record(step, display_attempt, receipt, verification)
                    if passed:
                        return {"passed": True, "aborted": False, "record": last_record}
                    if local_attempt >= self.max_step_attempts:
                        return {"passed": False, "aborted": False, "record": last_record}
                    continue

            receipt = self.engineer.execute(step, plan.parameters, history, proposal)
            self.events.emit(
                "action",
                receipt.message,
                step_key=step.key,
                data=self._receipt_event_data(receipt),
            )
            viewer_url = str(receipt.evidence.get("viewer_url") or "").strip()
            if viewer_url:
                open_browser = bool(receipt.evidence.get("open_nerfstudio_viewer")) and not bool(
                    receipt.evidence.get("operator_skipped")
                )
                self.events.emit(
                    "viewer_ready",
                    (
                        "Open the Nerfacto viewer URL in the system browser."
                        if open_browser
                        else "Nerfacto viewer URL captured from training output."
                    ),
                    step_key=step.key,
                    data={
                        "viewer_url": viewer_url,
                        "open_browser": open_browser,
                        "ply_path": str(receipt.evidence.get("ply_path") or ""),
                    },
                )

            deterministic = self.verifier.verify(plan, step, receipt, history)
            self.events.emit(
                "verification",
                deterministic.explanation,
                step_key=step.key,
                data={
                    "passed": deterministic.passed,
                    "failure_kind": deterministic.failure_kind.value,
                    "stage": "deterministic_verification",
                    **deterministic.evidence,
                },
            )

            post_audit = self.planner.audit_proposal(
                plan,
                step,
                proposal,
                attempt=local_attempt,
                max_attempts=self.max_step_attempts,
                history_keys=history_keys,
                receipt=receipt,
                deterministic=deterministic,
            )
            self._emit_audit(step, post_audit, stage="receipt", attempt=display_attempt)

            passed = deterministic.passed and post_audit.passed
            explanation = (
                deterministic.explanation
                if not deterministic.passed
                else post_audit.explanation
            )
            verification = VerificationReport(
                passed,
                deterministic.failure_kind if not deterministic.passed else (
                    FailureKind.NONE if passed else FailureKind.STATE_MISMATCH
                ),
                explanation,
                {
                    **deterministic.evidence,
                    "audit_passed": post_audit.passed,
                    "audit_explanation": post_audit.explanation,
                    "audit_confidence": post_audit.confidence,
                    "missing_evidence": list(post_audit.missing_evidence),
                    "suggested_fixes": list(post_audit.suggested_fixes),
                },
            )
            last_record = self._make_record(step, display_attempt, receipt, verification)
            if passed:
                return {"passed": True, "aborted": False, "record": last_record}

            needs_input = bool(
                post_audit.evidence.get("needs_human_input")
                or receipt.evidence.get("needs_human_input")
            )
            target = str(
                post_audit.evidence.get("target_param")
                or receipt.evidence.get("target_param")
                or ""
            )
            if needs_input:
                last_record.verification.evidence["needs_human_input"] = True
                last_record.verification.evidence["target_param"] = target
                return {
                    "passed": False,
                    "aborted": False,
                    "needs_human_input": True,
                    "target_param": target,
                    "record": last_record,
                }

            self.events.emit(
                "step_failed",
                f"{step.title} failed on attempt {display_attempt}: {verification.failure_kind.value} - {verification.explanation}",
                step_key=step.key,
                data={
                    "attempt": local_attempt,
                    "max_attempts": self.max_step_attempts,
                    "failure_kind": verification.failure_kind.value,
                    **verification.evidence,
                },
            )
            if local_attempt >= self.max_step_attempts:
                return {"passed": False, "aborted": False, "record": last_record}
            self.events.emit(
                "retry_scheduled",
                f"Retrying {step.title}: attempt {local_attempt + 1}/{self.max_step_attempts}.",
                step_key=step.key,
                data={"next_attempt": local_attempt + 1, "max_attempts": self.max_step_attempts},
            )

        assert last_record is not None
        return {"passed": False, "aborted": False, "record": last_record}

    def _skip_gate_enabled(self) -> bool:
        runtime = self.settings.get("runtime", {}) if isinstance(self.settings, dict) else {}
        return bool(runtime.get("skip_gate", True))

    def _wait_for_skip_gate(self, plan: MissionPlan, step: StepContract) -> dict[str, Any]:
        target = skip_param_for(step)
        continue_hint, skip_hint = skip_hints(step)
        handoff_dir = self.run_dir / "handoff" / step.key.replace(".", "_")
        handoff_dir.mkdir(parents=True, exist_ok=True)
        resume_path = handoff_dir / "resume.json"
        resume_path.write_text(
            json.dumps(
                {
                    "action": "waiting",
                    "parameter_updates": {target: candidate_path(plan.parameters, target)} if target else {},
                    "reason": "",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self.events.emit(
            "stage_gate",
            (
                f"{step.title}\n\n"
                f"{continue_hint}\n"
                f"{skip_hint}"
            ),
            step_key=step.key,
            data={
                "step_title": step.title,
                "step_key": step.key,
                "target_param": target,
                "candidate_path": candidate_path(plan.parameters, target) if target else "",
                "require_path_on_skip": bool(target),
                "resume_path": str(resume_path),
                "handoff_dir": str(handoff_dir),
                "continue_hint": continue_hint,
                "skip_hint": skip_hint,
                "allow_skip": True,
            },
        )
        while not self.stop_event.is_set():
            try:
                data = json.loads(resume_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
            if isinstance(data, dict):
                action = str(data.get("action") or "").strip().lower()
                updates = data.get("parameter_updates") if isinstance(data.get("parameter_updates"), dict) else {}
                supplied = str(updates.get(target) or candidate_path(plan.parameters, target) or "").strip()
                if action == "abort":
                    return {"abort": True, "reason": str(data.get("reason") or "Operator aborted.")}
                if action == "continue":
                    data["action"] = "waiting"
                    resume_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                    self.events.emit(
                        "stage_gate_cleared",
                        (
                            "Running COLMAP — after feature extraction, matching/mapping "
                            "often has little log output for a long time."
                            if step.key == "nerfstudio.process"
                            else f"Executing `{step.title}`…"
                        ),
                        step_key=step.key,
                        data={"choice": "continue", "step_title": step.title},
                    )
                    return {"skip": False, "path": ""}
                if action == "skip":
                    if target:
                        ok, reason = validate_result_path(target, supplied) if supplied else (False, f"Skip requires an existing `{target}` path.")
                        if not ok:
                            self.events.emit(
                                "stage_gate_invalid",
                                reason,
                                step_key=step.key,
                                data={
                                    "step_title": step.title,
                                    "target_param": target,
                                    "candidate_path": supplied,
                                    "require_path_on_skip": True,
                                    "resume_path": str(resume_path),
                                    "continue_hint": continue_hint,
                                    "skip_hint": skip_hint,
                                },
                            )
                            data["action"] = "waiting"
                            resume_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                        else:
                            data["action"] = "waiting"
                            resume_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                            return {"skip": True, "path": supplied}
                    else:
                        data["action"] = "waiting"
                        resume_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                        return {"skip": True, "path": supplied}
            time.sleep(max(0.2, self.intervention_poll_s))
        return {"abort": True, "reason": "The mission was stopped while waiting for Continue or Skip."}

    def _wait_for_human_intervention(
        self,
        plan: MissionPlan,
        step: StepContract,
        record: StepRecord,
        *,
        kind: str = "audit_exhausted",
        target_param: str = "",
    ) -> dict[str, Any]:
        intervention_dir = self.run_dir / "intervention"
        intervention_dir.mkdir(parents=True, exist_ok=True)
        resume_path = intervention_dir / "resume.json"
        readme = intervention_dir / "README_human_intervention.md"
        if kind == "quality_insufficient":
            readme.write_text(
                "# COLMAP / quality check failed\n\n"
                f"Step `{step.key}`: {record.verification.explanation}\n\n"
                "Do **not** train. Options:\n"
                f"- Submit a **better** `{target_param or 'nerfstudio_input_path'}` (different UAV PNG folder) and retry\n"
                "- Or set `action` to `abort` / Stop the mission\n"
                "- If you already have a good COLMAP output dir, abort and on the next run "
                "Skip this step with that `nerfstudio_output_dir`\n\n"
                "Edit `resume.json`: `action` = `retry` or `abort`, optional `parameter_updates`.\n",
                encoding="utf-8",
            )
        elif kind == "missing_data":
            readme.write_text(
                "# Operator data required\n\n"
                f"Step `{step.key}` needs `{target_param or 'a data path'}`, but no existing path was found.\n\n"
                "Submit the path in the Mission UI, or edit `resume.json`:\n"
                "- `action`: `retry` or `abort`\n"
                f"- `parameter_updates.{target_param or 'path'}`: existing file or directory path\n"
                "- Then save the file. The mission will continue automatically.\n",
                encoding="utf-8",
            )
        else:
            readme.write_text(
                "# Human intervention required\n\n"
                f"Step `{step.key}` failed after {self.max_step_attempts} Planner / Engineer attempts.\n\n"
                "Edit `resume.json`:\n"
                "- `action`: `retry` or `abort`\n"
                "- `parameter_updates`: optional path/parameter corrections\n"
                "- Then save the file. The mission will continue automatically.\n\n"
                "You can also use the Mission UI intervention panel.\n",
                encoding="utf-8",
            )
        payload: dict[str, Any] = {
            "action": "waiting",
            "parameter_updates": {},
            "reason": "",
            "step_key": step.key,
            "kind": kind,
            "target_param": target_param,
            "last_failure": record.verification.explanation,
        }
        resume_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if kind in {"missing_data", "quality_insufficient"}:
            if kind == "quality_insufficient":
                message = (
                    f"{record.verification.explanation}\n\n"
                    "Do not train with this result. Submit a different UAV PNG folder and retry, "
                    "or Stop. Re-using the same folder will likely fail again. "
                    "If you already have a good COLMAP output directory, Stop and on the next run "
                    "Skip this step with that `nerfstudio_output_dir`."
                )
            else:
                message = (
                    f"{step.title} needs a confirmed `{target_param or 'data path'}` "
                    "before later steps can run. Settings prefills are not used until the operator confirms or replaces them."
                )
            self.events.emit(
                "data_input_required",
                message,
                step_key=step.key,
                data={
                    "intervention_dir": str(intervention_dir),
                    "resume_path": str(resume_path),
                    "target_param": target_param,
                    "candidate_path": str(plan.parameters.get(target_param) or ""),
                    "suggested_fixes": list(record.verification.evidence.get("suggested_fixes") or []),
                    "explanation": record.verification.explanation,
                    "kind": kind,
                    "failure_kind": record.verification.failure_kind.value,
                },
            )
        else:
            self.events.emit(
                "awaiting_human_intervention",
                (
                    f"{step.title} failed after {self.max_step_attempts} attempts. "
                    "Waiting for operator intervention (retry with optional parameter updates, or abort)."
                ),
                step_key=step.key,
                data={
                    "intervention_dir": str(intervention_dir),
                    "resume_path": str(resume_path),
                    "suggested_fixes": list(record.verification.evidence.get("suggested_fixes") or []),
                    "explanation": record.verification.explanation,
                },
            )

        while not self.stop_event.is_set():
            try:
                data = json.loads(resume_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
            if isinstance(data, dict):
                action = str(data.get("action") or "").strip().lower()
                if action == "abort":
                    return {"abort": True, "reason": str(data.get("reason") or "Operator aborted the mission.")}
                if action == "retry":
                    updates = data.get("parameter_updates") if isinstance(data.get("parameter_updates"), dict) else {}
                    # Reset token to waiting so the next freeze requires a fresh action.
                    data["action"] = "waiting"
                    resume_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                    self.events.emit(
                        "human_intervention_received",
                        "Operator requested retry after intervention.",
                        step_key=step.key,
                        data={"parameter_updates": updates},
                    )
                    return {"abort": False, "parameter_updates": updates}
            time.sleep(max(0.2, self.intervention_poll_s))

        return {"abort": True, "reason": "The mission was stopped while waiting for human intervention."}

    def _emit_audit(self, step: StepContract, audit: AuditDecision, *, stage: str, attempt: int) -> None:
        self.events.emit(
            "llm_audit",
            audit.explanation,
            step_key=step.key,
            data={
                "passed": audit.passed,
                "confidence": audit.confidence,
                "stage": stage,
                "attempt": attempt,
                "missing_evidence": list(audit.missing_evidence),
                "suggested_fixes": list(audit.suggested_fixes),
                "next_step_allowed": audit.next_step_allowed,
                "needs_human_input": bool(audit.evidence.get("needs_human_input")),
                "target_param": audit.evidence.get("target_param", ""),
                "failure_kind": audit.evidence.get("failure_kind", ""),
            },
        )

    @staticmethod
    def _make_record(
        step: StepContract,
        attempt: int,
        receipt: ExecutionReceipt,
        verification: VerificationReport,
    ) -> StepRecord:
        return StepRecord(
            step_key=step.key,
            title=step.title,
            status=StepStatus.PASSED if verification.passed else StepStatus.FAILED,
            attempt=attempt,
            receipt=receipt,
            verification=verification,
        )

    @staticmethod
    def _missing_dependencies(step: StepContract, records: list[StepRecord]) -> list[str]:
        passed = {record.step_key for record in records if record.verification.passed}
        return [dep for dep in step.depends_on if dep not in passed]

    def _apply_parameter_updates(self, plan: MissionPlan, record: StepRecord) -> None:
        updates: dict[str, Any] = {}
        for source in (record.receipt.evidence, record.verification.evidence):
            raw = source.get("parameter_updates")
            if isinstance(raw, dict):
                updates.update({str(key): value for key, value in raw.items() if value not in (None, "")})
            pose_count = source.get("pose_count")
            if pose_count not in (None, ""):
                try:
                    plan.parameters["last_pose_count"] = int(pose_count)
                except (TypeError, ValueError):
                    pass
            viewer_url = str(source.get("viewer_url") or "").strip()
            if viewer_url:
                plan.parameters["viewer_url"] = viewer_url
        if updates:
            self._apply_raw_parameter_updates(plan, record.step_key, updates)

    def _apply_raw_parameter_updates(self, plan: MissionPlan, step_key: str, updates: dict[str, Any]) -> None:
        allowed = {
            "nerfstudio_input_path",
            "nerfstudio_output_dir",
            "nerfstudio_training_output_dir",
            "nerfstudio_export_dir",
            "external_tool_output_path",
            "global_map_path",
            "ply_path",
            "segmented_ply_path",
            "nerfstudio_export_config_path",
            "nerfstudio_process_kind",
            "min_pose_count",
            "pointcloud_num_points",
            "confirmed_operator_paths",
            "skipped_steps",
        }
        accepted: dict[str, Any] = {}
        for key, value in updates.items():
            if key not in allowed or value in (None, ""):
                continue
            if key == CONFIRMED_PATHS_KEY and isinstance(value, dict):
                merged = dict(plan.parameters.get(key) or {})
                merged.update({str(name): bool(flag) for name, flag in value.items()})
                accepted[key] = merged
                continue
            if key == SKIPPED_STEPS_KEY and isinstance(value, list):
                merged = [str(item) for item in (plan.parameters.get(key) or [])]
                for item in value:
                    text = str(item).strip()
                    if text and text not in merged:
                        merged.append(text)
                accepted[key] = merged
                continue
            accepted[key] = value
        for target in OPERATOR_RESULT_TARGETS:
            if target in accepted:
                merged = dict(plan.parameters.get(CONFIRMED_PATHS_KEY) or {})
                if isinstance(accepted.get(CONFIRMED_PATHS_KEY), dict):
                    merged.update(accepted[CONFIRMED_PATHS_KEY])
                merged[target] = True
                accepted[CONFIRMED_PATHS_KEY] = merged
        ignored = sorted(set(updates) - set(accepted))
        if not accepted:
            return
        plan.parameters.update(accepted)
        path = self.run_dir / "parameter_updates.jsonl"
        payload = {"step_key": step_key, "accepted": accepted, "ignored": ignored}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self.events.emit(
            "parameter_update",
            "Runtime parameters updated from verified evidence or operator intervention.",
            step_key=step_key,
            data=payload,
        )
        self._write_plan(plan)

    @staticmethod
    def _receipt_event_data(receipt: ExecutionReceipt) -> dict[str, Any]:
        return {
            "ok": receipt.ok,
            "executed": receipt.executed,
            "receipt_message": receipt.message,
            **receipt.evidence,
        }

    def _write_plan(self, plan: MissionPlan) -> None:
        payload = {
            "mission_id": plan.mission_id,
            "profile": plan.profile,
            "instruction": plan.instruction,
            "summary": plan.summary,
            "planning_context": plan.planning_context,
            "parameters": plan.parameters,
            "requested_capabilities": [cap.value for cap in plan.requested_capabilities],
            "steps": [
                {
                    "key": step.key,
                    "title": step.title,
                    "description": step.description,
                    "kind": step.kind.value,
                    "action": step.action,
                    "verification": step.verification,
                    "risk": step.risk.value,
                    "target_key": step.target_key,
                    "skip_param": step.skip_param,
                    "skippable": step.skippable,
                    "depends_on": list(step.depends_on),
                    "required_params": list(step.required_params),
                    "required_capabilities": [cap.value for cap in step.required_capabilities],
                    "timeout_s": step.timeout_s,
                    "safe_to_retry": step.safe_to_retry,
                    "physical_motion": step.physical_motion,
                }
                for step in plan.steps
            ],
        }
        (self.run_dir / "plan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    def _append_record(self, record: StepRecord) -> None:
        path = self.run_dir / "records.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False, default=str) + "\n")

    def _collect_artifacts(self, records: list[StepRecord]) -> dict[str, str]:
        artifacts: dict[str, str] = {}
        keys = (
            "config_path",
            "ply_path",
            "segmented_ply_path",
            "viewer_url",
            "transforms_path",
            "input_path",
            "processed_dir",
            "export_dir",
            "log_path",
            "global_map_path",
            "pose_count",
        )
        for record in records:
            for source in (record.receipt.evidence, record.verification.evidence):
                for key in keys:
                    value = source.get(key)
                    if value:
                        artifacts[key] = str(value)
                updates = source.get("parameter_updates")
                if isinstance(updates, dict):
                    for key in ("global_map_path", "nerfstudio_input_path", "segmented_ply_path"):
                        if updates.get(key):
                            artifacts[key] = str(updates[key])
        return artifacts

    def _write_report(
        self,
        plan: MissionPlan,
        records: list[StepRecord],
        status: str,
        failure: str,
        artifacts: dict[str, str],
    ) -> Path:
        path = self.run_dir / "report.md"
        record_payloads = [record.to_dict() for record in records]
        markdown = self.planner.write_final_report(
            plan,
            status=status,
            failure=failure,
            records=record_payloads,
            artifacts=artifacts,
        )
        path.write_text(markdown, encoding="utf-8")
        return path
