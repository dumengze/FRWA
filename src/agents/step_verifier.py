"""Deterministic postconditions for fruit-tree reconstruction steps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.integrations.nerfstudio import NerfstudioAdapter
from src.models import (
    ExecutionReceipt,
    FailureKind,
    MissionPlan,
    StepContract,
    StepRecord,
    VerificationReport,
)


class StepVerifier:
    def __init__(self, nerfstudio: NerfstudioAdapter, *, dry_run: bool = False) -> None:
        self.nerfstudio = nerfstudio
        self.dry_run = dry_run

    def verify(
        self,
        plan: MissionPlan,
        step: StepContract,
        receipt: ExecutionReceipt,
        history: tuple[StepRecord, ...],
    ) -> VerificationReport:
        if self.dry_run:
            return VerificationReport(
                True,
                FailureKind.NONE,
                "Simulation mode: deterministic verification accepted without live artifacts.",
                {"dry_run": True},
            )

        checkers = {
            "stage_prompt_ready": lambda: self._verify_stage_prompt(receipt),
            "manual_data_path_received": lambda: self._verify_manual_handoff(receipt),
            "command_succeeded": lambda: self._verify_command(receipt),
            "poses_sufficient": lambda: self._verify_poses(plan.parameters, receipt),
            "training_config_created": lambda: self._verify_training_config(receipt),
            "pointcloud_created": lambda: self._verify_pointcloud(receipt),
            "final_result_valid": lambda: self._verify_final(history, receipt),
            "viewer_opened": lambda: self._verify_viewer(receipt),
        }
        checker = checkers.get(step.verification)
        if checker is None:
            return VerificationReport(
                False,
                FailureKind.STATE_MISMATCH,
                f"Unknown verification contract: {step.verification}",
            )
        return checker()

    @staticmethod
    def _verify_stage_prompt(receipt: ExecutionReceipt) -> VerificationReport:
        if receipt.ok and receipt.evidence.get("stage_prompt_ready"):
            return VerificationReport(
                True,
                FailureKind.NONE,
                "Operator instructions for the manual stage are ready.",
                dict(receipt.evidence),
            )
        return VerificationReport(
            False,
            FailureKind.ACTION_FAILED,
            receipt.message or "Manual-stage operator instructions were not prepared.",
            dict(receipt.evidence),
        )

    @staticmethod
    def _verify_manual_handoff(receipt: ExecutionReceipt) -> VerificationReport:
        from src.operator_data import validate_result_path

        updates = receipt.evidence.get("parameter_updates") or {}
        path = str(receipt.evidence.get("input_path") or "")
        target = str(receipt.evidence.get("target_param") or "")
        if not target and isinstance(updates, dict) and updates:
            target = str(next(iter(updates.keys()), "") or "")
        if receipt.ok and path and updates:
            if target:
                ok, reason = validate_result_path(target, path)
                if not ok:
                    return VerificationReport(
                        False,
                        FailureKind.INPUT_INVALID,
                        reason,
                        dict(receipt.evidence),
                    )
            elif not Path(path).exists():
                return VerificationReport(
                    False,
                    FailureKind.INPUT_INVALID,
                    f"Manual handoff path does not exist: {path}",
                    dict(receipt.evidence),
                )
            return VerificationReport(
                True,
                FailureKind.NONE,
                "Manual handoff path was received and matches the expected format.",
                dict(receipt.evidence),
            )
        return VerificationReport(
            False,
            FailureKind.INPUT_INVALID if path else FailureKind.TIMEOUT,
            receipt.message or "Manual handoff path was not received.",
            dict(receipt.evidence),
        )

    @staticmethod
    def _verify_command(receipt: ExecutionReceipt) -> VerificationReport:
        if receipt.ok:
            return VerificationReport(True, FailureKind.NONE, receipt.message, dict(receipt.evidence))
        kind = FailureKind.TIMEOUT if receipt.evidence.get("timed_out") else FailureKind.COMMAND_FAILED
        return VerificationReport(False, kind, receipt.message, dict(receipt.evidence))

    def _verify_poses(self, params: dict[str, Any], receipt: ExecutionReceipt) -> VerificationReport:
        if not receipt.ok:
            return VerificationReport(False, FailureKind.COMMAND_FAILED, receipt.message, dict(receipt.evidence))
        from src.operator_data import validate_result_path

        output_dir = Path(str(params.get("nerfstudio_output_dir") or "")).expanduser()
        layout_ok, layout_reason = validate_result_path("nerfstudio_output_dir", str(output_dir))
        count, transforms_path = NerfstudioAdapter.transforms_frame_count(output_dir)
        min_poses = int(params.get("min_pose_count") or 20)
        evidence = {
            **receipt.evidence,
            "pose_count": count,
            "min_pose_count": min_poses,
            "transforms_path": transforms_path,
        }
        if not layout_ok:
            return VerificationReport(
                False,
                FailureKind.ARTIFACT_MISSING,
                layout_reason,
                evidence,
            )
        if count < min_poses:
            return VerificationReport(
                False,
                FailureKind.QUALITY_INSUFFICIENT,
                f"COLMAP matched only {count} poses; at least {min_poses} are required before training.",
                evidence,
            )
        return VerificationReport(
            True,
            FailureKind.NONE,
            f"COLMAP produced {count} poses with the expected alignment layout.",
            evidence,
        )

    @staticmethod
    def _verify_training_config(receipt: ExecutionReceipt) -> VerificationReport:
        if not receipt.ok:
            return VerificationReport(False, FailureKind.COMMAND_FAILED, receipt.message, dict(receipt.evidence))
        config = str(receipt.evidence.get("config_path") or "")
        if not config or not Path(config).exists():
            return VerificationReport(
                False,
                FailureKind.ARTIFACT_MISSING,
                "Training finished without a current-run config.yml.",
                dict(receipt.evidence),
            )
        return VerificationReport(
            True,
            FailureKind.NONE,
            "Training created a current-run config.yml.",
            dict(receipt.evidence),
        )

    def _verify_pointcloud(self, receipt: ExecutionReceipt) -> VerificationReport:
        if not receipt.ok:
            return VerificationReport(False, FailureKind.COMMAND_FAILED, receipt.message, dict(receipt.evidence))
        ply = str(receipt.evidence.get("ply_path") or "")
        if not ply:
            return VerificationReport(
                False,
                FailureKind.ARTIFACT_MISSING,
                "Point-cloud export did not produce a PLY path.",
                dict(receipt.evidence),
            )
        inspection = NerfstudioAdapter.inspect_ply(ply)
        evidence = {**receipt.evidence, **inspection}
        if not inspection.get("valid"):
            return VerificationReport(
                False,
                FailureKind.QUALITY_INSUFFICIENT,
                str(inspection.get("reason") or "The exported PLY is invalid."),
                evidence,
            )
        return VerificationReport(True, FailureKind.NONE, "Exported PLY point cloud is valid.", evidence)

    def _verify_final(self, history: tuple[StepRecord, ...], receipt: ExecutionReceipt) -> VerificationReport:
        ply = ""
        for record in reversed(history):
            ply = str(
                record.receipt.evidence.get("ply_path")
                or record.verification.evidence.get("ply_path")
                or ""
            )
            if ply:
                break
        if not ply:
            ply = str(receipt.evidence.get("ply_path") or "")
        if not ply:
            return VerificationReport(
                False,
                FailureKind.ARTIFACT_MISSING,
                "Final verification could not find an exported PLY artifact.",
            )
        inspection = NerfstudioAdapter.inspect_ply(ply)
        evidence = {
            **receipt.evidence,
            **inspection,
            "ply_path": ply,
        }
        if not inspection.get("valid"):
            return VerificationReport(
                False,
                FailureKind.QUALITY_INSUFFICIENT,
                str(inspection.get("reason") or "Final reconstruction PLY validation failed."),
                evidence,
            )
        return VerificationReport(
            True,
            FailureKind.NONE,
            "Final reconstruction PLY result is valid.",
            evidence,
        )

    @staticmethod
    def _verify_viewer(receipt: ExecutionReceipt) -> VerificationReport:
        if receipt.ok and (
            receipt.evidence.get("viewer_requested") or receipt.evidence.get("operator_skipped")
        ):
            url = str(receipt.evidence.get("viewer_url") or "")
            skipped = bool(receipt.evidence.get("operator_skipped"))
            if skipped:
                message = "Operator skipped the Nerfstudio viewer step."
            elif url:
                message = f"Nerfstudio viewer URL is ready: {url}"
            else:
                message = "Nerfstudio viewer open request was accepted."
            return VerificationReport(
                True,
                FailureKind.NONE,
                message,
                dict(receipt.evidence),
            )
        return VerificationReport(
            False,
            FailureKind.ACTION_FAILED,
            receipt.message or "Nerfstudio viewer was not requested.",
            dict(receipt.evidence),
        )
