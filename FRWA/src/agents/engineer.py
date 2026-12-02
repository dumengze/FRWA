"""Engineer agent: propose and execute fixed CLI / handoff tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from src.integrations.external_tools import ExternalToolAdapter
from src.integrations.nerfstudio import NerfstudioAdapter
from src.models import ExecutionReceipt, StepContract, StepRecord, ToolProposal
from src.operator_data import (
    candidate_path,
    confirm_updates,
    is_ready,
    path_exists,
    skip_param_for,
)


_DEFAULT_STAGE1_INSTRUCTIONS = (
    "Start task/mapping.sh offline on the robot host to acquire the global map. "
    "When mapping finishes, return the .ply or .pcd point-cloud file path. "
    "To skip mapping, submit an existing .ply or .pcd map file now."
)

_DEFAULT_STAGE2_INSTRUCTIONS = (
    "Finish single-tree UAV PNG capture offline. "
    "When capture finishes, return the folder that contains the PNG frames "
    "(typically hundreds of sequential files such as frame_00001.png, frame_00002.png, ...). "
    "To skip capture, submit an existing PNG folder now."
)

_DEFAULT_SEGMENTATION_INSTRUCTIONS = (
    "Segment the target tree from the global map offline, before UAV capture. "
    "When segmentation finishes, return the segmented .ply file path "
    "(for example tree_segment.ply). "
    "To skip segmentation, submit an existing segmented .ply file now."
)


class EngineerAgent:
    """Propose tool calls for immutable steps and execute them after audit approval."""

    def __init__(
        self,
        nerfstudio: NerfstudioAdapter,
        handoff: ExternalToolAdapter,
    ) -> None:
        self.nerfstudio = nerfstudio
        self.handoff = handoff

    def propose(
        self,
        step: StepContract,
        params: dict[str, Any],
        history: tuple[StepRecord, ...],
    ) -> ToolProposal:
        if step.action == "prompt_manual_stage":
            target = skip_param_for(step)
            instructions = self._operator_instructions(step, params)
            candidate = candidate_path(params, target) if target else ""
            skip_note = (
                f"\n\nSkip is allowed only if you submit an existing `{target}` path now."
                if target
                else "\n\nThis step can be skipped without a result path."
            )
            return ToolProposal(
                tool_name="prompt_manual_stage",
                summary=f"{instructions}{skip_note}",
                parameters={
                    "instructions": instructions,
                    "allow_skip": True,
                    "target_param": target,
                    "candidate_path": candidate,
                },
                expected_outputs={"handoff_readme": "runs/<mission>/handoff/..."},
                evidence={"target_param": target, "candidate_path": candidate},
            )

        if step.action == "wait_for_manual_path":
            target = step.target_key or str(params.get("manual_handoff_target_param") or "nerfstudio_input_path")
            current = candidate_path(params, target)
            ready = is_ready(params, target)
            if ready:
                summary = f"Use the confirmed `{target}` path: {current}"
            elif path_exists(current):
                summary = (
                    f"A candidate `{target}` path exists but is not confirmed yet: {current}. "
                    "Ask the operator to confirm it or replace it."
                )
            else:
                summary = (
                    f"Need a confirmed `{target}` path before later steps can run. "
                    "If this stage was skipped, the operator must still provide the existing result."
                )
            return ToolProposal(
                tool_name="wait_for_manual_path",
                summary=summary,
                parameters={"manual_handoff_target_param": target, "step_key": step.key},
                expected_inputs={target: current},
                expected_outputs={target: "confirmed operator-supplied path"},
                evidence={
                    "target_param": target,
                    "current_path": current,
                    "path_exists": path_exists(current),
                    "path_confirmed": ready,
                },
            )

        if step.action == "check_nerfstudio_environment":
            workdir = str(params.get("nerfstudio_workdir") or "")
            env = str(params.get("conda_env") or "nerfstudio")
            argv = tuple(
                NerfstudioAdapter.activated_terminal_argv(
                    workdir,
                    env,
                    ["python", "-c", NerfstudioAdapter.environment_probe()],
                )
            )
            return ToolProposal(
                tool_name="check_nerfstudio_environment",
                summary=f"Validate Nerfstudio inside conda sub-env `{env}` via `conda run -n` (not base Python).",
                parameters={"conda_env": env, "nerfstudio_workdir": workdir},
                expected_inputs={"nerfstudio_workdir": workdir, "conda_env": env},
                argv_preview=argv,
            )

        if step.action == "process_nerfstudio_data":
            input_path = str(params.get("nerfstudio_input_path") or "")
            output_dir = str(params.get("nerfstudio_output_dir") or "")
            kind = str(params.get("nerfstudio_process_kind") or "images")
            workdir = str(params.get("nerfstudio_workdir") or "")
            env = str(params.get("conda_env") or "nerfstudio")
            tool_args = [
                "ns-process-data",
                kind,
                "--data",
                input_path,
                "--output-dir",
                output_dir,
            ]
            return ToolProposal(
                tool_name="process_nerfstudio_data",
                summary="Run COLMAP pose estimation via ns-process-data.",
                parameters={
                    "nerfstudio_input_path": input_path,
                    "nerfstudio_output_dir": output_dir,
                    "nerfstudio_process_kind": kind,
                },
                expected_inputs={"nerfstudio_input_path": input_path},
                expected_outputs={
                    "transforms_path": str(Path(output_dir) / "transforms.json"),
                    "colmap_dir": str(Path(output_dir) / "colmap"),
                    "images_dir": str(Path(output_dir) / "images"),
                    "sparse_pc_path": str(Path(output_dir) / "sparse_pc.ply"),
                },
                argv_preview=tuple(NerfstudioAdapter.activated_terminal_argv(workdir, env, tool_args)),
            )

        if step.action == "train_nerfacto":
            data_dir = str(params.get("nerfstudio_output_dir") or "")
            workdir = str(params.get("nerfstudio_workdir") or "")
            env = str(params.get("conda_env") or "nerfstudio")
            training_root = str(params.get("nerfstudio_training_output_dir") or "").strip()
            tool_args = [
                "ns-train",
                "nerfacto",
                "--data",
                data_dir,
                "--viewer.quit-on-train-completion",
                "True",
            ]
            if training_root:
                tool_args.extend(["--output-dir", training_root])
            pose_count = self._latest_evidence(history, "pose_count")
            return ToolProposal(
                tool_name="train_nerfacto",
                summary="Train Nerfacto on the processed PNG+JSON directory and capture the viewer URL.",
                parameters={"nerfstudio_output_dir": data_dir, "nerfstudio_training_output_dir": training_root},
                expected_inputs={"nerfstudio_output_dir": data_dir, "pose_count": pose_count},
                expected_outputs={"config_path": "outputs/.../config.yml", "viewer_url": "http://127.0.0.1:7007/"},
                argv_preview=tuple(NerfstudioAdapter.activated_terminal_argv(workdir, env, tool_args)),
                evidence={"pose_count": pose_count, "min_pose_count": str(params.get("min_pose_count") or 20)},
            )

        if step.action == "export_pointcloud":
            export_dir = str(params.get("nerfstudio_export_dir") or "")
            config = self._config_for_export(params, history)
            workdir = str(params.get("nerfstudio_workdir") or "")
            env = str(params.get("conda_env") or "nerfstudio")
            tool_args = [
                "ns-export",
                "pointcloud",
                "--load-config",
                config or "<pending-config.yml>",
                "--output-dir",
                export_dir,
                "--num-points",
                str(int(params.get("pointcloud_num_points", 1_000_000))),
                "--remove-outliers",
                "True",
                "--normal-method",
                "open3d",
                "--save-world-frame",
                "False",
            ]
            return ToolProposal(
                tool_name="export_pointcloud",
                summary="Export a reconstruction PLY (typically point_cloud.ply) from the trained Nerfacto config.",
                parameters={
                    "nerfstudio_export_dir": export_dir,
                    "config_path": config,
                    "pointcloud_num_points": int(params.get("pointcloud_num_points", 1_000_000)),
                },
                expected_inputs={"config_path": config},
                expected_outputs={"ply_path": str(Path(export_dir) / "point_cloud.ply")},
                argv_preview=tuple(NerfstudioAdapter.activated_terminal_argv(workdir, env, tool_args)),
            )

        if step.action == "verify_final_result":
            ply = candidate_path(params, "ply_path") or self._latest_evidence(history, "ply_path")
            return ToolProposal(
                tool_name="verify_final_result",
                summary="Deterministically verify the exported reconstruction PLY.",
                parameters={"ply_path": ply},
                expected_inputs={"ply_path": ply},
                expected_outputs={"ply_path": ply},
            )

        if step.action == "open_nerfstudio_viewer":
            url = self._latest_evidence(history, "viewer_url") or str(params.get("viewer_url") or "")
            config = self._config_for_export(params, history)
            workdir = str(params.get("nerfstudio_workdir") or "")
            env = str(params.get("conda_env") or "nerfstudio")
            tool_args = ["ns-viewer", "--load-config", config or "<pending-config.yml>"]
            return ToolProposal(
                tool_name="open_nerfstudio_viewer",
                summary=(
                    "Start ns-viewer from the trained config.yml (training's localhost URL dies "
                    "when ns-train exits), show the URL in Results, and open the browser."
                ),
                parameters={"viewer_url": url, "config_path": config},
                expected_inputs={"config_path": config},
                expected_outputs={"viewer_url": "http://127.0.0.1:7007/"},
                argv_preview=tuple(NerfstudioAdapter.activated_terminal_argv(workdir, env, tool_args)),
            )

        return ToolProposal(
            tool_name=step.action,
            summary=f"Unsupported tool action `{step.action}`.",
            evidence={"error": "unknown_action"},
        )

    def execute(
        self,
        step: StepContract,
        params: dict[str, Any],
        history: tuple[StepRecord, ...],
        proposal: ToolProposal | None = None,
    ) -> ExecutionReceipt:
        proposal = proposal or self.propose(step, params, history)
        try:
            if step.action == "prompt_manual_stage":
                return self._prompt_manual_stage(step, params, proposal)
            if step.action == "wait_for_manual_path":
                target = step.target_key or str(
                    proposal.parameters.get("manual_handoff_target_param")
                    or params.get("manual_handoff_target_param")
                    or "nerfstudio_input_path"
                )
                current = candidate_path(params, target)
                if is_ready(params, target):
                    path = str(Path(current).expanduser())
                    return ExecutionReceipt(
                        True,
                        False,
                        f"Confirmed `{target}` path is ready.",
                        {
                            "step_key": step.key,
                            "target_param": target,
                            "input_path": path,
                            "parameter_updates": confirm_updates(
                                params, target, path, skipped=False, step_key=step.key
                            ),
                            "already_present": True,
                        },
                    )
                return ExecutionReceipt(
                    False,
                    False,
                    f"No confirmed path for `{target}`. The operator must submit the result before later steps can run.",
                    {
                        "step_key": step.key,
                        "target_param": target,
                        "needs_human_input": True,
                        "candidate_path": current,
                    },
                )
            if step.action == "check_nerfstudio_environment":
                return self.nerfstudio.check_environment(params, step.timeout_s)
            if step.action == "process_nerfstudio_data":
                return self.nerfstudio.process_data(params, step.timeout_s)
            if step.action == "train_nerfacto":
                return self.nerfstudio.train(params, step.timeout_s)
            if step.action == "export_pointcloud":
                return self.nerfstudio.export(
                    params,
                    step.timeout_s,
                    self._config_for_export(params, history),
                )
            if step.action == "verify_final_result":
                ply = candidate_path(params, "ply_path") or self._latest_evidence(history, "ply_path")
                return ExecutionReceipt(
                    True,
                    False,
                    "Final-result verification is owned by the deterministic verifier.",
                    {
                        "observer_owned": True,
                        "ply_path": ply,
                    },
                )
            if step.action == "open_nerfstudio_viewer":
                config = self._config_for_export(params, history)
                if not config and not self.nerfstudio.runner.dry_run:
                    return ExecutionReceipt(
                        False,
                        False,
                        "No training config.yml is available to start ns-viewer.",
                    )
                if self.nerfstudio.runner.dry_run and not config:
                    return ExecutionReceipt(
                        True,
                        False,
                        "Dry-run: ns-viewer would start against a training config.yml.",
                        {
                            "viewer_url": "http://127.0.0.1:7007/",
                            "viewer_requested": True,
                            "open_nerfstudio_viewer": True,
                        },
                    )
                return self.nerfstudio.start_viewer(params, config, step.timeout_s)
            return ExecutionReceipt(False, False, f"Unknown engineer action: {step.action}")
        except (OSError, ValueError, FileNotFoundError) as exc:
            return ExecutionReceipt(
                False,
                False,
                f"Action input or external-software error: {exc}",
                {"exception": type(exc).__name__},
            )
        except Exception as exc:  # pragma: no cover - defensive
            return ExecutionReceipt(
                False,
                False,
                f"Engineer failure: {exc}",
                {"exception": type(exc).__name__},
            )

    def _prompt_manual_stage(
        self,
        step: StepContract,
        params: dict[str, Any],
        proposal: ToolProposal,
    ) -> ExecutionReceipt:
        instructions = str(proposal.parameters.get("instructions") or self._operator_instructions(step, params))
        target = skip_param_for(step) or str(proposal.parameters.get("target_param") or "")
        handoff_dir = self.handoff.run_dir / "handoff" / step.key.replace(".", "_")
        handoff_dir.mkdir(parents=True, exist_ok=True)
        readme = handoff_dir / "OPERATOR_INSTRUCTIONS.md"
        readme.write_text(
            "# Operator instructions\n\n"
            f"{instructions}\n\n"
            f"Step: `{step.key}`\n"
            f"Title: {step.title}\n"
            f"Skip result parameter: `{target or '(none)'}`\n",
            encoding="utf-8",
        )
        meta = {
            "step_key": step.key,
            "title": step.title,
            "instructions": instructions,
            "handoff_dir": str(handoff_dir),
            "target_param": target,
            "stage_prompt_ready": True,
        }
        (handoff_dir / "prompt.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return ExecutionReceipt(
            True,
            False,
            "Operator instructions were prepared for this step.",
            meta,
        )

    @staticmethod
    def _operator_instructions(step: StepContract, params: dict[str, Any]) -> str:
        target = skip_param_for(step)
        if target == "global_map_path":
            return str(params.get("stage1_operator_instructions") or _DEFAULT_STAGE1_INSTRUCTIONS)
        if target == "nerfstudio_input_path":
            return str(params.get("stage2_operator_instructions") or _DEFAULT_STAGE2_INSTRUCTIONS)
        if target == "segmented_ply_path":
            return str(params.get("segmentation_operator_instructions") or _DEFAULT_SEGMENTATION_INSTRUCTIONS)
        return step.description

    def _config_for_export(self, params: dict[str, Any], history: tuple[StepRecord, ...]) -> str:
        override = str(params.get("nerfstudio_export_config_path") or "").strip()
        if override:
            return override
        config = self._latest_evidence(history, "config_path")
        if config or not self.nerfstudio.runner.dry_run:
            return config
        root = str(
            params.get("nerfstudio_training_output_dir")
            or params.get("nerfstudio_workdir")
            or "."
        )
        return str(Path(root) / "_simulation_generated_config.yml")

    @staticmethod
    def _latest_evidence(history: Iterable[StepRecord], key: str) -> str:
        for record in reversed(tuple(history)):
            value = record.receipt.evidence.get(key) or record.verification.evidence.get(key)
            if value:
                return str(value)
        return ""
