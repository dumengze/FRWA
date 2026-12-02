"""Canonical fruit-tree reconstruction workflow.

The catalog is the only source of executable actions. The Planner may
interpret intent and audit tool proposals, but it cannot invent, delete, or
reorder mandatory steps. The default profile follows the built-in four-stage
process: manual mapping handoff (PLY/PCD), manual target-tree segmentation
(.ply) on that map, manual UAV-capture handoff (PNG folder), Nerfstudio CLI
process / train / export, then final-PLY verification and the browser viewer.
"""

from __future__ import annotations

from src.models import Capability, RiskLevel, StepContract, StepKind


FRUIT_TREE_RECONSTRUCTION_STEPS: tuple[StepContract, ...] = (
    StepContract(
        key="stage1.prompt_mapping",
        title="Prompt operator to start mapping",
        description=(
            "Ask the operator to start task/mapping.sh offline, or skip mapping "
            "and immediately supply an existing .ply or .pcd global-map file."
        ),
        kind=StepKind.HANDOFF,
        action="prompt_manual_stage",
        verification="stage_prompt_ready",
        required_capabilities=(Capability.HUMAN_HANDOFF, Capability.FILESYSTEM_WRITE),
        timeout_s=0,
        skip_param="global_map_path",
    ),
    StepContract(
        key="stage1.wait_global_map_path",
        title="Wait for global map path",
        description=(
            "Accept a confirmed global-map .ply or .pcd path. If mapping was skipped, the path was "
            "already collected. If mapping continued, freeze until the operator submits the map file."
        ),
        kind=StepKind.HANDOFF,
        action="wait_for_manual_path",
        verification="manual_data_path_received",
        target_key="global_map_path",
        depends_on=("stage1.prompt_mapping",),
        required_capabilities=(Capability.HUMAN_HANDOFF, Capability.FILESYSTEM_WRITE),
        timeout_s=0,
        safe_to_retry=True,
        skip_param="global_map_path",
    ),
    StepContract(
        key="segmentation.prompt",
        title="Prompt operator for target-tree segmentation",
        description=(
            "Ask the operator to segment the target tree from the global map offline, "
            "or skip and immediately supply a pre-segmented .ply point cloud "
            "(for example tree_segment.ply). This happens before UAV capture."
        ),
        kind=StepKind.HANDOFF,
        action="prompt_manual_stage",
        verification="stage_prompt_ready",
        depends_on=("stage1.wait_global_map_path",),
        required_capabilities=(Capability.HUMAN_HANDOFF, Capability.FILESYSTEM_WRITE),
        timeout_s=0,
        skip_param="segmented_ply_path",
    ),
    StepContract(
        key="segmentation.wait",
        title="Wait for segmented tree PLY",
        description=(
            "Accept a confirmed segmented target-tree .ply path. If segmentation was skipped, "
            "the path was already collected. Otherwise freeze until the operator submits the PLY file."
        ),
        kind=StepKind.HANDOFF,
        action="wait_for_manual_path",
        verification="manual_data_path_received",
        target_key="segmented_ply_path",
        depends_on=("segmentation.prompt",),
        required_capabilities=(Capability.HUMAN_HANDOFF, Capability.FILESYSTEM_WRITE),
        timeout_s=0,
        safe_to_retry=True,
        skip_param="segmented_ply_path",
    ),
    StepContract(
        key="stage2.prompt_uav_capture",
        title="Prompt operator for UAV capture",
        description=(
            "Ask the operator to finish single-tree UAV PNG capture offline, or skip capture "
            "and immediately supply an existing folder of PNG frames "
            "(typically hundreds of sequential images such as frame_00001.png)."
        ),
        kind=StepKind.HANDOFF,
        action="prompt_manual_stage",
        verification="stage_prompt_ready",
        depends_on=("segmentation.wait",),
        required_capabilities=(Capability.HUMAN_HANDOFF, Capability.FILESYSTEM_WRITE),
        timeout_s=0,
        skip_param="nerfstudio_input_path",
    ),
    StepContract(
        key="stage2.wait_capture_path",
        title="Wait for UAV capture path",
        description=(
            "Accept a confirmed UAV PNG-folder path as nerfstudio_input_path "
            "(a directory of many sequential .png frames). "
            "If capture was skipped, the path was already collected. Otherwise freeze until the operator submits the folder."
        ),
        kind=StepKind.HANDOFF,
        action="wait_for_manual_path",
        verification="manual_data_path_received",
        target_key="nerfstudio_input_path",
        depends_on=("stage2.prompt_uav_capture",),
        required_capabilities=(Capability.HUMAN_HANDOFF, Capability.FILESYSTEM_WRITE),
        timeout_s=0,
        safe_to_retry=True,
        skip_param="nerfstudio_input_path",
    ),
    StepContract(
        key="nerfstudio.environment",
        title="Validate the Nerfstudio environment",
        description=(
            "Enter the Nerfstudio repo root (the folder that contains data/), then run a "
            "probe via `conda run -n <conda_env>` so validation happens inside the named "
            "sub-environment (example nerfstudio), never base Python."
        ),
        kind=StepKind.CLI,
        action="check_nerfstudio_environment",
        verification="command_succeeded",
        depends_on=("stage2.wait_capture_path",),
        required_params=("conda_env", "nerfstudio_workdir"),
        required_capabilities=(Capability.COMMAND_EXECUTION,),
        timeout_s=120,
        skippable=True,
        skip_param="",
    ),
    StepContract(
        key="nerfstudio.process",
        title="Estimate camera poses with COLMAP",
        description=(
            "From the Nerfstudio repo root, run "
            "`ns-process-data images --data … --output-dir …` inside conda env `nerfstudio` "
            "(agent form: conda run -n nerfstudio --cwd <workdir>). "
            "Output includes transforms.json, colmap/, images/images_2/images_4/images_8, "
            "and typically sparse_pc.ply. If matched poses are too few, stop — reconstruction "
            "failed; do not train (Planner reads pose_count)."
        ),
        kind=StepKind.CLI,
        action="process_nerfstudio_data",
        verification="poses_sufficient",
        risk=RiskLevel.MEDIUM,
        depends_on=("nerfstudio.environment",),
        required_params=("nerfstudio_input_path", "nerfstudio_output_dir", "min_pose_count"),
        required_capabilities=(Capability.COMMAND_EXECUTION, Capability.FILESYSTEM_WRITE),
        timeout_s=7200,
        skip_param="nerfstudio_output_dir",
    ),
    StepContract(
        key="nerfstudio.train",
        title="Train the Nerfacto model",
        description=(
            "Run ns-train nerfacto against the processed PNG+JSON directory with "
            "`--viewer.quit-on-train-completion True` so training exits after finish "
            "(otherwise it hangs on 'Use ctrl+c to quit'). Capture the viewer URL and "
            "verify a newly generated config.yml from this run."
        ),
        kind=StepKind.CLI,
        action="train_nerfacto",
        verification="training_config_created",
        risk=RiskLevel.MEDIUM,
        depends_on=("nerfstudio.process",),
        required_params=("nerfstudio_output_dir",),
        required_capabilities=(Capability.COMMAND_EXECUTION, Capability.FILESYSTEM_WRITE),
        timeout_s=86400,
        safe_to_retry=False,
        skip_param="nerfstudio_export_config_path",
    ),
    StepContract(
        key="nerfstudio.export",
        title="Export the PLY point cloud",
        description=(
            "Run ns-export pointcloud with the selected config.yml and verify the "
            "exported reconstruction PLY (typically point_cloud.ply)."
        ),
        kind=StepKind.CLI,
        action="export_pointcloud",
        verification="pointcloud_created",
        risk=RiskLevel.MEDIUM,
        depends_on=("nerfstudio.train",),
        required_params=("nerfstudio_export_dir",),
        required_capabilities=(Capability.COMMAND_EXECUTION, Capability.FILESYSTEM_WRITE),
        timeout_s=3600,
        skip_param="ply_path",
    ),
    StepContract(
        key="result.verify",
        title="Verify the final result",
        description=(
            "Validate the exported reconstruction PLY: header, vertex count, file size, "
            "and output validity before visualization."
        ),
        kind=StepKind.VERIFY,
        action="verify_final_result",
        verification="final_result_valid",
        depends_on=("nerfstudio.export",),
        required_capabilities=(Capability.FILESYSTEM_WRITE,),
        timeout_s=30,
        safe_to_retry=False,
        skip_param="ply_path",
    ),
    StepContract(
        key="result.visualize",
        title="Open Nerfstudio viewer URL",
        description=(
            "Start `ns-viewer --load-config <config.yml>` so a live localhost viewer is available "
            "(the URL printed during training dies when ns-train exits). Place the URL in "
            "Results → Viewer URL and open it in the system browser. "
            "The reconstruction PLY remains a file artifact; local embedded PLY viewing is not used."
        ),
        kind=StepKind.VERIFY,
        action="open_nerfstudio_viewer",
        verification="viewer_opened",
        depends_on=("result.verify",),
        required_capabilities=(Capability.COMMAND_EXECUTION, Capability.FILESYSTEM_WRITE),
        timeout_s=180,
        safe_to_retry=True,
        skippable=True,
        skip_param="",
    ),
)

PROFILES: dict[str, tuple[StepContract, ...]] = {
    "fruit_tree_reconstruction": FRUIT_TREE_RECONSTRUCTION_STEPS,
}

DEFAULT_PROFILE = "fruit_tree_reconstruction"


def get_profile_steps(profile: str) -> tuple[StepContract, ...]:
    try:
        return PROFILES[profile]
    except KeyError as exc:
        raise ValueError(f"Unsupported mission profile: {profile}") from exc


def required_action_sequence(profile: str = DEFAULT_PROFILE) -> tuple[str, ...]:
    return tuple(step.action for step in get_profile_steps(profile))


def required_wait_targets(profile: str = DEFAULT_PROFILE) -> tuple[str, ...]:
    return tuple(step.target_key for step in get_profile_steps(profile) if step.action == "wait_for_manual_path")


def action_spec(action: str) -> StepContract:
    for step in FRUIT_TREE_RECONSTRUCTION_STEPS:
        if step.action == action:
            return step
    raise ValueError(f"Unsupported engineer action: {action}")


def allowed_action_catalog() -> str:
    lines = [
        "Canonical fruit_tree_reconstruction steps (runtime-owned, fixed order):",
        "",
    ]
    for index, step in enumerate(FRUIT_TREE_RECONSTRUCTION_STEPS, start=1):
        target = f" | skip_param={step.skip_param}" if step.skip_param else " | skip_param=(none)"
        lines.append(
            f"  {index}. {step.key} | action={step.action} | verify={step.verification}{target} | {step.title}"
        )
    lines.extend(
        [
            "",
            "The Planner restates the user request as a plan. It must not change this sequence.",
            "Every step can be skipped. Skip is allowed only when the operator supplies that step's skip_param result.",
            "Settings paths are prefills, not auto-confirmation. Skip is driven by skip_param, not by step-key names.",
        ]
    )
    return "\n".join(lines)


def workflow_prompt_catalog() -> str:
    return allowed_action_catalog()
