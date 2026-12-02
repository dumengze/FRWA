from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps


def test_fruit_tree_reconstruction_workflow_is_complete_and_linear():
    steps = get_profile_steps(DEFAULT_PROFILE)
    assert [step.key for step in steps] == [
        "stage1.prompt_mapping",
        "stage1.wait_global_map_path",
        "segmentation.prompt",
        "segmentation.wait",
        "stage2.prompt_uav_capture",
        "stage2.wait_capture_path",
        "nerfstudio.environment",
        "nerfstudio.process",
        "nerfstudio.train",
        "nerfstudio.export",
        "result.verify",
        "result.visualize",
    ]
    depends = {step.key: step.depends_on for step in steps}
    assert depends["segmentation.prompt"] == ("stage1.wait_global_map_path",)
    assert depends["segmentation.wait"] == ("segmentation.prompt",)
    assert depends["stage2.prompt_uav_capture"] == ("segmentation.wait",)
    assert depends["result.verify"] == ("nerfstudio.export",)
    assert all(step.action and step.verification for step in steps)
    assert all(not step.physical_motion for step in steps)


def test_handoff_targets_are_wired():
    steps = {step.key: step for step in get_profile_steps(DEFAULT_PROFILE)}
    assert steps["stage1.wait_global_map_path"].target_key == "global_map_path"
    assert steps["stage2.wait_capture_path"].target_key == "nerfstudio_input_path"
    assert steps["segmentation.wait"].target_key == "segmented_ply_path"
    assert steps["result.verify"].skip_param == "ply_path"
    assert steps["result.visualize"].action == "open_nerfstudio_viewer"
    assert steps["result.visualize"].skip_param == ""
