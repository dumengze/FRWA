from src.instruction_interpreter import InstructionInterpreter, PlanningError, extract_partial_steps, visible_plan_text
from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps

from tests.planner_fakes import BrokenPlanner, EightStepPlanner, StreamingPlanner, UnrelatedPlanner, generated_plan_payload


SETTINGS = {
    "planner": {"require_llm": True},
    "workflow": {
        "defaults": {
            "conda_env": "nerfstudio",
            "nerfstudio_workdir": ".",
            "nerfstudio_input_path": "input.mp4",
            "nerfstudio_output_dir": "processed",
            "nerfstudio_export_dir": "export",
            "min_pose_count": 20,
            "pointcloud_num_points": 1000,
        }
    },
    "nerfstudio": {"conda_env": "nerfstudio", "workdir": "."},
}


def test_unknown_instruction_requests_task_boundary_instead_of_defaulting():
    interpreter = InstructionInterpreter(UnrelatedPlanner(), SETTINGS)
    intent = interpreter.interpret("Please handle this")
    assert not intent.profile
    assert "fruit-tree" in intent.clarification.lower()


def test_missing_planner_model_does_not_use_a_local_template():
    interpreter = InstructionInterpreter(None, SETTINGS)
    try:
        interpreter.build_plan("Reconstruct one fruit tree", {})
    except PlanningError as exc:
        assert exc.code == "model_unavailable"
    else:
        raise AssertionError("Planning without an LLM must fail instead of using a catalog template.")


def test_frwa_instruction_streams_plan_then_attaches_fixed_workflow():
    instruction = "Reconstruct the north-row peach tree and open the PLY"
    deltas: list[str] = []
    attached: list[int] = []
    interpreter = InstructionInterpreter(StreamingPlanner(instruction), SETTINGS)
    plan = interpreter.build_plan(
        instruction,
        {},
        on_delta=lambda event: deltas.append(str(event.get("text") or "")),
        on_partial_steps=lambda steps: attached.append(len(steps)),
    )
    catalog = get_profile_steps(DEFAULT_PROFILE)
    assert plan.profile == DEFAULT_PROFILE
    assert plan.planning_context["source"] == "llm_plan_workflow_steps"
    assert "peach tree" in plan.planning_context["plan_markdown"]
    assert [step.key for step in plan.steps] == [step.key for step in catalog]
    assert [step.title for step in plan.steps] == [step.title for step in catalog]
    assert any("peach tree" in text for text in deltas)
    assert attached == [12]


def test_incomplete_llm_step_list_does_not_block_fixed_workflow():
    plan = InstructionInterpreter(EightStepPlanner(), SETTINGS).build_plan(
        "Reconstruct one fruit tree",
        {},
    )
    catalog = get_profile_steps(DEFAULT_PROFILE)
    assert len(plan.steps) == 12
    assert [step.key for step in plan.steps] == [step.key for step in catalog]
    assert [step.title for step in plan.steps] == [step.title for step in catalog]
    assert "steps" in plan.planning_context["ignored_model_fields"]


def test_planner_prompt_asks_for_restatement_not_custom_steps():
    from src.prompts import planning_system_prompt, planning_user_prompt

    system = planning_system_prompt()
    user = planning_user_prompt("Reconstruct one fruit tree", {})
    assert "Do not return a `steps` array" in system
    assert "The executable workflow is FIXED" in system
    assert "Do not claim to open or read external manuals" in system
    assert "BUILT-IN PROCESS GUIDANCE" in system
    assert "OPERATOR MANUAL" not in system
    assert "Do not emit a custom steps list" in user


def test_invalid_local_planner_does_not_fall_back_to_template(tmp_path):
    interpreter = InstructionInterpreter(BrokenPlanner(), SETTINGS)
    try:
        interpreter.build_plan(
            "Reconstruct one fruit tree",
            {
                "nerfstudio_input_path": str(tmp_path / "input.mp4"),
                "nerfstudio_output_dir": str(tmp_path / "processed"),
                "nerfstudio_export_dir": str(tmp_path / "export"),
                "nerfstudio_workdir": str(tmp_path),
            },
        )
    except PlanningError as caught:
        assert caught.code == "model_contract_error"
        assert "No keyword or catalog template" in " ".join(caught.issues)
    else:
        raise AssertionError("Broken planner JSON must not be replaced by a local template.")


def test_soft_missing_information_does_not_block_planning():
    class SoftMissingPlanner(StreamingPlanner):
        def chat_stream(self, system, user, *, schema=None, on_delta=None):
            payload = super().chat_stream(system, user, schema=schema, on_delta=on_delta)
            payload["missing_information"] = [
                "Confirmation that the video contains sufficient multi-view coverage for accurate reconstruction"
            ]
            return payload

    plan = InstructionInterpreter(SoftMissingPlanner(), SETTINGS).build_plan(
        "Reconstruct one fruit tree",
        {},
    )
    assert plan.profile == DEFAULT_PROFILE
    assert plan.planning_context["missing_information"] == []
    assert any("multi-view" in item for item in plan.planning_context["assumptions"])


def test_build_plan_does_not_require_operator_data_paths():
    settings = {
        "planner": {"require_llm": True},
        "workflow": {
            "defaults": {
                "conda_env": "nerfstudio",
                "nerfstudio_workdir": ".",
                "nerfstudio_output_dir": "processed",
                "nerfstudio_export_dir": "export",
                "min_pose_count": 20,
                "pointcloud_num_points": 1000,
            }
        },
        "nerfstudio": {"conda_env": "nerfstudio", "workdir": "."},
    }
    interpreter = InstructionInterpreter(StreamingPlanner(), settings)
    plan = interpreter.build_plan(
        "Reconstruct one fruit tree",
        {},
    )
    assert plan.profile == DEFAULT_PROFILE
    assert not plan.parameters.get("global_map_path")
    assert plan.parameters.get("confirmed_operator_paths") == {}


def test_visible_plan_text_and_partial_steps_parse_from_stream_buffer():
    payload = generated_plan_payload("Reconstruct one fruit tree")
    import json

    encoded = json.dumps(payload)
    midpoint = encoded.find('"title"') + 40
    partial = extract_partial_steps(encoded[: midpoint + 200])
    assert visible_plan_text(encoded).startswith("# Plan")
    assert visible_plan_text('{"profile":"fruit_tree_reconstruction","confidence":0.9') == "Writing the mission plan…"
    assert visible_plan_text('{"objective":"Carry out reconstruction","decision_summary":"Short"}') == (
        "Writing the mission plan…"
    )
    assert "{" not in visible_plan_text('{"plan_markdown":"First line of the streamed plan')
    assert isinstance(partial, list)
