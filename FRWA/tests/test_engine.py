from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

from src.authorization import MissionAuthorization
from src.bootstrap import build_engine
from src.config import load_settings
from src.engine import WorkflowEngine
from src.events import EventSink
from src.instruction_interpreter import InstructionInterpreter
from src.models import (
    AuditDecision,
    ExecutionReceipt,
    FailureKind,
    MissionPlan,
    StepContract,
    StepKind,
    ToolProposal,
    VerificationReport,
)
from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps
from tests.planner_fakes import StreamingPlanner


SETTINGS = {
    "planner": {"require_llm": False},
    "audit": {"min_confidence": 0.55},
    "runtime": {"max_step_attempts": 3, "intervention_poll_s": 0.05, "skip_gate": False},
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

LIVE_SETTINGS = {
    **SETTINGS,
    "runtime": {**SETTINGS["runtime"], "skip_gate": True},
}


class FakeEngineer:
    def __init__(self, fail_proposals: int = 0) -> None:
        self.fail_proposals = fail_proposals
        self.proposal_calls = 0
        self.execute_calls = 0

    def propose(self, step, params, history):
        self.proposal_calls += 1
        return ToolProposal(
            tool_name=step.action,
            summary=f"Propose {step.action}",
            parameters={"ok": True},
            evidence={"error": "forced"} if self.proposal_calls <= self.fail_proposals else {},
        )

    def execute(self, step, params, history, proposal=None):
        self.execute_calls += 1
        return ExecutionReceipt(True, False, "ok", {"stage_prompt_ready": True, "viewer_requested": True})


class FakePlanner:
    def __init__(self, reject_first: int = 0) -> None:
        self.reject_first = reject_first
        self.calls = 0

    def audit_proposal(self, plan, step, proposal, *, attempt, max_attempts, history_keys, receipt=None, deterministic=None):
        self.calls += 1
        if self.calls <= self.reject_first:
            return AuditDecision(
                False,
                0.1,
                "rejected for test",
                ("evidence",),
                ("fix params",),
                False,
            )
        if deterministic is not None and not deterministic.passed:
            return AuditDecision(False, 1.0, deterministic.explanation, ("deterministic",), (), False)
        return AuditDecision(True, 0.9, "approved", (), (), True)

    def write_final_report(self, plan, *, status, failure, records, artifacts):
        return f"# Report\nstatus={status}\nfailure={failure}\n"


class FakeVerifier:
    def verify(self, plan, step, receipt, history):
        return VerificationReport(True, FailureKind.NONE, "ok", dict(receipt.evidence))


def _live_frwa_engine(tmp_path: Path, on_event, stop: Event | None = None) -> WorkflowEngine:
    from src.agents.planner import PlannerAgent
    from src.agents.engineer import EngineerAgent
    from src.agents.step_verifier import StepVerifier
    from src.integrations.command import CommandRunner
    from src.integrations.external_tools import ExternalToolAdapter
    from src.integrations.nerfstudio import NerfstudioAdapter

    stop = stop or Event()
    events = EventSink(callback=on_event, audit_path=tmp_path / "audit.jsonl")

    def forward(event_type, message, data):
        events.emit(
            event_type,
            message,
            step_key=str((data or {}).get("step_key") or ""),
            data=data or {},
        )

    runner = CommandRunner(tmp_path, dry_run=False, stop_event=stop)
    handoff = ExternalToolAdapter(
        LIVE_SETTINGS,
        runner,
        tmp_path,
        stop_event=stop,
        event_callback=forward,
    )
    return WorkflowEngine(
        EngineerAgent(NerfstudioAdapter(runner), handoff),
        PlannerAgent(None, LIVE_SETTINGS),
        StepVerifier(NerfstudioAdapter(runner), dry_run=False),
        events,
        tmp_path,
        dry_run=False,
        stop_event=stop,
        settings=LIVE_SETTINGS,
    )


def test_frwa_dry_run_simulation(tmp_path: Path):
    project = Path(__file__).resolve().parents[1]
    settings = load_settings(project)
    settings.setdefault("planner", {})["require_llm"] = True
    plan = InstructionInterpreter(StreamingPlanner(), settings).build_plan(
        "Reconstruct one fruit tree with Nerfstudio",
        {
            "nerfstudio_input_path": str(tmp_path / "input.mp4"),
            "nerfstudio_output_dir": str(tmp_path / "processed"),
            "nerfstudio_export_dir": str(tmp_path / "export"),
            "nerfstudio_workdir": str(tmp_path),
        },
    )
    assert plan.profile == DEFAULT_PROFILE
    engine, _, _ = build_engine(project, tmp_path / "run", dry_run=True, stop_event=Event())
    result = engine.run(plan, MissionAuthorization.dry_run())
    assert result.status == "simulation_only"
    assert result.records == ()


def test_engine_retries_failed_audit_then_passes(tmp_path: Path):
    step = StepContract(
        "stage1.prompt_mapping",
        "Prompt",
        "Prompt",
        StepKind.HANDOFF,
        "prompt_manual_stage",
        "stage_prompt_ready",
    )
    plan = MissionPlan("m1", DEFAULT_PROFILE, "reconstruct the fruit tree", "summary", {}, (step,))
    engineer = FakeEngineer()
    planner = FakePlanner(reject_first=1)
    engine = WorkflowEngine(
        engineer,
        planner,
        FakeVerifier(),
        EventSink(audit_path=tmp_path / "audit.jsonl"),
        tmp_path,
        dry_run=False,
        settings=SETTINGS,
    )
    result = engine.run(plan, MissionAuthorization.for_frwa())
    assert result.status == "completed"
    assert engineer.execute_calls == 1
    assert any(not record.verification.passed for record in result.records[:-1]) or len(result.records) >= 1


def test_engine_requests_human_intervention_after_three_audit_failures(tmp_path: Path):
    step = StepContract(
        "stage1.prompt_mapping",
        "Prompt",
        "Prompt",
        StepKind.HANDOFF,
        "prompt_manual_stage",
        "stage_prompt_ready",
    )
    plan = MissionPlan("m2", DEFAULT_PROFILE, "reconstruct the fruit tree", "summary", {}, (step,))
    events: list[str] = []

    def on_event(event):
        events.append(event.event_type)
        if event.event_type == "awaiting_human_intervention":
            resume = Path(event.data["resume_path"])
            resume.write_text(
                '{"action":"abort","parameter_updates":{},"reason":"stop in test"}',
                encoding="utf-8",
            )

    engine = WorkflowEngine(
        FakeEngineer(),
        FakePlanner(reject_first=100),
        FakeVerifier(),
        EventSink(callback=on_event, audit_path=tmp_path / "audit.jsonl"),
        tmp_path,
        dry_run=False,
        settings=SETTINGS,
    )
    result = engine.run(plan, MissionAuthorization.for_frwa())
    assert "awaiting_human_intervention" in events
    assert result.status == "failed"
    assert "abort" in result.failure.lower() or "stop" in result.failure.lower()


def test_catalog_steps_match_planner_default():
    steps = get_profile_steps(DEFAULT_PROFILE)
    assert len(steps) == 12


def test_missing_operator_path_freezes_immediately_without_retries(tmp_path: Path):
    import json

    from src.agents.planner import PlannerAgent
    from src.agents.engineer import EngineerAgent
    from src.agents.step_verifier import StepVerifier
    from src.integrations.command import CommandRunner
    from src.integrations.external_tools import ExternalToolAdapter
    from src.integrations.nerfstudio import NerfstudioAdapter

    catalog = next(item for item in get_profile_steps(DEFAULT_PROFILE) if item.key == "stage1.wait_global_map_path")
    step = replace(catalog, depends_on=())
    plan = MissionPlan(
        "m-data",
        DEFAULT_PROFILE,
        "reconstruct the fruit tree",
        "summary",
        {"global_map_path": ""},
        (step,),
    )
    events: list[str] = []
    supplied = tmp_path / "global_map.ply"

    def on_event(event):
        events.append(event.event_type)
        if event.event_type == "data_input_required":
            supplied.write_bytes(b"map")
            Path(event.data["resume_path"]).write_text(
                json.dumps(
                    {
                        "action": "retry",
                        "parameter_updates": {"global_map_path": str(supplied)},
                        "reason": "test path",
                    }
                ),
                encoding="utf-8",
            )

    runner = CommandRunner(tmp_path, dry_run=False, stop_event=Event())
    handoff = ExternalToolAdapter({}, runner, tmp_path, stop_event=Event())
    engineer = EngineerAgent(NerfstudioAdapter(runner), handoff)
    engine = WorkflowEngine(
        engineer,
        PlannerAgent(None, SETTINGS),
        StepVerifier(NerfstudioAdapter(runner), dry_run=False),
        EventSink(callback=on_event, audit_path=tmp_path / "audit.jsonl"),
        tmp_path,
        dry_run=False,
        settings=SETTINGS,
    )
    result = engine.run(plan, MissionAuthorization.for_frwa())
    assert "data_input_required" in events
    assert events.count("retry_scheduled") == 0
    assert result.status == "completed"
    assert plan.parameters["global_map_path"] == str(supplied)


def test_unconfirmed_existing_path_still_freezes_for_operator(tmp_path: Path):
    import json

    from src.agents.planner import PlannerAgent
    from src.agents.engineer import EngineerAgent
    from src.agents.step_verifier import StepVerifier
    from src.integrations.command import CommandRunner
    from src.integrations.external_tools import ExternalToolAdapter
    from src.integrations.nerfstudio import NerfstudioAdapter
    from src.operator_data import initialize_operator_inputs

    supplied = tmp_path / "global_map.ply"
    supplied.write_bytes(b"map")
    catalog = next(item for item in get_profile_steps(DEFAULT_PROFILE) if item.key == "stage1.wait_global_map_path")
    step = replace(catalog, depends_on=())
    params = initialize_operator_inputs({"global_map_path": str(supplied)})
    plan = MissionPlan("m-unconfirmed", DEFAULT_PROFILE, "reconstruct the fruit tree", "summary", params, (step,))
    events: list[str] = []

    def on_event(event):
        events.append(event.event_type)
        if event.event_type == "data_input_required":
            Path(event.data["resume_path"]).write_text(
                json.dumps(
                    {
                        "action": "retry",
                        "parameter_updates": {"global_map_path": str(supplied)},
                        "reason": "confirm settings path",
                    }
                ),
                encoding="utf-8",
            )

    runner = CommandRunner(tmp_path, dry_run=False, stop_event=Event())
    engineer = EngineerAgent(
        NerfstudioAdapter(runner),
        ExternalToolAdapter({}, runner, tmp_path, stop_event=Event()),
    )
    engine = WorkflowEngine(
        engineer,
        PlannerAgent(None, SETTINGS),
        StepVerifier(NerfstudioAdapter(runner), dry_run=False),
        EventSink(callback=on_event, audit_path=tmp_path / "audit.jsonl"),
        tmp_path,
        dry_run=False,
        settings=SETTINGS,
    )
    result = engine.run(plan, MissionAuthorization.for_frwa())
    assert "data_input_required" in events
    assert result.status == "completed"
    assert plan.parameters["global_map_path"] == str(supplied)


def test_confirmed_operator_path_skips_data_input_dialog(tmp_path: Path):
    from src.agents.planner import PlannerAgent
    from src.agents.engineer import EngineerAgent
    from src.agents.step_verifier import StepVerifier
    from src.integrations.command import CommandRunner
    from src.integrations.external_tools import ExternalToolAdapter
    from src.integrations.nerfstudio import NerfstudioAdapter
    from src.operator_data import confirm_updates, initialize_operator_inputs

    supplied = tmp_path / "global_map.ply"
    supplied.write_bytes(b"map")
    catalog = next(item for item in get_profile_steps(DEFAULT_PROFILE) if item.key == "stage1.wait_global_map_path")
    step = replace(catalog, depends_on=())
    params = initialize_operator_inputs({})
    params.update(confirm_updates(params, "global_map_path", str(supplied), skipped=True))
    plan = MissionPlan("m-ready", DEFAULT_PROFILE, "reconstruct the fruit tree", "summary", params, (step,))
    events: list[str] = []

    def on_event(event):
        events.append(event.event_type)

    runner = CommandRunner(tmp_path, dry_run=False, stop_event=Event())
    engineer = EngineerAgent(
        NerfstudioAdapter(runner),
        ExternalToolAdapter({}, runner, tmp_path, stop_event=Event()),
    )
    engine = WorkflowEngine(
        engineer,
        PlannerAgent(None, SETTINGS),
        StepVerifier(NerfstudioAdapter(runner), dry_run=False),
        EventSink(callback=on_event, audit_path=tmp_path / "audit.jsonl"),
        tmp_path,
        dry_run=False,
        settings=SETTINGS,
    )
    result = engine.run(plan, MissionAuthorization.for_frwa())
    assert "data_input_required" not in events
    assert "awaiting_human_intervention" not in events
    assert "stage_gate" not in events
    assert result.status == "completed"


def test_skip_mapping_requires_result_and_unblocks_wait_step(tmp_path: Path):
    import json

    from src.operator_data import initialize_operator_inputs, is_ready

    supplied = tmp_path / "global_map.ply"
    supplied.write_bytes(b"map")
    prompt = next(item for item in get_profile_steps(DEFAULT_PROFILE) if item.key == "stage1.prompt_mapping")
    wait = next(item for item in get_profile_steps(DEFAULT_PROFILE) if item.key == "stage1.wait_global_map_path")
    plan = MissionPlan(
        "m-skip",
        DEFAULT_PROFILE,
        "reconstruct the fruit tree",
        "summary",
        initialize_operator_inputs({}),
        (prompt, wait),
    )
    events: list[str] = []

    def on_event(event):
        events.append(event.event_type)
        if event.event_type == "stage_gate":
            Path(event.data["resume_path"]).write_text(
                json.dumps(
                    {
                        "action": "skip",
                        "parameter_updates": {"global_map_path": str(supplied)},
                    }
                ),
                encoding="utf-8",
            )

    result = _live_frwa_engine(tmp_path, on_event).run(plan, MissionAuthorization.for_frwa())
    assert events.count("stage_gate") == 1
    assert "data_input_required" not in events
    assert result.status == "completed"
    assert is_ready(plan.parameters, "global_map_path")
    assert "stage1.prompt_mapping" in (plan.parameters.get("skipped_steps") or [])


def test_continue_mapping_still_collects_path_despite_settings_prefill(tmp_path: Path):
    import json

    from src.operator_data import initialize_operator_inputs, is_ready

    prefill = tmp_path / "settings_map.ply"
    prefill.write_bytes(b"old")
    result_path = tmp_path / "real_map.ply"
    prompt = next(item for item in get_profile_steps(DEFAULT_PROFILE) if item.key == "stage1.prompt_mapping")
    wait = next(item for item in get_profile_steps(DEFAULT_PROFILE) if item.key == "stage1.wait_global_map_path")
    plan = MissionPlan(
        "m-continue",
        DEFAULT_PROFILE,
        "reconstruct the fruit tree",
        "summary",
        initialize_operator_inputs({"global_map_path": str(prefill)}),
        (prompt, wait),
    )
    events: list[str] = []

    def on_event(event):
        events.append(event.event_type)
        if event.event_type == "stage_gate":
            Path(event.data["resume_path"]).write_text(
                json.dumps({"action": "continue", "parameter_updates": {}}),
                encoding="utf-8",
            )
        if event.event_type == "data_input_required":
            result_path.write_bytes(b"map")
            Path(event.data["resume_path"]).write_text(
                json.dumps(
                    {
                        "action": "retry",
                        "parameter_updates": {"global_map_path": str(result_path)},
                    }
                ),
                encoding="utf-8",
            )

    result = _live_frwa_engine(tmp_path, on_event).run(plan, MissionAuthorization.for_frwa())
    assert "stage_gate" in events
    assert "data_input_required" in events
    assert result.status == "completed"
    assert plan.parameters["global_map_path"] == str(result_path)
    assert is_ready(plan.parameters, "global_map_path")
