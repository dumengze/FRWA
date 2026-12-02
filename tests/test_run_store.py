"""Resume-after-stop helpers and engine continue behavior."""

from dataclasses import replace
from pathlib import Path
from threading import Event

from src.authorization import MissionAuthorization
from src.agents.planner import PlannerAgent
from src.agents.engineer import EngineerAgent
from src.agents.step_verifier import StepVerifier
from src.engine import WorkflowEngine
from src.events import EventSink
from src.integrations.command import CommandRunner
from src.integrations.external_tools import ExternalToolAdapter
from src.integrations.nerfstudio import NerfstudioAdapter
from src.models import (
    ExecutionReceipt,
    FailureKind,
    MissionPlan,
    StepRecord,
    StepStatus,
    VerificationReport,
)
from src.operator_data import confirm_updates, initialize_operator_inputs
from src.run_store import can_continue, load_plan, load_records, load_resume, resume_index, write_run_state
from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps
from tests.test_engine import SETTINGS


def _write_mini_plan(run_dir: Path, *, params: dict | None = None) -> MissionPlan:
    steps = get_profile_steps(DEFAULT_PROFILE)[:3]
    plan = MissionPlan(
        "resume-demo",
        DEFAULT_PROFILE,
        "reconstruct the fruit tree",
        "summary",
        initialize_operator_inputs(params or {}),
        steps,
    )
    engine = WorkflowEngine(
        EngineerAgent(
            NerfstudioAdapter(CommandRunner(run_dir, dry_run=True)),
            ExternalToolAdapter({}, CommandRunner(run_dir, dry_run=True), run_dir, stop_event=Event()),
        ),
        PlannerAgent(None, SETTINGS),
        StepVerifier(NerfstudioAdapter(CommandRunner(run_dir, dry_run=True)), dry_run=True),
        EventSink(callback=lambda _e: None, audit_path=run_dir / "audit.jsonl"),
        run_dir,
        dry_run=True,
        settings=SETTINGS,
    )
    engine._write_plan(plan)
    return plan


def test_resume_index_skips_passed_steps(tmp_path: Path):
    plan = _write_mini_plan(tmp_path)
    records = [
        StepRecord(
            plan.steps[0].key,
            plan.steps[0].title,
            StepStatus.PASSED,
            1,
            ExecutionReceipt(True, True, "ok"),
            VerificationReport(True, FailureKind.NONE, "ok"),
        )
    ]
    assert resume_index(plan, records) == 1


def test_load_resume_roundtrip(tmp_path: Path):
    plan = _write_mini_plan(tmp_path, params={"conda_env": "nerfstudio"})
    record = StepRecord(
        plan.steps[0].key,
        plan.steps[0].title,
        StepStatus.PASSED,
        1,
        ExecutionReceipt(True, True, "ok", {"pose_count": 42}),
        VerificationReport(True, FailureKind.NONE, "ok", {"pose_count": 42}),
    )
    (tmp_path / "records.jsonl").write_text(
        __import__("json").dumps(record.to_dict()) + "\n",
        encoding="utf-8",
    )
    write_run_state(tmp_path, status="stopped", resume_at=1, step_key=plan.steps[1].key)
    loaded_plan, records, index = load_resume(tmp_path)
    assert loaded_plan.mission_id == plan.mission_id
    assert len(records) == 1
    assert records[0].verification.passed
    assert index == 1
    assert can_continue(tmp_path)


def test_engine_resume_skips_prior_passed(tmp_path: Path):
    catalog = get_profile_steps(DEFAULT_PROFILE)
    wait_step = next(s for s in catalog if s.key == "stage1.wait_global_map_path")
    wait_step = replace(wait_step, depends_on=())
    map_path = tmp_path / "map.ply"
    map_path.write_bytes(b"ply")
    params = initialize_operator_inputs({})
    params.update(confirm_updates(params, "global_map_path", str(map_path)))
    prior = StepRecord(
        "already.done",
        "Already done",
        StepStatus.PASSED,
        1,
        ExecutionReceipt(True, False, "prior"),
        VerificationReport(True, FailureKind.NONE, "prior"),
    )
    plan = MissionPlan("m-resume", DEFAULT_PROFILE, "x", "y", params, (wait_step,))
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
    result = engine.run(plan, MissionAuthorization.for_frwa(), prior_records=[prior], start_index=0)
    assert result.status == "completed"
    assert "mission_resumed" in events
    assert any(r.step_key == wait_step.key and r.verification.passed for r in result.records)
    assert any(r.step_key == "already.done" for r in result.records)


def test_load_plan_reads_written_plan(tmp_path: Path):
    plan = _write_mini_plan(tmp_path)
    loaded = load_plan(tmp_path)
    assert loaded.mission_id == plan.mission_id
    assert [s.key for s in loaded.steps] == [s.key for s in plan.steps]
    assert load_records(tmp_path) == []
