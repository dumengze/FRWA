from src.authorization import MissionAuthorization
from src.models import Capability
from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps


def test_frwa_authorization_allows_cli_and_handoff_steps():
    step = next(s for s in get_profile_steps(DEFAULT_PROFILE) if s.key == "nerfstudio.process")
    auth = MissionAuthorization.for_frwa()
    assert auth.verify(step, dry_run=False).passed


def test_handoff_authorization_is_granted_for_frwa_profile():
    step = next(s for s in get_profile_steps(DEFAULT_PROFILE) if s.key == "stage1.wait_global_map_path")
    auth = MissionAuthorization.for_frwa()
    assert auth.verify(step, dry_run=False).passed


def test_missing_capability_is_rejected_by_step_contract():
    step = next(s for s in get_profile_steps(DEFAULT_PROFILE) if s.key == "nerfstudio.process")
    auth = MissionAuthorization(
        granted=frozenset({Capability.FILESYSTEM_WRITE}),
        operator_confirmed=True,
    )
    report = auth.verify(step, dry_run=False)
    assert not report.passed
    assert "command_execution" in report.evidence["missing_capabilities"]
