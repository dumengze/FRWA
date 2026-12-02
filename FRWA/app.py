"""Application entry point with GUI and headless modes."""

from __future__ import annotations

import argparse
from pathlib import Path
from threading import Event

from src.windows_com import configure_process_com, sta_com_apartment

# This must run before any project module that may eventually import PyQt
# or another COM consumer.
configure_process_com()


def _run_application() -> int:
    """Import and run the application only after the main thread entered STA."""
    from src.authorization import MissionAuthorization
    from src.bootstrap import build_engine, make_model
    from src.config import load_settings
    from src.instruction_interpreter import InstructionInterpreter

    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Fruit-tree Reconstruction Workflow Agent (FRWA)"
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--instruction",
        default=(
            "Reconstruct one fruit tree using the fixed four-stage process "
            "and open the Nerfacto viewer URL in the browser."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.headless:
        from src.ui.main_window import run_gui

        return run_gui(project_root)

    settings = load_settings(project_root)
    text_model = make_model(settings.get("models", {}).get("text_llm", {}))
    plan = InstructionInterpreter(text_model, settings).build_plan(args.instruction, {})
    run_dir = (
        project_root
        / str(settings.get("app", {}).get("run_dir", "runs"))
        / plan.mission_id
    )
    stop = Event()
    engine, _, _ = build_engine(
        project_root, run_dir, dry_run=args.dry_run, stop_event=stop
    )
    authorization = (
        MissionAuthorization.dry_run()
        if args.dry_run
        else MissionAuthorization.for_frwa()
    )
    result = engine.run(plan, authorization)
    print(result.status)
    print(result.report_path)
    return 0 if result.status in {"completed", "simulation_only"} else 1


def main() -> int:
    with sta_com_apartment():
        return _run_application()


if __name__ == "__main__":
    raise SystemExit(main())
