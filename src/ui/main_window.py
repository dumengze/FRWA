"""Mission console for the Fruit-tree Reconstruction Workflow Agent (FRWA)."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from typing import Any

from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.authorization import MissionAuthorization
from src.bootstrap import build_engine, make_model
from src.config import load_settings, merge_parameters, save_local_settings
from src.instruction_interpreter import InstructionInterpreter, PlanningError
from src.models import MissionPlan, MissionResult, StepRecord
from src.operator_data import validate_result_path
from src.run_store import can_continue, load_resume, passed_step_keys
from src.runtime_checks import dependency_report
from src.ui.ply_viewer import ViewerUrlPanel
from src.ui.theme import APP_QSS
from src.ui.widgets import AgentChat, FreezeDialog, StepRail, pretty_json
from src.windows_com import sta_com_apartment


class PlanWorker(QObject):
    completed = pyqtSignal(object)
    failed = pyqtSignal(object)
    streamed = pyqtSignal(str)
    thinking = pyqtSignal(str)
    workflow_steps = pyqtSignal(object)

    def __init__(self, settings: dict[str, Any], instruction: str, params: dict[str, Any]) -> None:
        super().__init__()
        self.settings = settings
        self.instruction = instruction
        self.params = params

    @pyqtSlot()
    def run(self) -> None:
        try:
            model = make_model(self.settings.get("models", {}).get("text_llm", {}))
            interpreter = InstructionInterpreter(model, self.settings)

            def on_delta(event: dict[str, Any]) -> None:
                kind = str(event.get("kind") or "")
                text = str(event.get("text") or "")
                if kind == "thinking":
                    self.thinking.emit(text)
                elif kind == "plan":
                    self.streamed.emit(text)

            def on_partial(steps: list[dict[str, Any]]) -> None:
                self.workflow_steps.emit(steps)

            plan = interpreter.build_plan(
                self.instruction,
                self.params,
                on_delta=on_delta,
                on_partial_steps=on_partial,
            )
            self.completed.emit(plan)
        except PlanningError as exc:
            self.failed.emit({"message": str(exc), "code": exc.code, "issues": list(exc.issues)})
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(
                {
                    "message": f"{type(exc).__name__}: {exc}",
                    "code": "unexpected_planning_error",
                    "issues": [],
                }
            )


class MissionWorker(QObject):
    runtime_event = pyqtSignal(object)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        project_root: Path,
        run_dir: Path,
        plan: MissionPlan,
        authorization: MissionAuthorization,
        dry_run: bool,
        stop_event: Event,
        *,
        prior_records: list | None = None,
        start_index: int = 0,
    ) -> None:
        super().__init__()
        self.project_root = project_root
        self.run_dir = run_dir
        self.plan = plan
        self.authorization = authorization
        self.dry_run = dry_run
        self.stop_event = stop_event
        self.prior_records = list(prior_records or [])
        self.start_index = int(start_index)

    @pyqtSlot()
    def run(self) -> None:
        try:
            with sta_com_apartment():
                engine, _, _ = build_engine(
                    self.project_root,
                    self.run_dir,
                    dry_run=self.dry_run,
                    event_callback=self.runtime_event.emit,
                    stop_event=self.stop_event,
                )
                self.finished.emit(
                    engine.run(
                        self.plan,
                        self.authorization,
                        prior_records=self.prior_records,
                        start_index=self.start_index,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class DiagnosticsWorker(QObject):
    completed = pyqtSignal(object)

    def __init__(self, text_config: dict[str, Any], deep: bool = False) -> None:
        super().__init__()
        self.text_config = text_config
        self.deep = deep

    @pyqtSlot()
    def run(self) -> None:
        text = make_model(self.text_config)
        result: dict[str, Any] = {
            "environment": dependency_report(),
            "text": text.health(),
            "deep": self.deep,
        }
        if self.deep and result["text"].get("model_installed"):
            try:
                result["text"]["inference"] = text.chat_json(
                    "You are a local model health probe.",
                    "Return a JSON object with ok=true and message='ready'.",
                    schema={
                        "type": "object",
                        "properties": {
                            "ok": {"type": "boolean"},
                            "message": {"type": "string"},
                        },
                        "required": ["ok", "message"],
                        "additionalProperties": False,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                result["text"]["inference_error"] = str(exc)
        self.completed.emit(result)


class MainWindow(QMainWindow):
    def __init__(self, project_root: Path, *, auto_diagnostics: bool = True) -> None:
        super().__init__()
        self.project_root = project_root
        self.settings = load_settings(project_root)
        self.current_plan: MissionPlan | None = None
        self.stop_event = Event()
        self.run_dir: Path | None = None
        self.plan_thread: QThread | None = None
        self.plan_worker: PlanWorker | None = None
        self.mission_thread: QThread | None = None
        self.mission_worker: MissionWorker | None = None
        self.diag_thread: QThread | None = None
        self.diag_worker: DiagnosticsWorker | None = None
        self._handoff_target = "nerfstudio_input_path"
        self._intervention_resume: Path | None = None
        self._gate_resume: Path | None = None
        self._gate_step_key = ""
        self._handoff_step_key = ""
        self._freeze: FreezeDialog | None = None
        self._run_after_plan = False
        self._chat_step_key = ""

        self.setWindowTitle("FRWA")
        self.resize(1480, 920)
        self.setMinimumSize(1100, 700)
        self._build_ui()
        self._load_settings_into_ui()
        self.refresh_history()
        self._refresh_continue_button()
        if auto_diagnostics:
            QTimer.singleShot(250, lambda: self.run_diagnostics(deep=False))

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("AppRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("TopBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(28, 14, 28, 14)
        bar_layout.setSpacing(8)
        brand = QLabel("FRWA")
        brand.setObjectName("BrandMark")
        bar_layout.addWidget(brand)
        bar_layout.addStretch(1)
        self.nav_mission = QPushButton("Mission")
        self.nav_system = QPushButton("System")
        self.nav_history = QPushButton("History")
        for button in (self.nav_mission, self.nav_system, self.nav_history):
            button.setObjectName("ChipButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            bar_layout.addWidget(button)
        outer.addWidget(bar)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_mission_page())
        self.pages.addWidget(self._build_system_page())
        self.pages.addWidget(self._build_history_page())
        outer.addWidget(self.pages, 1)

        self.nav_mission.clicked.connect(lambda: self._show_page(0))
        self.nav_system.clicked.connect(lambda: self._show_page(1))
        self.nav_history.clicked.connect(lambda: self._show_page(2))
        self._show_page(0)

    def _show_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self.nav_mission.setChecked(index == 0)
        self.nav_system.setChecked(index == 1)
        self.nav_history.setChecked(index == 2)

    def _build_mission_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(16)

        hero = QFrame()
        hero.setObjectName("InstructionHero")
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(22, 18, 22, 16)
        hero_layout.setSpacing(12)
        self.instruction = QPlainTextEdit()
        self.instruction.setObjectName("InstructionEditor")
        self.instruction.setPlaceholderText(
            "Describe the fruit-tree reconstruction mission…"
        )
        self.instruction.setFixedHeight(96)
        hero_layout.addWidget(self.instruction)
        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.simulation = QCheckBox("Plan only")
        actions.addWidget(self.simulation)
        actions.addStretch(1)
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Muted")
        actions.addWidget(self.status_label)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("DangerButton")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.clicked.connect(self.stop_mission)
        self.stop_button.setEnabled(False)
        self.continue_button = QPushButton("Continue")
        self.continue_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.continue_button.setToolTip("Resume the last stopped or failed mission from the unfinished step.")
        self.continue_button.clicked.connect(self.continue_mission)
        self.continue_button.setEnabled(False)
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.clicked.connect(self.start_mission)
        actions.addWidget(self.stop_button)
        actions.addWidget(self.continue_button)
        actions.addWidget(self.start_button)
        hero_layout.addLayout(actions)
        layout.addWidget(hero)

        split = QSplitter(Qt.Orientation.Horizontal)

        chat_panel = QFrame()
        chat_panel.setObjectName("Card")
        chat_layout = QVBoxLayout(chat_panel)
        chat_layout.setContentsMargins(16, 16, 16, 16)
        chat_layout.setSpacing(10)
        chat_layout.addWidget(self._section_label("CHAT"))
        self.chat = AgentChat()
        chat_layout.addWidget(self.chat, 1)
        split.addWidget(chat_panel)

        steps_panel = QFrame()
        steps_panel.setObjectName("Card")
        steps_layout = QVBoxLayout(steps_panel)
        steps_layout.setContentsMargins(16, 16, 16, 16)
        steps_layout.addWidget(self._section_label("STEPS"))
        self.step_rail = StepRail()
        steps_layout.addWidget(self.step_rail, 1)
        self.cli_log = QPlainTextEdit()
        self.cli_log.setObjectName("TerminalOutput")
        self.cli_log.setReadOnly(True)
        self.cli_log.setPlaceholderText("CLI output appears here while Nerfstudio runs.")
        self.cli_log.setMaximumHeight(140)
        steps_layout.addWidget(self.cli_log)
        split.addWidget(steps_panel)

        results = QFrame()
        results.setObjectName("ResultsCard")
        results_layout = QVBoxLayout(results)
        results_layout.setContentsMargins(16, 16, 16, 16)
        results_layout.addWidget(self._section_label("RESULTS"))
        self.result_tabs = QTabWidget()
        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setPlaceholderText("The Planner final report appears here after the mission finishes.")
        self.viewer_panel = ViewerUrlPanel()
        self.result_tabs.addTab(self.report_view, "Report")
        self.result_tabs.addTab(self.viewer_panel, "Viewer URL")
        results_layout.addWidget(self.result_tabs, 1)
        split.addWidget(results)

        # Chat | STEPS (center, primary) | Results
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 5)
        split.setStretchFactor(2, 3)
        split.setChildrenCollapsible(False)
        chat_panel.setMinimumWidth(260)
        steps_panel.setMinimumWidth(280)
        results.setMinimumWidth(220)
        split.setSizes([340, 560, 380])
        layout.addWidget(split, 1)
        return page

    @staticmethod
    def _section_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("Eyebrow")
        return label

    def _build_system_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 36, 48, 36)
        title = QLabel("System")
        title.setObjectName("PageTitle")
        layout.addWidget(title)
        hint = QLabel(
            "Nerfstudio workdir = repo root with data/ exports/ outputs/. "
            "Conda env = nerfstudio (not base)."
        )
        hint.setObjectName("Muted")
        layout.addWidget(hint)
        form = QFrame()
        form.setObjectName("Card")
        form_layout = QVBoxLayout(form)
        self.llm_endpoint = QLineEdit()
        self.llm_model = QLineEdit()
        self.nerfstudio_workdir = QLineEdit()
        self.nerfstudio_workdir.setPlaceholderText(r"C:\path\to\nerfstudio")
        self.conda_env = QLineEdit()
        self.conda_env.setPlaceholderText("nerfstudio")
        self.input_path = QLineEdit()
        for label, widget in (
            ("Text LLM endpoint", self.llm_endpoint),
            ("Text LLM model", self.llm_model),
            ("Nerfstudio workdir (repo root)", self.nerfstudio_workdir),
            ("Conda env (sub-env name)", self.conda_env),
            ("Optional capture-path prefill", self.input_path),
        ):
            form_layout.addWidget(QLabel(label))
            form_layout.addWidget(widget)
        row = QHBoxLayout()
        save = QPushButton("Save local settings")
        save.clicked.connect(self.save_settings)
        diag = QPushButton("Run diagnostics")
        diag.clicked.connect(lambda: self.run_diagnostics(deep=True))
        row.addWidget(save)
        row.addWidget(diag)
        row.addStretch(1)
        form_layout.addLayout(row)
        layout.addWidget(form)
        self.diagnostics_output = QPlainTextEdit()
        self.diagnostics_output.setReadOnly(True)
        layout.addWidget(self.diagnostics_output, 1)
        return page

    def _build_history_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 36, 48, 36)
        title = QLabel("History")
        title.setObjectName("PageTitle")
        layout.addWidget(title)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_history)
        layout.addWidget(refresh, 0, Qt.AlignmentFlag.AlignLeft)
        self.history_list = QPlainTextEdit()
        self.history_list.setReadOnly(True)
        self.history_report = QPlainTextEdit()
        self.history_report.setReadOnly(True)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.history_list)
        split.addWidget(self.history_report)
        layout.addWidget(split, 1)
        return page

    def _load_settings_into_ui(self) -> None:
        models = self.settings.get("models", {}).get("text_llm", {})
        nerf = self.settings.get("nerfstudio", {})
        defaults = self.settings.get("workflow", {}).get("defaults", {})
        self.llm_endpoint.setText(str(models.get("endpoint", "")))
        self.llm_model.setText(str(models.get("model", "")))
        self.nerfstudio_workdir.setText(str(nerf.get("workdir", "")))
        self.conda_env.setText(str(nerf.get("conda_env", "")))
        self.input_path.setText(str(defaults.get("nerfstudio_input_path", "")))

    def _current_params(self) -> dict[str, Any]:
        params = merge_parameters(self.settings, {}, {})
        if self.input_path.text().strip():
            params["nerfstudio_input_path"] = self.input_path.text().strip()
        if self.nerfstudio_workdir.text().strip():
            params["nerfstudio_workdir"] = self.nerfstudio_workdir.text().strip()
        if self.conda_env.text().strip():
            params["conda_env"] = self.conda_env.text().strip()
        return params

    def start_mission(self) -> None:
        instruction = self.instruction.toPlainText().strip()
        if not instruction:
            QMessageBox.warning(self, "Instruction required", "Enter a mission instruction first.")
            return
        if self.mission_thread is not None:
            QMessageBox.warning(self, "Mission running", "Stop the current mission before starting a new one.")
            return
        self._run_after_plan = not self.simulation.isChecked()
        self._reset_workspace()
        self.continue_button.setEnabled(False)
        self.chat.add_message("You", instruction, kind="operator")
        self.chat.start_stream(
            "Planner",
            "Restating this instruction as a mission plan.",
            kind="planner",
        )
        self.status_label.setText("Streaming plan...")
        self.start_button.setEnabled(False)
        self.plan_thread = QThread(self)
        self.plan_worker = PlanWorker(self.settings, instruction, self._current_params())
        self.plan_worker.moveToThread(self.plan_thread)
        self.plan_thread.started.connect(self.plan_worker.run)
        self.plan_worker.streamed.connect(self._on_plan_stream)
        self.plan_worker.thinking.connect(self._on_plan_thinking)
        self.plan_worker.workflow_steps.connect(self._on_workflow_steps)
        self.plan_worker.completed.connect(self._on_plan_ready)
        self.plan_worker.failed.connect(self._on_plan_failed)
        self.plan_worker.completed.connect(self.plan_thread.quit)
        self.plan_worker.failed.connect(self.plan_thread.quit)
        self.plan_thread.finished.connect(self._cleanup_plan_thread)
        self.plan_thread.start()

    def _reset_workspace(self) -> None:
        self.chat.clear()
        self.cli_log.clear()
        self.report_view.clear()
        self.viewer_panel.clear()
        self.step_rail.clear()
        self._chat_step_key = ""
        self._close_freeze()
        self.result_tabs.setCurrentIndex(0)

    def _cleanup_plan_thread(self) -> None:
        if self.mission_thread is None:
            self.start_button.setEnabled(True)
        self.plan_worker = None
        self.plan_thread = None

    def _on_plan_stream(self, text: str) -> None:
        if text.strip():
            self.chat.set_stream_body(text)
            self.status_label.setText("Streaming plan...")

    def _on_plan_thinking(self, text: str) -> None:
        # Thinking must not wipe plan text already shown in the stream bubble.
        del text
        self.status_label.setText("Planning…")

    def _on_workflow_steps(self, steps: object) -> None:
        items = list(steps) if isinstance(steps, list) else []
        if items:
            self.status_label.setText("Loading steps...")
            self.step_rail.set_steps(items)

    def _on_plan_ready(self, plan: MissionPlan) -> None:
        self.current_plan = plan
        markdown = str(plan.planning_context.get("plan_markdown") or plan.summary).strip()
        self.chat.finish_stream(markdown)
        self.step_rail.set_plan(plan)
        self.status_label.setText("Plan ready")
        self.chat.add_message(
            "Planner",
            "Attached the fixed steps.",
            kind="planner",
        )
        if self._run_after_plan:
            self._launch_engine(plan)
        else:
            self.start_button.setEnabled(True)
            self.chat.add_message(
                "Planner",
                "Plan-only simulation is on. No handoff, Nerfstudio, or visualization step will run.",
                kind="planner",
            )

    def _on_plan_failed(self, payload: object) -> None:
        data = payload if isinstance(payload, dict) else {"message": str(payload), "issues": []}
        message = str(data.get("message") or "Planning failed.")
        issues = data.get("issues") or []
        detail = message if not issues else message + "\n- " + "\n- ".join(map(str, issues))
        self.chat.finish_stream(detail)
        self.status_label.setText("Planning failed")
        self.start_button.setEnabled(True)
        QMessageBox.warning(self, "Planning failed", detail)

    def _launch_engine(
        self,
        plan: MissionPlan,
        *,
        prior_records: list[StepRecord] | None = None,
        start_index: int = 0,
        reuse_run_dir: Path | None = None,
    ) -> None:
        dry_run = self.simulation.isChecked()
        self.stop_event = Event()
        run_root = self.project_root / str(self.settings.get("app", {}).get("run_dir", "runs"))
        self.run_dir = Path(reuse_run_dir) if reuse_run_dir is not None else (run_root / plan.mission_id)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.start_button.setEnabled(False)
        self.continue_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        resumed = bool(prior_records) or start_index > 0
        self.status_label.setText("Continuing" if resumed else "Running")
        self.chat.add_message(
            "Engineer",
            (
                f"Resuming at step {start_index + 1}/{len(plan.steps)} "
                f"({plan.steps[start_index].title}). Passed steps are kept."
                if resumed and start_index < len(plan.steps)
                else "Starting the approved step sequence."
            ),
            kind="engineer",
        )
        auth = MissionAuthorization.dry_run() if dry_run else MissionAuthorization.for_frwa()
        self.mission_thread = QThread(self)
        self.mission_worker = MissionWorker(
            self.project_root,
            self.run_dir,
            plan,
            auth,
            dry_run,
            self.stop_event,
            prior_records=prior_records,
            start_index=start_index,
        )
        self.mission_worker.moveToThread(self.mission_thread)
        self.mission_thread.started.connect(self.mission_worker.run)
        self.mission_worker.runtime_event.connect(self._on_runtime_event)
        self.mission_worker.finished.connect(self._on_mission_finished)
        self.mission_worker.failed.connect(self._on_mission_failed)
        self.mission_worker.finished.connect(self.mission_thread.quit)
        self.mission_worker.failed.connect(self.mission_thread.quit)
        self.mission_thread.finished.connect(self._cleanup_mission_thread)
        self.mission_thread.start()

    def continue_mission(self) -> None:
        if self.mission_thread is not None:
            QMessageBox.warning(self, "Mission running", "Stop the current mission before continuing.")
            return
        run_dir = self.run_dir
        if not can_continue(run_dir):
            run_dir = self._latest_continuable_run()
        if run_dir is None or not can_continue(run_dir):
            QMessageBox.information(
                self,
                "Nothing to continue",
                "No stopped or unfinished mission was found. Use Start for a new run.",
            )
            self.continue_button.setEnabled(False)
            return
        try:
            plan, records, index = load_resume(run_dir)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot continue", str(exc))
            self.continue_button.setEnabled(False)
            return
        self.run_dir = Path(run_dir)
        self.instruction.setPlainText(plan.instruction)
        self.step_rail.set_plan(plan)
        for key in passed_step_keys(records):
            self.step_rail.set_step_status(key, "passed", "Done (kept from earlier)")
        step = plan.steps[index]
        self.chat.add_message(
            "You",
            f"Continue mission `{plan.mission_id}` from step {index + 1}/{len(plan.steps)}: {step.title}",
            kind="operator",
        )
        self._launch_engine(
            plan,
            prior_records=records,
            start_index=index,
            reuse_run_dir=self.run_dir,
        )

    def _latest_continuable_run(self) -> Path | None:
        run_root = self.project_root / str(self.settings.get("app", {}).get("run_dir", "runs"))
        if not run_root.exists():
            return None
        candidates = sorted(
            (path for path in run_root.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            if can_continue(path):
                return path
        return None

    def _refresh_continue_button(self) -> None:
        enabled = can_continue(self.run_dir) or self._latest_continuable_run() is not None
        self.continue_button.setEnabled(bool(enabled) and self.mission_thread is None)

    def _cleanup_mission_thread(self) -> None:
        self.stop_button.setEnabled(False)
        self.start_button.setEnabled(True)
        self.mission_worker = None
        self.mission_thread = None
        self._refresh_continue_button()

    def stop_mission(self) -> None:
        self.stop_event.set()
        self.status_label.setText("Stopping...")
        self.chat.add_message("You", "Stop requested.", kind="operator")
        self._close_freeze()

    def _on_runtime_event(self, event: object) -> None:
        event_type = getattr(event, "event_type", "event")
        message = getattr(event, "message", str(event))
        step_key = getattr(event, "step_key", "") or ""
        data = getattr(event, "data", {}) or {}
        time_text = getattr(event, "time_text", "")

        if event_type == "command_output":
            self.cli_log.appendPlainText(message.rstrip())
            label = str((data or {}).get("label") or "")
            # Only treat ns-viewer (not ns-train) URLs as the live Results panel link.
            if label == "start_viewer" and (
                "://localhost" in message or "://127.0.0.1" in message or "Viewer running" in message
            ):
                from src.integrations.nerfstudio import NerfstudioAdapter

                url = NerfstudioAdapter.extract_viewer_url(message)
                if url:
                    self._apply_viewer_url(url, open_browser=False)
            # CLI stream means the gate was cleared and the step is actively running.
            active = step_key or self._gate_step_key or self._chat_step_key
            if active:
                detail = {
                    "process_data": "Running COLMAP (can take a long time after feature extraction)…",
                    "train_nerfacto": "Training Nerfacto…",
                    "export_pointcloud": "Exporting point cloud…",
                    "environment": "Checking Nerfstudio environment…",
                    "start_viewer": "Starting ns-viewer…",
                }.get(label, "Running CLI…")
                if "Training Finished" in message or "training finished" in message.lower():
                    detail = "Training finished — closing ns-train viewer so the next step can start…"
                self.step_rail.set_step_status(active, "running", detail)
                self.status_label.setText(detail)
            return

        if event_type == "stage_gate_cleared" and step_key:
            self._close_freeze()
            detail = message or "Executing step…"
            self.step_rail.set_step_status(step_key, "running", detail)
            self.status_label.setText(detail)
            return

        if event_type == "step_started" and step_key:
            self.step_rail.clear_stale_active(except_key=step_key)
            self.step_rail.set_step_status(step_key, "running", message)
            if self._chat_step_key != step_key:
                self._chat_step_key = step_key
                index = data.get("step_index")
                count = data.get("step_count")
                title = str(data.get("title") or message)
                header = f"Step {index}/{count} · {title}" if index and count else title
                self.chat.add_message("System", header, time_text=time_text, kind="system")
                self.status_label.setText(header)
            return
        if event_type == "mission_resumed":
            self.chat.add_message("System", message, time_text=time_text, kind="system")
            self.status_label.setText(message)
            return
        if event_type == "verification" and step_key:
            self.step_rail.set_step_status(
                step_key,
                "passed" if data.get("passed") else "failed",
                message,
            )
        if event_type in {"step_failed", "audit_failed"} and step_key and not data.get("needs_human_input"):
            self.step_rail.set_step_status(step_key, "failed", message)

        if event_type == "tool_proposal":
            preview = data.get("argv_preview") or []
            extra = f"\n\nCommand:\n{' '.join(map(str, preview))}" if preview else ""
            self.chat.add_message("Engineer", f"{message}{extra}", time_text=time_text, kind="engineer")
        elif event_type == "llm_audit":
            stage = str(data.get("stage") or "")
            if data.get("needs_human_input"):
                target = data.get("target_param") or "a data path"
                failure_kind = str(data.get("failure_kind") or "")
                if failure_kind == "quality_insufficient" or "COLMAP matched only" in message:
                    text = message
                    fixes = data.get("suggested_fixes") or []
                    if fixes:
                        text += "\n" + "\n".join(f"- {item}" for item in fixes)
                else:
                    text = f"Need operator data for `{target}` before this step can run. {message}"
            elif data.get("passed"):
                text = "Checks out. Start this step." if stage == "proposal" else "This step passed. The next step may start."
            else:
                label = "Rejected" if stage == "proposal" else "This step failed"
                text = f"{label}. {message}"
            self.chat.add_message("Planner", text, time_text=time_text, kind="planner")
        elif event_type == "action":
            if message.strip():
                self.chat.add_message("Engineer", message, time_text=time_text, kind="engineer")
            ply = str(data.get("ply_path") or "").strip()
            if ply:
                self.viewer_panel.set_reconstruction_ply(ply)
        elif event_type in {"viewer_ready", "viewer_request"}:
            url = str(data.get("viewer_url") or "").strip()
            if url:
                opened = self._apply_viewer_url(
                    url,
                    open_browser=bool(data.get("open_browser") or event_type == "viewer_request"),
                    ply_path=str(data.get("ply_path") or ""),
                )
                note = f"Viewer URL ready in Results panel: {url}"
                if opened:
                    note = f"Opened Nerfstudio viewer in browser: {url}"
                self.chat.add_message("Engineer", note, time_text=time_text, kind="engineer")
        elif event_type == "handoff_prompt":
            return
        elif event_type == "stage_gate":
            target = str(data.get("target_param") or self._handoff_target)
            self._handoff_target = target
            self._gate_step_key = step_key
            self._gate_resume = Path(str(data.get("resume_path") or ""))
            if step_key:
                self.step_rail.set_step_status(step_key, "frozen", "Waiting for Continue or Skip")
            self.status_label.setText("Frozen: stage choice")
            self._open_stage_gate_dialog(target, message, data)
        elif event_type == "stage_gate_invalid":
            target = str(data.get("target_param") or self._handoff_target)
            self.status_label.setText("Skip needs an existing result path")
            self.chat.add_message("Planner", message, time_text=time_text, kind="planner")
            self._open_stage_gate_dialog(target, message, data)
        elif event_type == "handoff_waiting":
            target = str(data.get("target_param") or self._handoff_target)
            self._handoff_target = target
            self._handoff_step_key = step_key or self._handoff_step_key
            if step_key:
                self.step_rail.set_step_status(step_key, "frozen", f"Waiting for {target}")
            self.status_label.setText("Frozen: waiting for path")
            self.chat.add_message(
                "Engineer",
                f"Paused. Submit the result path for `{target}`.",
                time_text=time_text,
                kind="engineer",
            )
            self._open_handoff_dialog(target, message, str(data.get("candidate_path") or ""))
        elif event_type == "data_input_required":
            target = str(data.get("target_param") or self._handoff_target)
            self._handoff_target = target
            self._handoff_step_key = step_key or self._handoff_step_key
            self._intervention_resume = Path(str(data.get("resume_path") or ""))
            kind = str(data.get("kind") or "")
            if step_key:
                detail = "COLMAP quality failed — need better input or Stop" if kind == "quality_insufficient" else f"Need {target}"
                self.step_rail.set_step_status(step_key, "frozen", detail)
            self.status_label.setText(
                "Frozen: COLMAP quality" if kind == "quality_insufficient" else "Frozen: data input"
            )
            # Avoid duplicating the long engine message if chat already got the audit text.
            self.chat.add_message("Planner", message, time_text=time_text, kind="planner")
            self._open_handoff_dialog(target, message, str(data.get("candidate_path") or ""))
        elif event_type == "awaiting_human_intervention":
            self._intervention_resume = Path(str(data.get("resume_path") or ""))
            if step_key:
                self.step_rail.set_step_status(step_key, "frozen", "Waiting for operator")
            fixes = data.get("suggested_fixes") or []
            text = message
            if fixes:
                text += "\nSuggested fixes:\n- " + "\n- ".join(map(str, fixes))
            self.status_label.setText("Frozen: intervention")
            self.chat.add_message("Planner", text, time_text=time_text, kind="planner")
            self._open_intervention_dialog(text)
        elif event_type == "human_intervention_received":
            self._close_freeze()
            self.chat.add_message("You", "Retry after intervention.", time_text=time_text, kind="operator")
        elif event_type == "parameter_update":
            accepted = data.get("accepted") or {}
            visible = {
                key: value
                for key, value in accepted.items()
                if key not in {"confirmed_operator_paths"}
            }
            if visible:
                self.chat.add_message(
                    "Engineer",
                    "Updated parameters: " + ", ".join(f"{k}={v}" for k, v in visible.items()),
                    time_text=time_text,
                    kind="engineer",
                )
            url = str(accepted.get("viewer_url") or "").strip()
            if url:
                self._apply_viewer_url(url, open_browser=False)
        elif event_type == "mission_finished":
            self._close_freeze()

    def _open_handoff_dialog(self, target: str, instructions: str, prefill: str = "") -> None:
        dialog = self._ensure_freeze()
        if target == "global_map_path":
            title = "Stage 1: robot map (.ply / .pcd)"
        elif target == "nerfstudio_input_path":
            title = "Stage 2: UAV PNG folder (many frames)"
        elif target == "segmented_ply_path":
            title = "Segmentation: target-tree PLY"
        else:
            title = f"Operator path: {target}"
        dialog.configure_handoff(title, instructions, target, prefill=prefill)
        if not dialog.isVisible():
            dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _open_stage_gate_dialog(self, target: str, instructions: str, data: dict[str, Any]) -> None:
        dialog = self._ensure_freeze()
        title = str(data.get("step_title") or data.get("title") or "Step choice")
        require_path = bool(data.get("require_path_on_skip", bool(target)))
        dialog.configure_stage_gate(
            title,
            instructions,
            target or "result",
            continue_hint=str(data.get("continue_hint") or "Continue this step now."),
            skip_hint=str(data.get("skip_hint") or "Skip and submit an existing result now."),
            prefill=str(data.get("candidate_path") or ""),
            require_path_on_skip=require_path,
        )
        if not dialog.isVisible():
            dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _open_intervention_dialog(self, explanation: str) -> None:
        dialog = self._ensure_freeze()
        dialog.configure_intervention("Audit retries exhausted", explanation)
        if not dialog.isVisible():
            dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _ensure_freeze(self) -> FreezeDialog:
        if self._freeze is None:
            self._freeze = FreezeDialog(self)
            self._freeze.submitted.connect(self._on_freeze_submitted)
        return self._freeze

    def _close_freeze(self) -> None:
        if self._freeze is not None and self._freeze.isVisible():
            self._freeze.hide()

    def _on_freeze_submitted(self, action: str, path: str) -> None:
        mode = getattr(self._freeze, "_mode", "handoff") if self._freeze else "handoff"
        if action in {"continue", "skip"}:
            self.submit_stage_gate(action, path)
            return
        if action == "submit":
            self.submit_handoff_path(path)
            return
        if action == "abort" and mode in {"handoff", "stage_gate"}:
            self.stop_mission()
            return
        if action in {"retry", "abort"}:
            self.submit_intervention(action, path)

    def submit_stage_gate(self, action: str, path: str = "") -> None:
        if self.run_dir is None:
            QMessageBox.warning(self, "No active mission", "Start a mission before answering a stage gate.")
            return
        path = path.strip()
        target = self._handoff_target or "nerfstudio_input_path"
        if action == "skip":
            require_path = True
            if self._freeze is not None:
                require_path = bool(getattr(self._freeze, "_require_path_on_skip", True))
            if require_path and not path:
                QMessageBox.warning(self, "Path required", "Skipping this step still requires the existing result path.")
                return
            if path:
                ok, reason = validate_result_path(target, path)
                if not ok:
                    QMessageBox.warning(self, "Invalid path", reason)
                    return
        updates = {target: path} if path and target else {}
        if action == "skip" and not path:
            updates = {}
        resume = self._gate_resume
        if resume is None or not str(resume):
            resume = self.run_dir / "handoff" / "step" / "resume.json"
        resume.parent.mkdir(parents=True, exist_ok=True)
        resume.write_text(
            json.dumps(
                {
                    "action": action,
                    "parameter_updates": updates,
                    "reason": "Operator step choice from Mission UI.",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if action == "skip":
            detail = f"Skip this step. `{target}` = {path}" if path else "Skip this step."
            self.chat.add_message("You", detail, kind="operator")
            self.status_label.setText("Skip submitted")
        else:
            self.chat.add_message("You", "Continue this step.", kind="operator")
            # Clear Frozen immediately — COLMAP/train can run for a long time with sparse logs.
            step_key = self._gate_step_key or self._chat_step_key
            if step_key:
                running = (
                    "Running COLMAP (matching/mapping after features can take a long time)…"
                    if step_key == "nerfstudio.process"
                    else "Executing step…"
                )
                self.step_rail.set_step_status(step_key, "running", running)
                self.status_label.setText(running)
            else:
                self.status_label.setText("Continuing step…")
        self._close_freeze()

    def submit_handoff_path(self, path: str = "") -> None:
        if self.run_dir is None:
            QMessageBox.warning(self, "No active mission", "Start a mission before submitting a handoff path.")
            return
        path = path.strip()
        if not path:
            QMessageBox.warning(self, "Path required", "Enter or browse to the result data path.")
            return
        target = self._handoff_target or "nerfstudio_input_path"
        ok, reason = validate_result_path(target, path)
        if not ok:
            QMessageBox.warning(self, "Invalid path", reason)
            return
        handoff_dir = self.run_dir / "handoff" / target
        handoff_dir.mkdir(parents=True, exist_ok=True)
        (handoff_dir / "resume_path.txt").write_text(path, encoding="utf-8")
        (handoff_dir / "resume.json").write_text(
            json.dumps({"parameter_updates": {target: path}}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        resume = self._intervention_resume or (self.run_dir / "intervention" / "resume.json")
        resume.parent.mkdir(parents=True, exist_ok=True)
        resume.write_text(
            json.dumps(
                {
                    "action": "retry",
                    "parameter_updates": {target: path},
                    "reason": "Operator supplied the missing data path.",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self.chat.add_message("You", f"Submitted `{target}` = {path}", kind="operator")
        step_key = self._handoff_step_key or self._chat_step_key
        if step_key:
            self.step_rail.set_step_status(step_key, "running", "Path submitted — continuing…")
        self.status_label.setText("Path submitted — continuing…")
        self._close_freeze()

    def submit_intervention(self, action: str, correction: str = "") -> None:
        if self.run_dir is None:
            QMessageBox.warning(self, "No active mission", "Start a mission before intervening.")
            return
        resume = self._intervention_resume or (self.run_dir / "intervention" / "resume.json")
        resume.parent.mkdir(parents=True, exist_ok=True)
        updates: dict[str, Any] = {}
        correction = correction.strip()
        if correction:
            target = self._handoff_target or "nerfstudio_input_path"
            if correction.lower().endswith(".ply"):
                updates = {"ply_path": correction}
            else:
                updates[target] = correction
        payload = {
            "action": action,
            "parameter_updates": updates,
            "reason": "Operator intervention from Mission UI.",
        }
        resume.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.chat.add_message("You", f"Intervention: {action}", kind="operator")
        self._close_freeze()

    def _apply_viewer_url(self, url: str, *, open_browser: bool = False, ply_path: str = "") -> bool:
        text = str(url or "").strip()
        if not text:
            return False
        self.viewer_panel.set_viewer_url(text)
        if ply_path:
            self.viewer_panel.set_reconstruction_ply(ply_path)
        self.result_tabs.setCurrentWidget(self.viewer_panel)
        self.status_label.setText("Viewer URL ready")
        if open_browser:
            return self.viewer_panel.open_in_browser()
        return False

    def _on_mission_finished(self, result: MissionResult) -> None:
        report_text = (
            Path(result.report_path).read_text(encoding="utf-8", errors="replace")
            if result.report_path and Path(result.report_path).exists()
            else result.summary
        )
        self.report_view.setPlainText(report_text)
        url = result.artifacts.get("viewer_url", "") or ""
        ply = result.artifacts.get("ply_path", "") or ""
        if url:
            self._apply_viewer_url(url, open_browser=False, ply_path=str(ply))
        else:
            if ply:
                self.viewer_panel.set_reconstruction_ply(str(ply))
            self.result_tabs.setCurrentIndex(0)
        self.chat.add_message("Planner", report_text[:2000], kind="planner")
        self.step_rail.apply_record_statuses(list(result.records))
        if result.status == "stopped":
            self.status_label.setText("Stopped — press Continue to resume")
            self.chat.add_message(
                "Engineer",
                "Mission paused. Press Continue to keep passed steps and resume from the unfinished step. "
                "Interrupted COLMAP/train will re-run, or Skip that step if you already have the artifact.",
                kind="engineer",
            )
        elif result.status == "failed" and can_continue(self.run_dir):
            self.status_label.setText("Failed — Continue may retry from the unfinished step")
        else:
            self.status_label.setText(result.status)
        self._close_freeze()
        self._refresh_continue_button()
        self.refresh_history()

    def _on_mission_failed(self, message: str) -> None:
        self.status_label.setText("Failed")
        self.chat.add_message("Planner", message, kind="planner")
        self._close_freeze()
        self._refresh_continue_button()
        QMessageBox.critical(self, "Mission failed", message)

    def save_settings(self) -> None:
        local = {
            "models": {
                "text_llm": {
                    "endpoint": self.llm_endpoint.text().strip(),
                    "model": self.llm_model.text().strip(),
                }
            },
            "nerfstudio": {
                "workdir": self.nerfstudio_workdir.text().strip(),
                "conda_env": self.conda_env.text().strip(),
            },
            "workflow": {
                "defaults": {
                    "nerfstudio_input_path": self.input_path.text().strip(),
                }
            },
        }
        save_local_settings(self.project_root, local)
        self.settings = load_settings(self.project_root)
        QMessageBox.information(self, "Settings saved", "Local settings were written to settings.local.yaml.")

    def run_diagnostics(self, deep: bool = False) -> None:
        self.diagnostics_output.setPlainText("Running diagnostics...")
        self.diag_thread = QThread(self)
        worker = DiagnosticsWorker(self.settings.get("models", {}).get("text_llm", {}), deep=deep)
        self.diag_worker = worker
        worker.moveToThread(self.diag_thread)
        self.diag_thread.started.connect(worker.run)
        worker.completed.connect(lambda payload: self.diagnostics_output.setPlainText(pretty_json(payload)))
        worker.completed.connect(self.diag_thread.quit)
        self.diag_thread.finished.connect(lambda: setattr(self, "diag_worker", None))
        self.diag_thread.start()

    def refresh_history(self) -> None:
        run_root = self.project_root / str(self.settings.get("app", {}).get("run_dir", "runs"))
        if not run_root.exists():
            self.history_list.setPlainText("No mission runs are available.")
            self.history_report.clear()
            return
        lines: list[str] = []
        latest_report = ""
        for path in sorted(run_root.iterdir(), reverse=True):
            if not path.is_dir():
                continue
            report = path / "report.md"
            plan = path / "plan.json"
            lines.append(f"{path.name}")
            if plan.exists():
                try:
                    payload = json.loads(plan.read_text(encoding="utf-8"))
                    lines.append(
                        f"  profile={payload.get('profile')} status_file={report.name if report.exists() else 'missing'}"
                    )
                except json.JSONDecodeError:
                    lines.append("  (invalid plan.json)")
            if report.exists() and not latest_report:
                latest_report = report.read_text(encoding="utf-8", errors="replace")
        self.history_list.setPlainText("\n".join(lines) if lines else "No mission runs are available.")
        self.history_report.setPlainText(latest_report or "No report.md available.")


def run_gui(project_root: Path) -> int:
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(APP_QSS)
    window = MainWindow(project_root)
    window.show()
    return app.exec()
