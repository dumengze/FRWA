"""Focused widgets for the dual-agent mission console."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QTextOption
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.models import MissionPlan, StepContract, StepKind


def set_dynamic_property(widget: QWidget, name: str, value: Any) -> None:
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _step_from_draft(index: int, raw: dict[str, Any]) -> StepContract:
    action = str(raw.get("action") or "pending")
    key = str(raw.get("key") or f"draft-{index + 1}")
    title = str(raw.get("title") or f"Step {index + 1}")
    description = str(raw.get("description") or "Streaming from the Planner.")
    return StepContract(
        key=key,
        title=title,
        description=description,
        kind=StepKind.HANDOFF,
        action=action,
        verification="",
    )


class StatusPill(QLabel):
    VALID_STATES = {"unknown", "checking", "ok", "warn", "error", "running", "frozen"}

    def __init__(self, text: str, state: str = "unknown", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusPill")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setContentsMargins(8, 0, 8, 0)
        self.set_state(state, text)

    def set_state(self, state: str, text: str | None = None) -> None:
        if text is not None:
            self.setText(text)
        normalized = state if state in self.VALID_STATES else "unknown"
        set_dynamic_property(self, "state", normalized)

    def set_value(
        self,
        value: str,
        status: str = "unknown",
        badge: str = "",
        detail: str = "",
    ) -> None:
        self.set_state(status, badge or value)
        if detail:
            self.setToolTip("\n".join(part for part in (value, detail) if part))
        elif value:
            self.setToolTip(value)


class CompactStepRow(QFrame):
    def __init__(self, index: int, step: StepContract, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.step = step
        self.setObjectName("StepRow")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)
        self.number = QLabel(str(index + 1))
        self.number.setObjectName("StepNumber")
        self.number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.number, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.title = QLabel(step.title)
        self.title.setObjectName("StepRowTitle")
        self.title.setWordWrap(True)
        self.title.setMaximumWidth(280)
        text.addWidget(self.title)
        self.detail = QLabel("Pending")
        self.detail.setObjectName("Muted")
        self.detail.setWordWrap(True)
        self.detail.setMaximumWidth(280)
        text.addWidget(self.detail)
        layout.addLayout(text, 1)
        self.pill = StatusPill("Pending", "unknown")
        layout.addWidget(self.pill, 0, Qt.AlignmentFlag.AlignTop)
        self.set_status("pending")

    def set_status(self, status: str, detail: str = "") -> None:
        mapping = {
            "pending": ("Pending", "unknown"),
            "running": ("Running", "running"),
            "passed": ("Done", "ok"),
            "failed": ("Failed", "error"),
            "frozen": ("Frozen", "frozen"),
        }
        label, state = mapping.get(status, ("Pending", "unknown"))
        self._status = status if status in mapping else "pending"
        self.pill.set_state(state, label)
        set_dynamic_property(self, "state", status if status in mapping else "pending")
        set_dynamic_property(self.number, "state", "running" if status == "frozen" else status)
        if detail:
            self.detail.setText(detail)
        elif status == "pending":
            self.detail.setText("Pending")


class StepRail(QScrollArea):
    """Compact live step list driven by engine events."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StepRail")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.container = QWidget()
        self.layout_ = QVBoxLayout(self.container)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(6)
        self.empty = QLabel("Steps appear after the plan is written.")
        self.empty.setObjectName("Muted")
        self.empty.setWordWrap(True)
        self.layout_.addWidget(self.empty)
        self.layout_.addStretch(1)
        self.setWidget(self.container)
        self.rows: dict[str, CompactStepRow] = {}
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(240, 320)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, 0)

    def set_plan(self, plan: MissionPlan) -> None:
        self.set_steps(list(plan.steps))

    def set_steps(self, steps: list[StepContract] | list[dict[str, Any]]) -> None:
        while self.layout_.count():
            item = self.layout_.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.rows.clear()
        if not steps:
            self.empty = QLabel("Steps appear after the plan is written.")
            self.empty.setObjectName("Muted")
            self.empty.setWordWrap(True)
            self.layout_.addWidget(self.empty)
            self.layout_.addStretch(1)
            return
        for index, step in enumerate(steps):
            contract = step if isinstance(step, StepContract) else _step_from_draft(index, step)
            row = CompactStepRow(index, contract)
            self.rows[contract.key] = row
            self.layout_.addWidget(row)
        self.layout_.addStretch(1)

    def set_step_status(self, step_key: str, status: str, detail: str = "") -> None:
        row = self.rows.get(step_key)
        if row is None:
            return
        row.set_status(status, detail)
        self.ensureWidgetVisible(row, 0, 24)

    def clear_stale_active(self, except_key: str = "") -> None:
        """Clear running/frozen markers on other steps so the rail cannot get stuck."""
        for key, row in self.rows.items():
            if key == except_key:
                continue
            current = str(getattr(row, "_status", "") or "")
            if current in {"running", "frozen"}:
                row.set_status("pending", "")

    def apply_record_statuses(self, records: list[Any]) -> None:
        """Reconcile the rail from persisted / finished step records."""
        latest: dict[str, Any] = {}
        for record in records:
            key = str(getattr(record, "step_key", "") or "")
            if key:
                latest[key] = record
        for key, record in latest.items():
            verification = getattr(record, "verification", None)
            passed = bool(getattr(verification, "passed", False))
            explanation = str(getattr(verification, "explanation", "") or getattr(record, "title", "") or "")
            if passed:
                self.set_step_status(key, "passed", explanation or "Done")
            else:
                status = str(getattr(getattr(record, "status", None), "value", "") or "failed")
                if status == "blocked":
                    self.set_step_status(key, "failed", explanation or "Blocked")
                else:
                    self.set_step_status(key, "failed", explanation or "Failed")

    def clear(self) -> None:
        self.rows.clear()
        while self.layout_.count():
            item = self.layout_.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.empty = QLabel("Steps appear after the plan is written.")
        self.empty.setObjectName("Muted")
        self.empty.setWordWrap(True)
        self.layout_.addWidget(self.empty)
        self.layout_.addStretch(1)


class ChatBubble(QFrame):
    def __init__(self, actor: str, kind: str, body: str, time_text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatBubble")
        self.setMaximumWidth(640)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        set_dynamic_property(self, "actor", kind)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
        header = QHBoxLayout()
        badge = QLabel(self._role_badge(kind))
        badge.setObjectName("ChatRoleBadge")
        set_dynamic_property(badge, "role", kind)
        header.addWidget(badge)
        name = QLabel(actor)
        name.setObjectName("ChatActor")
        set_dynamic_property(name, "role", kind)
        header.addWidget(name)
        header.addStretch(1)
        if time_text:
            clock = QLabel(time_text)
            clock.setObjectName("ChatTime")
            header.addWidget(clock)
        layout.addLayout(header)
        self.body_label = QTextEdit()
        self.body_label.setObjectName("ChatBody")
        self.body_label.setReadOnly(True)
        self.body_label.setAcceptRichText(False)
        self.body_label.setFrameShape(QFrame.Shape.NoFrame)
        self.body_label.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body_label.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body_label.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.body_label.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere)
        self.body_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        layout.addWidget(self.body_label)
        self.set_body(body)

    @staticmethod
    def _role_badge(kind: str) -> str:
        return {
            "planner": "PL",
            "engineer": "ENG",
            "operator": "YOU",
            "system": "SYS",
        }.get(kind, "AI")

    def set_body(self, body: str) -> None:
        text = body if body is not None else ""
        if self.body_label.toPlainText() == text:
            return
        self.body_label.setPlainText(text)
        self._adjust_body_height()

    def _adjust_body_height(self) -> None:
        width = max(160, self.body_label.viewport().width() or self.width() - 28)
        document = self.body_label.document()
        document.setTextWidth(width)
        height = int(document.size().height()) + 10
        self.body_label.setFixedHeight(min(max(height, 28), 420))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._adjust_body_height()


class AgentChat(QScrollArea):
    """Conversation between Operator, Planner, and Engineer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AgentChat")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.container = QWidget()
        self.layout_ = QVBoxLayout(self.container)
        self.layout_.setContentsMargins(4, 4, 4, 4)
        self.layout_.setSpacing(14)
        self.layout_.addStretch(1)
        self.setWidget(self.container)
        self._stream_bubble: ChatBubble | None = None
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(420, 360)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, 0)

    def clear(self) -> None:
        self._stream_bubble = None
        while self.layout_.count() > 1:
            item = self.layout_.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def add_message(self, actor: str, body: str, *, time_text: str = "", kind: str | None = None) -> ChatBubble:
        kind = kind or actor
        if kind == "Planner":
            kind = "planner"
        elif kind == "Engineer":
            kind = "engineer"
        elif kind in {"You", "operator"}:
            kind = "operator"
        elif kind in {"Workflow", "system"}:
            kind = "system"
        bubble = ChatBubble(actor, kind, body, time_text)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        if kind == "operator":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble, 7)
        elif kind == "system":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble, 8)
            row_layout.addStretch(1)
        else:
            row_layout.addWidget(bubble, 8)
            row_layout.addStretch(1)
        self.layout_.insertWidget(self.layout_.count() - 1, row)
        QTimer.singleShot(0, self._scroll_to_end)
        return bubble

    def start_stream(self, actor: str, body: str = "", *, kind: str | None = None) -> ChatBubble:
        self._stream_bubble = self.add_message(actor, body or "Planning…", kind=kind)
        return self._stream_bubble

    def set_stream_body(self, body: str) -> None:
        if self._stream_bubble is None:
            self.start_stream("Planner", body, kind="planner")
            return
        self._stream_bubble.set_body(body)
        QTimer.singleShot(0, self._scroll_to_end)

    def finish_stream(self, body: str = "") -> None:
        if body:
            self.set_stream_body(body)
        self._stream_bubble = None

    def _scroll_to_end(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())


class FreezeDialog(QDialog):
    """Modal freeze for operator path handoff or intervention."""

    submitted = pyqtSignal(str, str)  # action, path

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setWindowTitle("Waiting for operator")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        self.title = QLabel("Operator action required")
        self.title.setObjectName("SectionTitle")
        layout.addWidget(self.title)
        self.body = QLabel("")
        self.body.setObjectName("Muted")
        self.body.setWordWrap(True)
        layout.addWidget(self.body)
        path_row = QHBoxLayout()
        self.path = QLineEdit()
        self.path.setPlaceholderText("Result data path")
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse)
        path_row.addWidget(self.path, 1)
        path_row.addWidget(browse)
        layout.addLayout(path_row)
        buttons = QDialogButtonBox()
        self.submit_btn = buttons.addButton("Submit path", QDialogButtonBox.ButtonRole.AcceptRole)
        self.continue_btn = buttons.addButton("Continue", QDialogButtonBox.ButtonRole.ActionRole)
        self.skip_btn = buttons.addButton("Skip and submit path", QDialogButtonBox.ButtonRole.ActionRole)
        self.retry_btn = buttons.addButton("Retry", QDialogButtonBox.ButtonRole.ActionRole)
        self.abort_btn = buttons.addButton("Abort", QDialogButtonBox.ButtonRole.DestructiveRole)
        self.submit_btn.clicked.connect(lambda: self._emit("submit"))
        self.continue_btn.clicked.connect(lambda: self._emit("continue"))
        self.skip_btn.clicked.connect(lambda: self._emit("skip"))
        self.retry_btn.clicked.connect(lambda: self._emit("retry"))
        self.abort_btn.clicked.connect(lambda: self._emit("abort"))
        layout.addWidget(buttons)
        self._mode = "handoff"
        self._require_path_actions = {"submit", "skip"}
        self._path_target = ""

    def configure_handoff(self, title: str, instructions: str, target: str, prefill: str = "") -> None:
        self._mode = "handoff"
        self._path_target = target
        self.setWindowTitle("Waiting for operator path")
        self.title.setText(title)
        hint = self._format_hint(target)
        self.body.setText(instructions + f"\n\nTarget parameter: {target}\nExpected: {hint}")
        self.path.setPlaceholderText(f"Path for {target}")
        self.path.setText(prefill)
        self.submit_btn.setVisible(True)
        self.continue_btn.setVisible(False)
        self.skip_btn.setVisible(False)
        self.retry_btn.setVisible(False)
        self.abort_btn.setVisible(True)
        self.abort_btn.setText("Stop")

    def configure_stage_gate(
        self,
        title: str,
        instructions: str,
        target: str,
        *,
        continue_hint: str,
        skip_hint: str,
        prefill: str = "",
        require_path_on_skip: bool = True,
    ) -> None:
        self._mode = "stage_gate"
        self._path_target = target
        self._require_path_on_skip = require_path_on_skip
        self.setWindowTitle("Step choice required")
        self.title.setText(title)
        body = f"{instructions}\n\n{continue_hint}\n{skip_hint}"
        if require_path_on_skip:
            body += f"\n\nSkip requires an existing `{target}` path so later steps still have data."
            body += f"\nExpected: {self._format_hint(target)}"
        self.body.setText(body)
        self.path.setPlaceholderText(f"Existing {target} if skipping" if require_path_on_skip else "Optional path")
        self.path.setText(prefill)
        self.submit_btn.setVisible(False)
        self.continue_btn.setVisible(True)
        self.skip_btn.setVisible(True)
        self.retry_btn.setVisible(False)
        self.abort_btn.setVisible(True)
        self.abort_btn.setText("Stop")
        self._require_path_actions = {"submit"} | ({"skip"} if require_path_on_skip else set())

    def configure_intervention(self, title: str, explanation: str) -> None:
        self._mode = "intervention"
        self._path_target = ""
        self.setWindowTitle("Human intervention required")
        self.title.setText(title)
        self.body.setText(explanation)
        self.path.setPlaceholderText("Optional corrected path")
        self.submit_btn.setVisible(False)
        self.continue_btn.setVisible(False)
        self.skip_btn.setVisible(False)
        self.retry_btn.setVisible(True)
        self.abort_btn.setVisible(True)
        self.abort_btn.setText("Abort")

    @staticmethod
    def _format_hint(target: str) -> str:
        if target == "global_map_path":
            return "existing .ply or .pcd point-cloud file from robot mapping"
        if target == "nerfstudio_input_path":
            return "folder of UAV PNG frames (e.g. frame_00001.png …)"
        if target == "nerfstudio_output_dir":
            return (
                "COLMAP output dir: transforms.json, images/, images_2|4|8/, colmap/, sparse_pc.ply"
            )
        if target == "nerfstudio_export_config_path":
            return "existing config.yml from training"
        if target == "ply_path":
            return "existing exported .ply file"
        if target == "segmented_ply_path":
            return "existing segmented target-tree .ply file (e.g. tree_segment.ply)"
        return "existing file or directory path"

    def _browse(self) -> None:
        target = getattr(self, "_path_target", "") or ""
        if target == "global_map_path":
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select robot map point cloud",
                "",
                "Point clouds (*.ply *.pcd);;PLY (*.ply);;PCD (*.pcd);;All files (*)",
            )
            if file_path:
                self.path.setText(file_path)
            return
        if target in {"ply_path", "segmented_ply_path"}:
            title = (
                "Select segmented target-tree PLY"
                if target == "segmented_ply_path"
                else "Select PLY point cloud"
            )
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                title,
                "",
                "PLY files (*.ply);;All files (*)",
            )
            if file_path:
                self.path.setText(file_path)
            return
        if target == "nerfstudio_export_config_path":
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select config.yml",
                "",
                "YAML (*.yml *.yaml);;All files (*)",
            )
            if file_path:
                self.path.setText(file_path)
            return
        if target in {"nerfstudio_input_path", "nerfstudio_output_dir"}:
            directory = QFileDialog.getExistingDirectory(self, "Select result directory")
            if directory:
                self.path.setText(directory)
            return
        directory = QFileDialog.getExistingDirectory(self, "Select result directory")
        if directory:
            self.path.setText(directory)
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "Select result file")
        if file_path:
            self.path.setText(file_path)

    def _emit(self, action: str) -> None:
        path = self.path.text().strip()
        if action in getattr(self, "_require_path_actions", {"submit"}) and not path:
            self.path.setFocus()
            return
        if action == "skip" and getattr(self, "_require_path_on_skip", True) and path and not Path(path).expanduser().exists():
            self.path.setFocus()
            return
        if action == "submit" and path and not Path(path).expanduser().exists():
            self.path.setFocus()
            return
        self.submitted.emit(action, path)
        self.accept()
