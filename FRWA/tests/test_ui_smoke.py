from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PyQt6 = pytest.importorskip("PyQt6")
from PyQt6.QtCore import QtMsgType, qInstallMessageHandler
from PyQt6.QtWidgets import QApplication

from src.ui.main_window import MainWindow
from src.ui.theme import APP_QSS
from src.ui.widgets import StatusPill


_APP: QApplication | None = None


def _app() -> QApplication:
    global _APP
    _APP = QApplication.instance() or QApplication([])
    _APP.setStyle("Fusion")
    _APP.setStyleSheet(APP_QSS)
    return _APP


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "config").mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"
    shutil.copy2(source, root / "config" / "settings.yaml")
    return root


def test_status_pill_uses_semantic_property_without_local_qss() -> None:
    app = _app()
    pill = StatusPill("ready", "ok")
    app.processEvents()
    assert pill.property("state") == "ok"
    assert pill.styleSheet() == ""
    pill.set_state("error", "failed")
    app.processEvents()
    assert pill.property("state") == "error"
    assert pill.text() == "failed"
    pill.set_value("Building contract", "checking", "…")
    app.processEvents()
    assert pill.property("state") == "checking"
    assert pill.text() == "…"


def test_main_window_constructs_without_qt_parser_or_signal_warnings(tmp_path: Path) -> None:
    messages: list[str] = []

    def handler(msg_type: QtMsgType, context, message: str) -> None:  # type: ignore[no-untyped-def]
        if msg_type in {QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg}:
            messages.append(message)

    previous = qInstallMessageHandler(handler)
    try:
        app = _app()
        window = MainWindow(_project(tmp_path), auto_diagnostics=False)
        window.show()
        app.processEvents()
        assert window.pages.count() == 3
        assert "No mission runs" in window.history_list.toPlainText() or window.history_list.toPlainText() == ""
        window.close()
        app.processEvents()
    finally:
        qInstallMessageHandler(previous)

    assert not [m for m in messages if "parse stylesheet" in m.lower()]
    assert not [m for m in messages if "incompatible sender/receiver" in m.lower()]


def test_history_selection_loads_report_through_row_signal(tmp_path: Path) -> None:
    app = _app()
    root = _project(tmp_path)
    run_dir = root / "runs" / "mission-001"
    run_dir.mkdir(parents=True)
    (run_dir / "report.md").write_text("# Mission\n- Status: completed\n", encoding="utf-8")
    (run_dir / "result.ply").write_text("ply\n", encoding="utf-8")

    window = MainWindow(root, auto_diagnostics=False)
    window.refresh_history()
    app.processEvents()

    assert "mission-001" in window.history_list.toPlainText()
    assert "completed" in window.history_report.toPlainText()
    window.close()
