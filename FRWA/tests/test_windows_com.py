from __future__ import annotations

import sys
import types

import pytest

from src.windows_com import ComApartmentError, configure_process_com, sta_com_apartment


def test_configure_process_com_declares_sta_before_windows_imports(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(sys, "coinit_flags", raising=False)

    configure_process_com()

    assert sys.coinit_flags == 2


def test_configure_process_com_rejects_incompatible_preinitialized_mode(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "coinit_flags", 0, raising=False)

    with pytest.raises(ComApartmentError, match="incompatible COM apartment"):
        configure_process_com()


def test_worker_sta_context_balances_com_lifetime(monkeypatch):
    calls = []
    fake_pythoncom = types.SimpleNamespace(
        CoInitializeEx=lambda mode: calls.append(("init", mode)),
        CoUninitialize=lambda: calls.append(("uninit", None)),
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(sys, "coinit_flags", raising=False)
    monkeypatch.setitem(sys.modules, "pythoncom", fake_pythoncom)

    with sta_com_apartment():
        calls.append(("body", None))

    assert calls == [("init", 2), ("body", None), ("uninit", None)]


def test_com_configuration_precedes_qt_and_runtime_imports():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    app_source = (root / "app.py").read_text(encoding="utf-8")
    ui_source = (root / "src" / "ui" / "main_window.py").read_text(encoding="utf-8")

    assert app_source.index("configure_process_com()") < app_source.index("def _run_application")
    assert "with sta_com_apartment():" in app_source
    assert app_source.index("with sta_com_apartment():") < app_source.index("return _run_application()")
    assert "from PyQt6" in ui_source
    assert "sta_com_apartment" in ui_source
