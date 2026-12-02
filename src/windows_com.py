"""Windows COM apartment setup for the Qt GUI thread.

Qt's GUI thread uses a single-threaded apartment (STA). Declaring
``sys.coinit_flags`` before importing PyQt keeps the apartment choice explicit.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Iterator

COINIT_APARTMENTTHREADED = 2


class ComApartmentError(RuntimeError):
    """Raised when the current thread cannot enter the required STA apartment."""


def configure_process_com() -> None:
    """Declare STA before importing PyQt on Windows."""
    if sys.platform != "win32":
        return
    existing = getattr(sys, "coinit_flags", None)
    if existing not in (None, COINIT_APARTMENTTHREADED):
        raise ComApartmentError(
            "The process requested an incompatible COM apartment before startup: "
            f"sys.coinit_flags={existing!r}; the Qt runtime requires STA (2)."
        )
    sys.coinit_flags = COINIT_APARTMENTTHREADED


@contextmanager
def sta_com_apartment() -> Iterator[None]:
    """Initialize COM as STA for the current thread and balance uninitialization."""
    if sys.platform != "win32":
        yield
        return

    configure_process_com()
    try:
        import pythoncom  # type: ignore
    except ImportError as exc:  # pragma: no cover - Windows dependency state
        raise ComApartmentError(
            "pywin32/pythoncom is unavailable; install the Windows dependencies "
            "(see requirements.txt)."
        ) from exc

    try:
        pythoncom.CoInitializeEx(COINIT_APARTMENTTHREADED)
    except Exception as exc:  # pragma: no cover - Windows COM state
        raise ComApartmentError(
            "The current thread cannot initialize the STA COM apartment. "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        yield
    finally:
        pythoncom.CoUninitialize()
