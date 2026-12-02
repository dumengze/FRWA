"""Nerfstudio viewer URL panel for the mission console.

Training prints a local viewer URL. That URL is shown here so the operator can
open it in a browser. This panel does not embed a local PLY renderer; the
exported ``point_cloud.ply`` (and optional segmented tree PLY) remain file
artifacts, while interactive visualization uses the Viewer URL.
"""

from __future__ import annotations

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget


class ViewerUrlPanel(QWidget):
    """Show the Nerfacto viewer URL and open it in the system browser."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.status = QLabel(
            "Waiting for a live Nerfstudio viewer. "
            "After export, the agent starts ns-viewer from config.yml (training's URL dies when training exits)."
        )
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        url_label = QLabel("Viewer URL")
        url_label.setObjectName("Eyebrow")
        layout.addWidget(url_label)
        row = QHBoxLayout()
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("http://127.0.0.1:7007/")
        self.url_edit.setReadOnly(True)
        self.open_btn = QPushButton("Open in browser")
        self.open_btn.clicked.connect(self.open_in_browser)
        self.open_btn.setEnabled(False)
        row.addWidget(self.url_edit, 1)
        row.addWidget(self.open_btn)
        layout.addLayout(row)

        ply_label = QLabel("Reconstruction PLY")
        ply_label.setObjectName("Eyebrow")
        layout.addWidget(ply_label)
        self.ply_edit = QLineEdit()
        self.ply_edit.setPlaceholderText("point_cloud.ply path (export / segmentation artifact)")
        self.ply_edit.setReadOnly(True)
        layout.addWidget(self.ply_edit)

        layout.addStretch(1)
        self._current_url = ""

    def clear(self) -> None:
        self._current_url = ""
        self.url_edit.clear()
        self.ply_edit.clear()
        self.open_btn.setEnabled(False)
        self.status.setText(
            "Waiting for a live Nerfstudio viewer. "
            "After export, the agent starts ns-viewer from config.yml (training's URL dies when training exits)."
        )

    def set_viewer_url(self, url: str) -> None:
        text = str(url or "").strip()
        self._current_url = text
        self.url_edit.setText(text)
        self.open_btn.setEnabled(bool(text))
        if text:
            self.status.setText(
                "Live viewer URL is ready. Click Open in browser. "
                "If the page refuses the connection, the ns-viewer process is not running — re-run the visualize step or Start again from Continue."
            )
        else:
            self.status.setText("No viewer URL is available yet.")

    def set_reconstruction_ply(self, path: str) -> None:
        text = str(path or "").strip()
        self.ply_edit.setText(text)

    def open_in_browser(self) -> bool:
        url = self.url_edit.text().strip() or self._current_url
        if not url:
            self.status.setText("No viewer URL is available to open.")
            return False
        opened = QDesktopServices.openUrl(QUrl(url))
        if opened:
            self.status.setText(f"Opened viewer URL in browser: {url}")
        else:
            self.status.setText(f"Could not open viewer URL: {url}")
        return bool(opened)

    def _open_browser(self) -> None:
        self.open_in_browser()
