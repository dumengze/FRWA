"""Minimal light visual system, inspired by Grok: white canvas, hairline chrome, black accent."""

from __future__ import annotations

APP_QSS = r"""
* {
    font-family: "Segoe UI Variable Display", "Segoe UI Variable", "Segoe UI", "Inter", sans-serif;
    font-size: 14px;
}
QMainWindow, QWidget#AppRoot {
    background-color: #FAFAF8;
    color: #111111;
}
QFrame#TopBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #EDEDE8;
}
QLabel#BrandMark {
    color: #111111;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.4px;
    padding: 0;
    background-color: transparent;
}
QLabel#NavCaption {
    color: #8A8A84;
    font-size: 11px;
    font-weight: 500;
    padding: 0;
}
QFrame#Card, QFrame#StepCard, QFrame#MetricCard, QGroupBox, QFrame#ResultsCard {
    background-color: #FFFFFF;
    border: 1px solid #EDEDE8;
    border-radius: 16px;
}
QFrame#ComposerCard, QFrame#InstructionHero {
    background-color: #FFFFFF;
    border: 1px solid #E8E8E2;
    border-radius: 22px;
}
QFrame#RunDock, QFrame#InsetPanel {
    background-color: #FFFFFF;
    border: 1px solid #EDEDE8;
    border-radius: 16px;
}
QFrame#StepCard[state="running"], QFrame#StepRow[state="running"], QFrame#StepRow[state="frozen"] {
    background-color: #F6F6F3;
    border-color: #D8D8D2;
}
QFrame#StepCard[state="passed"], QFrame#StepRow[state="passed"] {
    background-color: #FFFFFF;
    border-color: #EDEDE8;
}
QFrame#StepCard[state="failed"], QFrame#StepRow[state="failed"] {
    background-color: #FFF8F8;
    border-color: #E8D4D4;
}
QFrame#StepCard[state="rewind"] {
    background-color: #FFFBF4;
    border-color: #E8DFD0;
}
QFrame#StepRow {
    background-color: #FFFFFF;
    border: 1px solid #EFEFEA;
    border-radius: 12px;
}
QLabel#StepRowTitle {
    font-weight: 600;
    color: #171717;
    font-size: 13px;
}
QFrame#ChatBubble {
    border-radius: 16px;
    border: 1px solid transparent;
    background-color: transparent;
}
QFrame#ChatBubble[actor="operator"] {
    background-color: #F1F1ED;
    border: 1px solid #E4E4DE;
}
QFrame#ChatBubble[actor="planner"] {
    background-color: #EEF3FA;
    border: 1px solid #D5E0EF;
}
QFrame#ChatBubble[actor="engineer"] {
    background-color: #F1F6EF;
    border: 1px solid #D6E3D2;
}
QFrame#ChatBubble[actor="system"] {
    background-color: #F7F7F4;
    border: 1px dashed #DDDDD6;
}
QLabel#ChatRoleBadge {
    font-weight: 700;
    font-size: 10px;
    letter-spacing: 0.6px;
    padding: 2px 6px;
    border-radius: 8px;
    background-color: #ECECE7;
    color: #5A5A54;
}
QLabel#ChatRoleBadge[role="planner"] {
    background-color: #D9E6F7;
    color: #2F5D9F;
}
QLabel#ChatRoleBadge[role="engineer"] {
    background-color: #DCEAD8;
    color: #2F6B3C;
}
QLabel#ChatRoleBadge[role="operator"] {
    background-color: #E6E6E0;
    color: #44443E;
}
QLabel#ChatRoleBadge[role="system"] {
    background-color: #ECECE7;
    color: #6A6A64;
}
QLabel#ChatActor {
    font-weight: 600;
    color: #6F6F69;
    font-size: 11px;
    letter-spacing: 0.2px;
}
QLabel#ChatActor[role="planner"] {
    color: #2F5D9F;
}
QLabel#ChatActor[role="engineer"] {
    color: #2F6B3C;
}
QLabel#ChatActor[role="operator"] {
    color: #44443E;
}
QLabel#ChatActor[role="system"] {
    color: #6A6A64;
}
QLabel#ChatTime {
    color: #B0B0A8;
    font-size: 11px;
}
QLabel#ChatBody,
QTextEdit#ChatBody {
    color: #1A1A1A;
    font-size: 14.5px;
    line-height: 1.45;
    background-color: transparent;
    border: none;
    padding: 0;
}
QFrame#ViewerHost {
    background-color: transparent;
    border: none;
}
QPlainTextEdit#InstructionEditor {
    font-size: 16px;
    padding: 16px 18px;
    min-height: 72px;
    background-color: #F6F6F3;
    border: 1px solid transparent;
    border-radius: 16px;
    color: #111111;
}
QPlainTextEdit#InstructionEditor:focus {
    background-color: #FFFFFF;
    border: 1px solid #111111;
}
QGroupBox {
    margin-top: 14px;
    padding-top: 14px;
    font-weight: 600;
    color: #111111;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
}
QLabel#AppTitle {
    font-size: 15px;
    font-weight: 600;
    color: #111111;
    letter-spacing: -0.2px;
}
QLabel#PageTitle {
    font-size: 28px;
    font-weight: 600;
    color: #111111;
    letter-spacing: -0.8px;
}
QLabel#SectionTitle {
    font-size: 12px;
    font-weight: 600;
    color: #8A8A84;
    letter-spacing: 0.8px;
}
QLabel#Eyebrow {
    color: #8A8A84;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.4px;
}
QLabel#Muted {
    color: #8A8A84;
}
QLabel#Mono {
    font-family: "Cascadia Mono", "Consolas", monospace;
    color: #4A4A46;
}
QLabel#MetricValue {
    font-size: 21px;
    font-weight: 600;
    color: #111111;
}
QLabel#MetricLabel, QLabel#MetricDetail {
    color: #8A8A84;
    font-size: 11px;
}
QLabel#StatusPill {
    min-height: 22px;
    padding: 1px 9px;
    border-radius: 11px;
    font-weight: 500;
    font-size: 11px;
    border: none;
}
QLabel#StatusPill[state="unknown"] {
    background-color: #F1F1ED;
    color: #6F6F69;
}
QLabel#StatusPill[state="checking"], QLabel#StatusPill[state="running"] {
    background-color: #111111;
    color: #FFFFFF;
}
QLabel#StatusPill[state="ok"] {
    background-color: #EEF6EF;
    color: #1F6B3A;
}
QLabel#StatusPill[state="warn"], QLabel#StatusPill[state="frozen"] {
    background-color: #F7F1E6;
    color: #7A5A18;
}
QLabel#StatusPill[state="error"] {
    background-color: #F8EEEE;
    color: #8A2E2E;
}
QLabel#AgentDot {
    font-size: 14px;
    color: #C8C8C2;
}
QLabel#AgentDot[state="running"] { color: #111111; }
QLabel#AgentDot[state="ok"] { color: #2F7A48; }
QLabel#AgentDot[state="error"] { color: #B42318; }
QLabel#StepNumber {
    min-width: 26px;
    min-height: 26px;
    max-width: 26px;
    max-height: 26px;
    border-radius: 13px;
    font-weight: 600;
    font-size: 12px;
    background-color: #F1F1ED;
    color: #6F6F69;
    border: none;
}
QLabel#StepNumber[state="running"] {
    background-color: #111111;
    color: #FFFFFF;
}
QLabel#StepNumber[state="passed"] {
    background-color: #EEF6EF;
    color: #1F6B3A;
}
QLabel#StepNumber[state="failed"] {
    background-color: #F8EEEE;
    color: #8A2E2E;
}
QLabel#StepNumber[state="rewind"] {
    background-color: #F7F1E6;
    color: #7A5A18;
}
QPushButton {
    min-height: 36px;
    padding: 0 16px;
    border-radius: 18px;
    border: 1px solid #E5E5DF;
    background-color: #FFFFFF;
    color: #111111;
    font-weight: 550;
}
QPushButton:hover {
    background-color: #F6F6F3;
    border-color: #D8D8D2;
}
QPushButton:pressed { background-color: #EFEFEA; }
QPushButton:disabled {
    color: #B0B0A8;
    background-color: #F6F6F3;
    border-color: #EDEDE8;
}
QPushButton#PrimaryButton {
    background-color: #111111;
    border: 1px solid #111111;
    color: #FFFFFF;
    min-width: 92px;
}
QPushButton#PrimaryButton:hover { background-color: #2A2A2A; border-color: #2A2A2A; }
QPushButton#PrimaryButton:disabled {
    background-color: #D8D8D2;
    border-color: #D8D8D2;
    color: #FFFFFF;
}
QPushButton#DangerButton {
    background-color: transparent;
    border: 1px solid #E5E5DF;
    color: #8A2E2E;
}
QPushButton#DangerButton:hover { background-color: #F8EEEE; border-color: #E8D4D4; }
QPushButton#NavButton, QPushButton#ChipButton {
    text-align: center;
    min-height: 32px;
    padding: 0 14px;
    border: none;
    border-radius: 16px;
    background-color: transparent;
    color: #6F6F69;
    font-weight: 500;
}
QPushButton#NavButton:hover, QPushButton#ChipButton:hover {
    background-color: #F1F1ED;
    color: #111111;
}
QPushButton#NavButton:checked, QPushButton#ChipButton:checked {
    background-color: #111111;
    color: #FFFFFF;
}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #F6F6F3;
    color: #111111;
    border: 1px solid transparent;
    border-radius: 12px;
    padding: 9px 12px;
    selection-background-color: #111111;
    selection-color: #FFFFFF;
}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    background-color: #FFFFFF;
    border: 1px solid #111111;
}
QPlainTextEdit#CommandEditor {
    font-size: 15px;
    padding: 14px;
}
QPlainTextEdit#TerminalOutput {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
    background-color: #F6F6F3;
    color: #3A3A36;
    border: none;
    border-radius: 12px;
}
QCheckBox {
    color: #6F6F69;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #C8C8C2;
    background-color: #FFFFFF;
}
QCheckBox::indicator:checked {
    background-color: #111111;
    border-color: #111111;
}
QScrollArea, QAbstractScrollArea {
    border: none;
    background-color: transparent;
}
QScrollArea#Timeline, QWidget#TimelineViewport, QWidget#TimelineContent {
    background-color: transparent;
    border: none;
}
QScrollBar:vertical {
    background-color: transparent;
    width: 8px;
    margin: 4px 2px;
}
QScrollBar::handle:vertical {
    background-color: #D8D8D2;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover { background-color: #C2C2BA; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QListWidget, QTreeWidget, QTableWidget {
    background-color: #FFFFFF;
    alternate-background-color: #FAFAF8;
    color: #111111;
    border: 1px solid #EDEDE8;
    border-radius: 12px;
    outline: none;
}
QListWidget::item, QTreeWidget::item, QTableWidget::item {
    padding: 9px;
    border-radius: 8px;
}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {
    background-color: #F1F1ED;
    color: #111111;
}
QHeaderView::section {
    background-color: #FFFFFF;
    color: #8A8A84;
    border: none;
    border-bottom: 1px solid #EDEDE8;
    padding: 8px;
    font-weight: 600;
}
QTabWidget::pane {
    border: none;
    background-color: transparent;
    top: 0;
}
QTabBar::tab {
    background-color: transparent;
    color: #8A8A84;
    padding: 8px 14px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}
QTabBar::tab:selected {
    color: #111111;
    border-bottom: 2px solid #111111;
    background-color: transparent;
}
QSplitter::handle { background-color: transparent; }
QProgressBar {
    background-color: #F1F1ED;
    border: none;
    border-radius: 6px;
    text-align: center;
    color: #6F6F69;
    min-height: 10px;
}
QProgressBar::chunk {
    background-color: #111111;
    border-radius: 6px;
}
QStatusBar {
    background-color: #FFFFFF;
    color: #8A8A84;
    border-top: 1px solid #EDEDE8;
}
QToolTip {
    background-color: #111111;
    color: #FFFFFF;
    border: none;
    padding: 6px 8px;
    border-radius: 6px;
}
QDialog {
    background-color: #FFFFFF;
    color: #111111;
}
"""

DARK_QSS = APP_QSS
LIGHT_QSS = APP_QSS
