"""
界面主题与设计系统（PyQt6）
============================

配色与质感参考 GomokuAI（https://github.com/iamlinxuhan/GomokuAI）的深色主题：
  * 冷调深灰蓝界面底色 + 冷青强调色（#45c8e0）
  * 棋盘是全局唯一的暖色焦点（木纹 + 立体棋子）
  * 12px 圆角卡片、1px 描边、渐变按钮、细滚动条

本模块只负责样式表 / 调色板 / 字体，不依赖 torch 等训练依赖，
可以被主窗口与训练面板共用。
"""

from __future__ import annotations

# ==================== 调色板 ====================
PALETTE = {
    "BG": "#12141a",
    "BG_HI": "#171a22",
    "SURFACE": "#1a1d25",
    "SURFACE_HI": "#1f232d",
    "SURFACE_2": "#232833",
    "BORDER": "#3c4354",
    "TRACK": "#3c4354",
    "TEXT": "#e9ecf2",
    "TEXT_DIM": "#9aa4b5",
    "TEXT_FAINT": "#8a94a6",
    "ACCENT": "#45c8e0",
    "ACCENT_HI": "#6ad6ea",
    "ACCENT_LO": "#2ba4bd",
    "ON_ACCENT": "#12141a",
    "SUCCESS": "#7fd18a",
    "DANGER": "#e8747c",
    "INFO": "#a78bfa",
    "GHOST_HOVER": "#2b3140",
    "GHOST_PRESS": "#20252f",
}

# 棋盘（暖色焦点，与 GomokuAI 设计系统一致）
WOOD_DARK = "#cf8f42"
WOOD = "#da9d4f"
WOOD_LITE = "#e5ab5c"
WOOD_EDGE = "#8a6634"
GRID_COLOR = "#5f3d15"
STAR_COLOR = "#4f2f0c"
COORD_COLOR = "#41250a"

FONT_UI = '"Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans", sans-serif'
FONT_MONO = '"Cascadia Mono", "Consolas", "JetBrains Mono", "DejaVu Sans Mono", monospace'


def app_stylesheet() -> str:
    """返回全应用 QSS（深色主题）。"""
    p = PALETTE
    return f"""
/* ================= 全局基础 ================= */
QWidget {{
    color: {p['TEXT']};
    font-family: {FONT_UI};
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['BG_HI']}, stop:1 {p['BG']});
}}
QWidget#appRoot {{
    background: transparent;
}}
QDialog#dialogRoot {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['BG_HI']}, stop:1 {p['BG']});
}}
QLabel {{
    color: {p['TEXT']};
    background: transparent;
}}
QLabel[role="title"] {{
    font-size: 26px;
    font-weight: 700;
    letter-spacing: 2px;
}}
QLabel[role="subtitle"] {{
    color: {p['TEXT_DIM']};
    font-size: 12px;
}}
QLabel[role="faint"] {{
    color: {p['TEXT_FAINT']};
    font-size: 11px;
}}
QLabel[role="value"] {{
    font-weight: 700;
}}
QLabel[role="turn-text"] {{
    font-size: 20px;
    font-weight: 700;
}}
QLabel[role="metric"] {{
    color: {p['TEXT_DIM']};
    font-size: 12px;
    font-family: {FONT_MONO};
    padding: 4px 8px;
    background: {p['SURFACE_2']};
    border: 1px solid {p['BORDER']};
    border-radius: 8px;
}}
QLabel[role="chip"] {{
    color: {p['ACCENT']};
    font-family: {FONT_MONO};
    font-size: 11px;
    padding: 6px 12px;
    background: {p['SURFACE_2']};
    border: 1px solid {p['BORDER']};
    border-radius: 12px;
}}
QLabel[role="card-title"] {{
    color: {p['TEXT_DIM']};
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}}

/* ================= 顶部标题栏 ================= */
QFrame#headerBar {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {p['SURFACE_HI']}, stop:1 {p['SURFACE']});
    border: 1px solid {p['BORDER']};
    border-radius: 14px;
}}
QFrame#boardCard {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['SURFACE_HI']}, stop:1 {p['SURFACE']});
    border: 1px solid {p['BORDER']};
    border-radius: 16px;
}}
QFrame#sidePanel {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['SURFACE_HI']}, stop:1 {p['SURFACE']});
    border: 1px solid {p['BORDER']};
    border-radius: 16px;
}}
QFrame#turnCard {{
    background: {p['SURFACE_2']};
    border: 1px solid {p['BORDER']};
    border-radius: 12px;
}}
QFrame#statBar {{
    background: {p['SURFACE_2']};
    border: 1px solid {p['BORDER']};
    border-radius: 10px;
}}

/* ================= 卡片分组 ================= */
QGroupBox {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['SURFACE_HI']}, stop:1 {p['SURFACE']});
    border: 1px solid {p['BORDER']};
    border-radius: 12px;
    margin-top: 14px;
    padding: 18px 12px 12px 12px;
    font-weight: 600;
    color: {p['TEXT_DIM']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 6px;
    color: {p['ACCENT']};
    background: transparent;
    font-size: 12px;
    letter-spacing: 1px;
}}

/* ================= 按钮 ================= */
QPushButton {{
    background: {p['SURFACE_2']};
    color: {p['TEXT']};
    border: 1px solid {p['BORDER']};
    border-radius: 9px;
    padding: 7px 14px;
    min-height: 22px;
    font-weight: 600;
    font-size: 13px;
}}
QPushButton:hover {{
    background: {p['GHOST_HOVER']};
    border-color: {p['ACCENT']};
}}
QPushButton:pressed {{
    background: {p['GHOST_PRESS']};
}}
QPushButton:disabled {{
    background: {p['SURFACE']};
    color: {p['TEXT_FAINT']};
    border-color: {p['SURFACE']};
}}
QPushButton[variant="primary"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['ACCENT_HI']}, stop:1 {p['ACCENT']});
    color: {p['ON_ACCENT']};
    border: 1px solid {p['ACCENT']};
    font-weight: 700;
}}
QPushButton[variant="primary"]:hover {{
    background: {p['ACCENT_HI']};
    border-color: {p['ACCENT_HI']};
}}
QPushButton[variant="primary"]:pressed {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['ACCENT']}, stop:1 {p['ACCENT_LO']});
}}
QPushButton[variant="primary"]:disabled {{
    background: {p['SURFACE']};
    color: {p['TEXT_FAINT']};
    border-color: {p['SURFACE']};
}}
QPushButton[variant="danger"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #f0919a, stop:1 {p['DANGER']});
    color: {p['ON_ACCENT']};
    border: 1px solid {p['DANGER']};
    font-weight: 700;
}}
QPushButton[variant="danger"]:hover {{
    background: #f0919a;
}}
QPushButton[variant="danger"]:disabled {{
    background: {p['SURFACE']};
    color: {p['TEXT_FAINT']};
    border-color: {p['SURFACE']};
}}
QPushButton[variant="success"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #98dfa2, stop:1 {p['SUCCESS']});
    color: {p['ON_ACCENT']};
    border: 1px solid {p['SUCCESS']};
    font-weight: 700;
}}
QPushButton[variant="success"]:hover {{
    background: #98dfa2;
}}
QPushButton[variant="success"]:disabled {{
    background: {p['SURFACE']};
    color: {p['TEXT_FAINT']};
    border-color: {p['SURFACE']};
}}

/* ================= 输入控件 ================= */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background: {p['SURFACE_2']};
    color: {p['TEXT']};
    border: 1px solid {p['BORDER']};
    border-radius: 9px;
    padding: 6px 10px;
    min-height: 22px;
    selection-background-color: {p['ACCENT']};
    selection-color: {p['ON_ACCENT']};
}}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {p['ACCENT']};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background: {p['SURFACE_2']};
    color: {p['TEXT']};
    border: 1px solid {p['BORDER']};
    border-radius: 8px;
    selection-background-color: {p['ACCENT']};
    selection-color: {p['ON_ACCENT']};
    outline: none;
}}
QTextEdit {{
    background: {p['SURFACE_2']};
    color: {p['TEXT']};
    border: 1px solid {p['BORDER']};
    border-radius: 10px;
    padding: 8px;
    selection-background-color: {p['ACCENT']};
    selection-color: {p['ON_ACCENT']};
}}
QTextEdit#logText {{
    font-family: {FONT_MONO};
    font-size: 12px;
    background: {p['BG']};
}}

/* ================= 列表 ================= */
QListWidget {{
    background: {p['SURFACE_2']};
    color: {p['TEXT']};
    border: 1px solid {p['BORDER']};
    border-radius: 10px;
    padding: 4px;
    outline: none;
    font-family: {FONT_MONO};
    font-size: 12px;
}}
QListWidget::item {{
    padding: 4px 8px;
    border-radius: 6px;
}}
QListWidget::item:hover {{
    background: {p['GHOST_HOVER']};
}}
QListWidget::item:selected {{
    background: {p['ACCENT_LO']};
    color: {p['ON_ACCENT']};
}}

/* ================= 滑块 ================= */
QSlider::groove:horizontal {{
    height: 6px;
    background: {p['TRACK']};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {p['ACCENT_LO']}, stop:1 {p['ACCENT']});
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: {p['TEXT']};
    border: 2px solid {p['ACCENT']};
}}
QSlider::handle:horizontal:hover {{
    background: {p['ACCENT_HI']};
}}

/* ================= 复选框 ================= */
QCheckBox {{
    color: {p['TEXT']};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid {p['BORDER']};
    background: {p['SURFACE_2']};
}}
QCheckBox::indicator:hover {{
    border-color: {p['ACCENT']};
}}
QCheckBox::indicator:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                stop:0 {p['ACCENT_HI']}, stop:1 {p['ACCENT']});
    border: 1px solid {p['ACCENT']};
}}

/* ================= 进度条 ================= */
QProgressBar {{
    background: {p['TRACK']};
    border: none;
    border-radius: 7px;
    text-align: center;
    color: {p['TEXT']};
    min-height: 14px;
    font-size: 11px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {p['ACCENT_HI']}, stop:1 {p['ACCENT']});
    border-radius: 7px;
}}

/* ================= 标签页 ================= */
QTabWidget::pane {{
    border: 1px solid {p['BORDER']};
    border-radius: 12px;
    background: {p['SURFACE']};
    top: -1px;
}}
QTabBar::tab {{
    background: {p['SURFACE']};
    color: {p['TEXT_DIM']};
    border: 1px solid transparent;
    padding: 8px 18px;
    margin-right: 4px;
    border-top-left-radius: 9px;
    border-top-right-radius: 9px;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    background: {p['SURFACE_2']};
    color: {p['ACCENT']};
    border: 1px solid {p['BORDER']};
    border-bottom: 2px solid {p['ACCENT']};
}}
QTabBar::tab:hover:!selected {{
    color: {p['TEXT']};
    background: {p['GHOST_HOVER']};
}}

/* ================= 菜单 / 状态栏 ================= */
QStatusBar {{
    background: transparent;
    color: {p['TEXT_DIM']};
    border-top: 1px solid {p['BORDER']};
    font-size: 12px;
    padding: 4px 8px;
}}
QStatusBar::item {{
    border: none;
}}
QMenuBar {{
    background: transparent;
    color: {p['TEXT_DIM']};
}}
QMenuBar::item {{
    padding: 4px 10px;
    border-radius: 6px;
    background: transparent;
}}
QMenuBar::item:selected {{
    background: {p['GHOST_HOVER']};
    color: {p['TEXT']};
}}
QMenu {{
    background: {p['SURFACE_2']};
    color: {p['TEXT']};
    border: 1px solid {p['BORDER']};
    border-radius: 8px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 18px;
    border-radius: 6px;
}}
QMenu::item:selected {{
    background: {p['ACCENT']};
    color: {p['ON_ACCENT']};
}}
QToolTip {{
    background: {p['SURFACE_2']};
    color: {p['TEXT']};
    border: 1px solid {p['BORDER']};
    border-radius: 6px;
    padding: 4px 8px;
}}

/* ================= 滚动条 ================= */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical,
QScrollBar::handle:horizontal {{
    background: {p['BORDER']};
    border-radius: 5px;
    min-height: 24px;
    min-width: 24px;
}}
QScrollBar::handle:vertical:hover,
QScrollBar::handle:horizontal:hover {{
    background: {p['TEXT_FAINT']};
}}
QScrollBar::add-line, QScrollBar::sub-line,
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
    border: none;
    height: 0;
    width: 0;
}}
"""


def apply_theme(app=None) -> None:
    """把深色主题应用到整个 QApplication（同时兼容直接对窗口调用）。"""
    from PyQt6.QtGui import QColor, QPalette
    from PyQt6.QtWidgets import QApplication

    if app is None:
        app = QApplication.instance()
    if app is None:
        return
    try:
        app.setStyle("Fusion")
    except Exception:
        pass
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(PALETTE["BG"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(PALETTE["TEXT"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(PALETTE["SURFACE_2"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PALETTE["SURFACE"]))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(PALETTE["SURFACE_2"]))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(PALETTE["TEXT"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(PALETTE["TEXT"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(PALETTE["SURFACE_2"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(PALETTE["TEXT"]))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(PALETTE["DANGER"]))
    palette.setColor(QPalette.ColorRole.Link, QColor(PALETTE["ACCENT"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(PALETTE["ACCENT"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(PALETTE["ON_ACCENT"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(PALETTE["TEXT_FAINT"]))
    app.setPalette(palette)
    app.setStyleSheet(app_stylesheet())
