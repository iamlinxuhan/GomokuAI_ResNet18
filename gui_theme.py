"""
界面主题与设计系统（PyQt6）—— 亮色 / 暗色双主题
================================================

设计方向：科技感（Cyber / HUD 风格）
  * 暗色主题：深空蓝黑底 + 霓虹青强调色 + 发光描边
  * 亮色主题：冷白雾面底 + 青蓝强调色 + 柔和投影
  * 棋盘随主题切换：暗色为全息发光网格，亮色为磨砂玻璃面板
  * 统一圆角、1px 描边、等宽数字、渐变按钮、细滚动条

本模块只负责样式表 / 调色板 / 主题切换，不依赖 torch 等训练依赖，
可以被主窗口与训练面板共用。

用法::

    import gui_theme
    gui_theme.apply_theme()                 # 应用已保存的主题（默认暗色）
    gui_theme.set_theme('light')            # 切换主题并通知所有监听者
    gui_theme.register_listener(callback)   # 主题变化时回调（用于自绘组件重绘）
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional

# ==================== 持久化设置 ====================
SETTINGS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "gui_settings.json"
)

# ==================== 字体 ====================
FONT_UI = ('"Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", '
           '"Noto Sans CJK SC", "DejaVu Sans", sans-serif')
FONT_MONO = ('"Cascadia Mono", "Consolas", "JetBrains Mono", '
             '"DejaVu Sans Mono", monospace')

# ==================== 主题令牌 ====================
DARK: Dict[str, str] = {
    # ── 基础层 ──
    "BG": "#060a13",
    "BG_HI": "#0b1222",
    "SURFACE": "#0e1627",
    "SURFACE_HI": "#121c31",
    "SURFACE_2": "#17233b",
    "SURFACE_3": "#1e2d4a",
    "BORDER": "#24344f",
    "BORDER_HI": "#3a5280",
    "TRACK": "#1f2e49",
    # ── 文本 ──
    "TEXT": "#e8f0fb",
    "TEXT_DIM": "#96a8c6",
    "TEXT_FAINT": "#63768f",
    # ── 强调 ──
    "ACCENT": "#22d3ee",
    "ACCENT_HI": "#67e8f9",
    "ACCENT_LO": "#0e94b0",
    "ON_ACCENT": "#03121a",
    "SUCCESS": "#34d399",
    "DANGER": "#fb7185",
    "WARNING": "#fbbf24",
    "INFO": "#a78bfa",
    "GHOST_HOVER": "#1c2a45",
    "GHOST_PRESS": "#152036",
    "ACCENT_SOFT": "rgba(34, 211, 238, 0.12)",
    "ACCENT_SOFT_HI": "rgba(34, 211, 238, 0.24)",
    "DANGER_SOFT": "rgba(251, 113, 133, 0.16)",
    "SUCCESS_SOFT": "rgba(52, 211, 153, 0.14)",
    "SHADOW": "rgba(0, 0, 0, 0.55)",
    "HIGHLIGHT": "rgba(255, 255, 255, 0.05)",
    # ── 棋盘（木纹，暖色焦点；外圈为科技感辉光框） ──
    "WOOD_DARK": "#c98a3f",
    "WOOD": "#da9d4f",
    "WOOD_LITE": "#e6ad5e",
    "WOOD_EDGE": "#7c5a2c",
    "WOOD_HIGHLIGHT": "rgba(255, 245, 220, 0.10)",
    "WOOD_SHADE": "rgba(70, 40, 10, 0.10)",
    "BOARD_RIM": "#22d3ee",
    "GRID": "#5a3a16",
    "GRID_STRONG": "#4a2c0c",
    "STAR": "#4a2c0c",
    "COORD": "#3f240a",
    # ── 棋子 ──
    "STONE_B1": "#6b7894",
    "STONE_B2": "#1a2234",
    "STONE_B3": "#04060b",
    "STONE_B_RIM": "#3b4f78",
    "STONE_W1": "#ffffff",
    "STONE_W2": "#dfe8f7",
    "STONE_W3": "#9db0d0",
    "STONE_W_RIM": "#5b7096",
    "STONE_SHADOW": "rgba(0, 0, 0, 0.55)",
}

LIGHT: Dict[str, str] = {
    # ── 基础层 ──
    "BG": "#e8eef7",
    "BG_HI": "#f5f8fd",
    "SURFACE": "#ffffff",
    "SURFACE_HI": "#ffffff",
    "SURFACE_2": "#f1f5fc",
    "SURFACE_3": "#e5ecf7",
    "BORDER": "#d2dcec",
    "BORDER_HI": "#a7bbd6",
    "TRACK": "#dbe4f1",
    # ── 文本 ──
    "TEXT": "#0e1a2c",
    "TEXT_DIM": "#4b5c78",
    "TEXT_FAINT": "#7c8ca6",
    # ── 强调 ──
    "ACCENT": "#0a9fc0",
    "ACCENT_HI": "#12b9db",
    "ACCENT_LO": "#077e99",
    "ON_ACCENT": "#ffffff",
    "SUCCESS": "#0f9d76",
    "DANGER": "#e11d48",
    "WARNING": "#c26a06",
    "INFO": "#6d3fd6",
    "GHOST_HOVER": "#e9f0fa",
    "GHOST_PRESS": "#dde6f4",
    "ACCENT_SOFT": "rgba(10, 159, 192, 0.10)",
    "ACCENT_SOFT_HI": "rgba(10, 159, 192, 0.20)",
    "DANGER_SOFT": "rgba(225, 29, 72, 0.10)",
    "SUCCESS_SOFT": "rgba(15, 157, 118, 0.12)",
    "SHADOW": "rgba(15, 30, 60, 0.16)",
    "HIGHLIGHT": "rgba(255, 255, 255, 0.60)",
    # ── 棋盘（浅色枫木纹；外圈为科技感辉光框） ──
    "WOOD_DARK": "#dcae6c",
    "WOOD": "#e8bd7e",
    "WOOD_LITE": "#f3d097",
    "WOOD_EDGE": "#a8814a",
    "WOOD_HIGHLIGHT": "rgba(255, 250, 235, 0.16)",
    "WOOD_SHADE": "rgba(90, 55, 15, 0.10)",
    "BOARD_RIM": "#0a9fc0",
    "GRID": "#6b4a1f",
    "GRID_STRONG": "#553813",
    "STAR": "#553813",
    "COORD": "#5b3d18",
    # ── 棋子 ──
    "STONE_B1": "#66748c",
    "STONE_B2": "#1c2434",
    "STONE_B3": "#05070c",
    "STONE_B_RIM": "#0b1220",
    "STONE_W1": "#ffffff",
    "STONE_W2": "#eef3fb",
    "STONE_W3": "#b9c7dd",
    "STONE_W_RIM": "#8697b3",
    "STONE_SHADOW": "rgba(15, 30, 60, 0.26)",
}

THEMES: Dict[str, Dict[str, str]] = {"dark": DARK, "light": LIGHT}
THEME_LABELS = {"dark": "暗色", "light": "亮色"}


# ==================== 设置读写 ====================

def _read_settings() -> dict:
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_settings(data: dict) -> None:
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def saved_theme() -> str:
    """读取上次保存的主题名（非法值回退到 dark）。"""
    name = _read_settings().get("theme", "dark")
    return name if name in THEMES else "dark"


# ==================== 当前主题状态 ====================
_current: str = saved_theme()

#: 实时反映当前主题的令牌表（原地更新，外部持有的引用始终有效）
PALETTE: Dict[str, str] = dict(THEMES[_current])

_listeners: List[Callable[[str], None]] = []


def current_theme_name() -> str:
    return _current


def is_dark() -> bool:
    return _current == "dark"


def palette(theme: Optional[str] = None) -> Dict[str, str]:
    """返回指定主题（默认当前主题）的令牌副本。"""
    return dict(THEMES[theme]) if theme in THEMES else dict(PALETTE)


def register_listener(cb: Callable[[str], None]) -> None:
    """注册主题变化回调（参数为新主题名）。"""
    if cb not in _listeners:
        _listeners.append(cb)


def unregister_listener(cb: Callable[[str], None]) -> None:
    try:
        _listeners.remove(cb)
    except ValueError:
        pass


def set_theme(name: str, app=None, persist: bool = True,
              notify: bool = True) -> str:
    """切换主题：更新 PALETTE、应用 QSS、持久化并通知监听者。"""
    global _current
    if name not in THEMES:
        name = "dark"
    _current = name
    PALETTE.clear()
    PALETTE.update(THEMES[name])
    apply_theme(app)
    if persist:
        data = _read_settings()
        data["theme"] = name
        _write_settings(data)
    if notify:
        for cb in list(_listeners):
            try:
                cb(name)
            except Exception:
                pass
    return name


def toggle_theme(app=None) -> str:
    """在亮/暗主题间切换，返回新主题名。"""
    return set_theme("light" if _current == "dark" else "dark", app)


# ==================== 颜色工具 ====================

def qcolor(spec: str, alpha: Optional[int] = None):
    """把令牌（#rrggbb 或 rgba(r,g,b,a)）转成 QColor，可覆盖透明度。"""
    from PyQt6.QtGui import QColor

    s = (spec or "").strip()
    if s.startswith("rgba"):
        body = s[s.find("(") + 1:s.find(")")]
        nums = [x.strip() for x in body.split(",") if x.strip()]
        r, g, b = (int(float(x)) for x in nums[:3])
        a = int(round(float(nums[3]) * 255)) if len(nums) > 3 else 255
        c = QColor(r, g, b, max(0, min(255, a)))
    else:
        c = QColor(s)
    if alpha is not None:
        c.setAlpha(max(0, min(255, int(alpha))))
    return c


# 兼容旧接口：模块级属性按当前主题动态解析
_LEGACY_MAP = {
    "WOOD_DARK": "WOOD_DARK",
    "WOOD": "WOOD",
    "WOOD_LITE": "WOOD_LITE",
    "WOOD_EDGE": "WOOD_EDGE",
    "GRID_COLOR": "GRID",
    "STAR_COLOR": "STAR",
    "COORD_COLOR": "COORD",
}


def __getattr__(name: str):  # pragma: no cover - 兼容旧代码
    key = _LEGACY_MAP.get(name)
    if key:
        return PALETTE[key]
    raise AttributeError(name)


# ==================== 样式表 ====================

def app_stylesheet(theme: Optional[str] = None) -> str:
    """返回全应用 QSS（默认使用当前主题）。"""
    p = THEMES[theme] if theme in THEMES else PALETTE
    return f"""
/* ================= 全局基础 ================= */
QWidget {{
    color: {p['TEXT']};
    font-family: {FONT_UI};
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                stop:0 {p['BG_HI']},
                                stop:0.55 {p['BG']},
                                stop:1 {p['BG']});
}}
QWidget#appRoot {{
    background: transparent;
}}
QDialog#dialogRoot {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                stop:0 {p['BG_HI']},
                                stop:0.55 {p['BG']},
                                stop:1 {p['BG']});
}}
QLabel {{
    color: {p['TEXT']};
    background: transparent;
}}
QLabel[role="title"] {{
    font-size: 24px;
    font-weight: 800;
    letter-spacing: 3px;
}}
QLabel[role="logo"] {{
    color: {p['ACCENT']};
    font-size: 30px;
    font-weight: 700;
    padding-right: 4px;
}}
QLabel[role="subtitle"] {{
    color: {p['TEXT_DIM']};
    font-size: 12px;
    letter-spacing: 1px;
}}
QLabel[role="faint"] {{
    color: {p['TEXT_FAINT']};
    font-size: 11px;
}}
QLabel[role="value"] {{
    font-weight: 700;
}}
QLabel[role="turn-text"] {{
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 1px;
}}
QLabel[role="metric"] {{
    color: {p['TEXT_DIM']};
    font-size: 12px;
    font-family: {FONT_MONO};
    padding: 4px 9px;
    background: {p['SURFACE_2']};
    border: 1px solid {p['BORDER']};
    border-radius: 8px;
}}
QLabel[role="chip"] {{
    color: {p['ACCENT']};
    font-family: {FONT_MONO};
    font-size: 11px;
    padding: 6px 12px;
    background: {p['ACCENT_SOFT']};
    border: 1px solid {p['BORDER_HI']};
    border-radius: 13px;
}}
QLabel[role="card-title"] {{
    color: {p['TEXT_DIM']};
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}}
QLabel[role="stat-value"] {{
    color: {p['TEXT']};
    font-family: {FONT_MONO};
    font-size: 15px;
    font-weight: 700;
}}
QLabel[role="stat-label"] {{
    color: {p['TEXT_FAINT']};
    font-size: 10px;
    letter-spacing: 1px;
}}
QLabel[role="pill"] {{
    color: {p['TEXT_DIM']};
    font-size: 11px;
    font-weight: 600;
    padding: 3px 10px;
    background: {p['SURFACE_3']};
    border: 1px solid {p['BORDER']};
    border-radius: 11px;
}}
QLabel[role="pill"][state="busy"] {{
    color: {p['ACCENT']};
    background: {p['ACCENT_SOFT']};
    border-color: {p['ACCENT_LO']};
}}
QLabel[role="pill"][state="done"] {{
    color: {p['SUCCESS']};
    background: {p['SUCCESS_SOFT']};
    border-color: {p['SUCCESS']};
}}
QLabel[role="pill"][state="alert"] {{
    color: {p['DANGER']};
    background: {p['DANGER_SOFT']};
    border-color: {p['DANGER']};
}}

/* ================= 容器 / 卡片 ================= */
QFrame#headerBar {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {p['SURFACE_HI']},
                                stop:0.6 {p['SURFACE']},
                                stop:1 {p['SURFACE_2']});
    border: 1px solid {p['BORDER']};
    border-left: 3px solid {p['ACCENT']};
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
    border-top: 2px solid {p['ACCENT']};
    border-radius: 12px;
}}
QFrame#statTile {{
    background: {p['SURFACE_3']};
    border: 1px solid {p['BORDER']};
    border-radius: 10px;
}}
QFrame#statBar {{
    background: {p['SURFACE_2']};
    border: 1px solid {p['BORDER']};
    border-radius: 10px;
}}
QFrame#glassCard {{
    background: {p['ACCENT_SOFT']};
    border: 1px solid {p['BORDER_HI']};
    border-radius: 12px;
}}
QFrame#hLine {{
    background: {p['BORDER']};
    max-height: 1px;
    border: none;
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
    font-weight: 700;
    letter-spacing: 2px;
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
    border-color: {p['BORDER']};
}}
QPushButton[variant="primary"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['ACCENT_HI']}, stop:1 {p['ACCENT']});
    color: {p['ON_ACCENT']};
    border: 1px solid {p['ACCENT_LO']};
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
    border-color: {p['BORDER']};
}}
QPushButton[variant="danger"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['DANGER']}, stop:1 {p['DANGER']});
    color: {p['ON_ACCENT']};
    border: 1px solid {p['DANGER']};
    font-weight: 700;
}}
QPushButton[variant="danger"]:hover {{
    border-color: {p['TEXT']};
}}
QPushButton[variant="danger"]:disabled {{
    background: {p['SURFACE']};
    color: {p['TEXT_FAINT']};
    border-color: {p['BORDER']};
}}
QPushButton[variant="success"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {p['SUCCESS']}, stop:1 {p['SUCCESS']});
    color: {p['ON_ACCENT']};
    border: 1px solid {p['SUCCESS']};
    font-weight: 700;
}}
QPushButton[variant="success"]:hover {{
    border-color: {p['TEXT']};
}}
QPushButton[variant="success"]:disabled {{
    background: {p['SURFACE']};
    color: {p['TEXT_FAINT']};
    border-color: {p['BORDER']};
}}
QPushButton[variant="ghost"] {{
    background: transparent;
    border: 1px solid {p['BORDER']};
    color: {p['TEXT_DIM']};
}}
QPushButton[variant="ghost"]:hover {{
    background: {p['ACCENT_SOFT']};
    border-color: {p['ACCENT']};
    color: {p['ACCENT']};
}}
QPushButton#themeToggle {{
    background: {p['ACCENT_SOFT']};
    border: 1px solid {p['BORDER_HI']};
    border-radius: 15px;
    padding: 6px 14px;
    min-height: 20px;
    color: {p['ACCENT']};
    font-weight: 700;
}}
QPushButton#themeToggle:hover {{
    background: {p['ACCENT_SOFT_HI']};
    border-color: {p['ACCENT']};
}}

/* ================= 分段导航按钮 ================= */
QPushButton[nav="true"] {{
    background: transparent;
    color: {p['TEXT_DIM']};
    border: 1px solid {p['BORDER']};
    border-radius: 11px;
    padding: 7px 20px;
    font-weight: 600;
}}
QPushButton[nav="true"]:hover {{
    color: {p['TEXT']};
    border-color: {p['ACCENT']};
}}
QPushButton[nav="true"]:checked {{
    background: {p['ACCENT_SOFT_HI']};
    color: {p['ACCENT']};
    border: 1px solid {p['ACCENT']};
    font-weight: 700;
}}

/* ================= 滚动 / 堆叠容器 ================= */
QScrollArea {{
    background: transparent;
    border: none;
}}
QStackedWidget {{
    background: transparent;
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
QTextEdit, QPlainTextEdit {{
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
    border: 1px solid {p['BORDER_HI']};
    background: {p['SURFACE_2']};
}}
QCheckBox::indicator:hover {{
    border-color: {p['ACCENT']};
}}
QCheckBox::indicator:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                stop:0 {p['ACCENT_HI']}, stop:1 {p['ACCENT']});
    border: 1px solid {p['ACCENT_LO']};
}}

/* ================= 进度条 ================= */
QProgressBar {{
    background: {p['TRACK']};
    border: 1px solid {p['BORDER']};
    border-radius: 7px;
    text-align: center;
    color: {p['TEXT']};
    min-height: 14px;
    font-size: 11px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {p['ACCENT_LO']},
                                stop:1 {p['ACCENT']},
                                stop:1 {p['ACCENT_HI']});
    border-radius: 6px;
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
    border: 1px solid {p['BORDER_HI']};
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
    background: {p['BORDER_HI']};
}}
QScrollBar::add-line, QScrollBar::sub-line,
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
    border: none;
    height: 0;
    width: 0;
}}
"""


def apply_theme(app=None, theme: Optional[str] = None) -> None:
    """把主题应用到整个 QApplication（默认使用当前主题，不触发通知）。"""
    from PyQt6.QtGui import QPalette
    from PyQt6.QtWidgets import QApplication

    if app is None:
        app = QApplication.instance()
    if app is None:
        return

    p = THEMES[theme] if theme in THEMES else PALETTE
    try:
        app.setStyle("Fusion")
    except Exception:
        pass

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, qcolor(p["BG"]))
    palette.setColor(QPalette.ColorRole.WindowText, qcolor(p["TEXT"]))
    palette.setColor(QPalette.ColorRole.Base, qcolor(p["SURFACE_2"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, qcolor(p["SURFACE"]))
    palette.setColor(QPalette.ColorRole.ToolTipBase, qcolor(p["SURFACE_2"]))
    palette.setColor(QPalette.ColorRole.ToolTipText, qcolor(p["TEXT"]))
    palette.setColor(QPalette.ColorRole.Text, qcolor(p["TEXT"]))
    palette.setColor(QPalette.ColorRole.Button, qcolor(p["SURFACE_2"]))
    palette.setColor(QPalette.ColorRole.ButtonText, qcolor(p["TEXT"]))
    palette.setColor(QPalette.ColorRole.BrightText, qcolor(p["DANGER"]))
    palette.setColor(QPalette.ColorRole.Link, qcolor(p["ACCENT"]))
    palette.setColor(QPalette.ColorRole.Highlight, qcolor(p["ACCENT"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, qcolor(p["ON_ACCENT"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, qcolor(p["TEXT_FAINT"]))
    app.setPalette(palette)
    app.setStyleSheet(app_stylesheet(theme if theme in THEMES else None))
