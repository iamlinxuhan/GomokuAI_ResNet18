"""
五子棋神经网络 AI — 图形界面 (PyQt6)
=====================================

全新界面：亮 / 暗双主题 + 科技感 HUD 风格 + 程序化木纹棋盘。

功能与旧版保持一致：
  * 人机对弈（执黑 / 执白）、AI vs AI、传统 AI vs NN 演示（自动循环）
  * 训练数据收集模式（多局并发自对弈 → 自动保存 npz → 自动下一轮）
  * 训练监控面板（超参数 / 采样权重 / 硬件信息 / 实时图表）
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from PyQt6.QtCore import (
    Qt, QPointF, QRectF, QThread, QTimer, pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush, QColor, QFont, QImage, QKeySequence, QLinearGradient,
    QMouseEvent, QPaintEvent, QPainter, QPainterPath, QPen, QPixmap,
    QRadialGradient, QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QStackedWidget, QStatusBar, QTextEdit, QVBoxLayout, QWidget,
)

import gui_theme
from gui_theme import (
    apply_theme, is_dark, qcolor, register_listener,
    toggle_theme, unregister_listener,
)

# ---------------------------------------------------------------------------
# matplotlib（可选依赖，缺失时监控页降级为文字提示）
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("QtAgg")
    from matplotlib.backends.backend_qtagg import (
        FigureCanvasQTAgg as FigureCanvas,
    )
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    try:
        plt.rcParams["font.sans-serif"] = [
            "Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass
    MATPLOTLIB_OK = True
except Exception:  # pragma: no cover
    FigureCanvas = None
    Figure = None
    MATPLOTLIB_OK = False

from game import BLACK, BOARD_SIZE, EMPTY, WHITE, GomokuGame
from mcts import MCTS, get_best_move_from_probs
from network import GomokuNet
from traditional_ai import TraditionalAI
from trainer import Trainer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 硬件自动配置（首次导入时检测 / 读取 hardware_config.json）
# ---------------------------------------------------------------------------
try:
    from hardware_auto_config import (
        format_auto_config_summary, format_hardware_summary,
        get_hardware_summary, load_hardware_config, recommend_learning_rate,
    )
    HW_CONFIG = load_hardware_config()
    HW_SUMMARY = get_hardware_summary()
except Exception:  # pragma: no cover
    HW_CONFIG = {}
    HW_SUMMARY = {
        "gpu": {"available": False, "name": "未知", "total_memory_mb": 0},
        "gpu_tier_name": "未知",
    }

    def recommend_learning_rate(batch_size: int) -> float:
        return 0.02 * batch_size / 1024.0

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


# ===========================================================================
# 木纹纹理（按主题缓存）
# ===========================================================================

_WOOD_CACHE: dict = {}


def _hex_rgb(hexstr: str) -> Tuple[int, int, int]:
    h = hexstr.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """分离式盒式模糊，用于生成柔和的木纹噪点。"""
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="edge")
        c = np.cumsum(p, axis=axis)
        zero_shape = list(c.shape)
        zero_shape[axis] = 1
        c = np.concatenate([np.zeros(zero_shape, dtype=c.dtype), c], axis=axis)
        n = a.shape[axis]
        hi = [slice(None)] * 2
        lo = [slice(None)] * 2
        hi[axis] = slice(k, k + n)
        lo[axis] = slice(0, n)
        a = (c[tuple(hi)] - c[tuple(lo)]) / k
    return a


def _build_wood_texture() -> QPixmap:
    """程序化木纹：竖向弯曲纹理 + 细纹 + 柔和噪点 + 左上光源渐变。"""
    n = 512
    rng = np.random.default_rng(20240607)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    warp = 14.0 * np.sin(xx / 95.0) + 7.0 * np.sin(xx / 31.0 + 1.7)
    grain = np.sin((yy + warp) / 6.5) ** 2 * 0.55
    fine = np.sin((yy + warp) / 2.1) * 0.16
    noise = _box_blur(rng.normal(0, 1, (n, n)).astype(np.float32), 8) * 0.10
    tex = np.clip(0.5 + 0.5 * (grain + fine + noise), 0.0, 1.0)
    lum = ((n - 1 - xx) + (n - 1 - yy)) / (2.0 * (n - 1))
    t = np.clip(0.45 * lum + 0.55 * tex, 0.0, 1.0)[..., None]

    p = gui_theme.PALETTE
    dark = np.array(_hex_rgb(p["WOOD_DARK"]), np.float32)
    lite = np.array(_hex_rgb(p["WOOD_LITE"]), np.float32)
    rgb = (dark * (1.0 - t) + lite * t).astype(np.uint8)
    img = QImage(rgb.tobytes(), n, n, 3 * n,
                 QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


def wood_texture() -> QPixmap:
    """当前主题的木纹纹理（缓存）。"""
    key = gui_theme.current_theme_name()
    if key not in _WOOD_CACHE:
        _WOOD_CACHE[key] = _build_wood_texture()
    return _WOOD_CACHE[key]


# ===========================================================================
# 棋盘组件
# ===========================================================================

class BoardView(QWidget):
    """木纹棋盘 + 立体棋子 + 科技感准星 / 辉光标记。

    信号:
        moveRequested(int, int)  玩家点击合法交叉点
        stateChanged()           棋局状态变化（落子 / 悔棋 / 重置）
    """

    moveRequested = pyqtSignal(int, int)
    stateChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.game = GomokuGame()
        self.setMinimumSize(520, 520)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        # 几何（paintEvent / resizeEvent 中按实际尺寸刷新）
        self.cell = 34.0
        self.margin = 32.0
        self.stone_r = 15.0
        self._ox = 0.0
        self._oy = 0.0

        # 显示状态
        self.hover_cell: Optional[Tuple[int, int]] = None
        self.show_coordinates = True

        # 静态图层缓存（木盘 + 网格 + 星位 + 坐标）
        self._layer: Optional[QPixmap] = None
        self._layer_key = None

        # 落子动画
        self._anim_cell = None
        self._anim_alpha = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._tick_anim)

        register_listener(self._on_theme_changed)
        self.destroyed.connect(
            lambda *_: unregister_listener(self._on_theme_changed))

    # ---------------- 几何 ----------------

    def _layout(self):
        w, h = max(self.width(), 1), max(self.height(), 1)
        side = float(min(w, h))
        # 14 格网格 + 两侧各约 0.95 格边距（放坐标与木盘边框）
        cell = side / (BOARD_SIZE - 1 + 1.9)
        self.cell = cell
        self.margin = cell * 0.95
        self.stone_r = cell * 0.44
        self._ox = w / 2.0 - (BOARD_SIZE - 1) * cell / 2.0
        self._oy = h / 2.0 - (BOARD_SIZE - 1) * cell / 2.0

    def _pt(self, row: int, col: int) -> QPointF:
        return QPointF(self._ox + col * self.cell, self._oy + row * self.cell)

    def _plate_rect(self) -> QRectF:
        span = (BOARD_SIZE - 1) * self.cell
        pad = self.margin
        return QRectF(self._ox - pad, self._oy - pad,
                      span + 2 * pad, span + 2 * pad)

    def _pick(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        if self.cell <= 0:
            return None
        col = round((x - self._ox) / self.cell)
        row = round((y - self._oy) / self.cell)
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            px = self._ox + col * self.cell
            py = self._oy + row * self.cell
            if abs(x - px) < self.cell * 0.46 and abs(y - py) < self.cell * 0.46:
                return int(row), int(col)
        return None

    # ---------------- 静态图层 ----------------

    def _static_layer(self) -> QPixmap:
        key = (self.width(), self.height(), gui_theme.current_theme_name(),
               bool(self.show_coordinates))
        if self._layer is None or self._layer_key != key:
            dpr = self.devicePixelRatioF()
            pm = QPixmap(max(1, int(self.width() * dpr)),
                         max(1, int(self.height() * dpr)))
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pm)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            self._paint_plate(painter)
            self._paint_grid(painter)
            self._paint_stars(painter)
            if self.show_coordinates:
                self._paint_coords(painter)
            painter.end()
            self._layer = pm
            self._layer_key = key
        return self._layer

    def _paint_plate(self, painter: QPainter):
        p = gui_theme.PALETTE
        plate = self._plate_rect()
        radius = max(8.0, self.cell * 0.55)

        # 底部投影
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(p["SHADOW"]))
        painter.drawRoundedRect(
            plate.translated(0, max(3.0, self.cell * 0.12)), radius, radius)

        # 木纹（裁切到圆角木盘内）
        path = QPainterPath()
        path.addRoundedRect(plate, radius, radius)
        painter.save()
        painter.setClipPath(path)
        painter.drawPixmap(plate.toRect(), wood_texture())
        # 左上光源 + 右下轻微压暗
        grad = QLinearGradient(plate.topLeft(), plate.bottomRight())
        grad.setColorAt(0.0, qcolor(p["WOOD_HIGHLIGHT"]))
        grad.setColorAt(0.55, QColor(255, 255, 255, 0))
        grad.setColorAt(1.0, qcolor(p["WOOD_SHADE"]))
        painter.fillRect(plate, grad)
        # 内描边高光
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 245, 220, 55), 1.2))
        painter.drawRoundedRect(plate.adjusted(1.5, 1.5, -1.5, -1.5),
                                radius - 1, radius - 1)
        painter.restore()

        # 木盘描边
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(qcolor(p["WOOD_EDGE"]),
                            max(1.5, self.cell * 0.07)))
        painter.drawRoundedRect(plate, radius, radius)

        # 科技感辉光外框（三层叠加）
        rim = qcolor(p["BOARD_RIM"])
        scale = max(0.6, self.cell / 35.0)
        frame = plate.adjusted(-self.cell * 0.14, -self.cell * 0.14,
                               self.cell * 0.14, self.cell * 0.14)
        for width, alpha in ((6.0, 22), (2.6, 58), (1.2, 190)):
            pen = QPen(QColor(rim.red(), rim.green(), rim.blue(), alpha))
            pen.setWidthF(max(1.0, width * scale))
            painter.setPen(pen)
            painter.drawRoundedRect(frame, radius + self.cell * 0.12,
                                    radius + self.cell * 0.12)

    def _paint_grid(self, painter: QPainter):
        p = gui_theme.PALETTE
        span = (BOARD_SIZE - 1) * self.cell

        pen = QPen(qcolor(p["GRID"]))
        pen.setWidthF(max(1.0, self.cell * 0.035))
        painter.setPen(pen)
        for i in range(BOARD_SIZE):
            y = self._oy + i * self.cell
            painter.drawLine(QPointF(self._ox, y), QPointF(self._ox + span, y))
            x = self._ox + i * self.cell
            painter.drawLine(QPointF(x, self._oy), QPointF(x, self._oy + span))

        outer = QPen(qcolor(p["GRID_STRONG"]))
        outer.setWidthF(max(1.6, self.cell * 0.06))
        painter.setPen(outer)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(self._ox, self._oy, span, span))

    def _paint_stars(self, painter: QPainter):
        p = gui_theme.PALETTE
        a = 3
        b = BOARD_SIZE - 1 - a
        m = BOARD_SIZE // 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(qcolor(p["STAR"])))
        r = max(2.2, self.cell * 0.08)
        for row, col in ((a, a), (a, b), (m, m), (b, a), (b, b)):
            painter.drawEllipse(self._pt(row, col), r, r)

    def _paint_coords(self, painter: QPainter):
        if self.cell < 14:
            return
        p = gui_theme.PALETTE
        font = QFont()
        font.setPixelSize(max(9, int(self.cell * 0.28)))
        font.setBold(True)
        painter.setFont(font)
        color = qcolor(p["COORD"])
        color.setAlpha(230)
        painter.setPen(QPen(color))
        pad = self.margin
        for i in range(BOARD_SIZE):  # 列标 A-O
            x = self._ox + i * self.cell
            rect = QRectF(x - self.cell * 0.5, self._oy - pad * 0.62,
                          self.cell, pad * 0.45)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter,
                             chr(ord("A") + i))
        for i in range(BOARD_SIZE):  # 行标 1-15
            y = self._oy + i * self.cell
            rect = QRectF(self._ox - pad * 0.68, y - pad * 0.24,
                          pad * 0.52, pad * 0.48)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(i + 1))

    # ---------------- 动态图层 ----------------

    def _paint_stone(self, painter: QPainter, center: QPointF, is_black: bool,
                     alpha: float = 1.0, radius: Optional[float] = None):
        p = gui_theme.PALETTE
        r = self.stone_r if radius is None else radius
        painter.save()
        painter.setOpacity(alpha)

        # 接触投影
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(40, 25, 10, 85))
        painter.drawEllipse(QPointF(center.x(), center.y() + r * 0.16),
                            r * 0.98, r * 0.98)
        painter.setBrush(QColor(40, 25, 10, 45))
        painter.drawEllipse(QPointF(center.x(), center.y() + r * 0.26),
                            r * 0.86, r * 0.86)

        # 球面渐变
        if is_black:
            stops = ((0.0, p["STONE_B1"]), (0.55, p["STONE_B2"]),
                     (1.0, p["STONE_B3"]))
            rim = p["STONE_B_RIM"]
        else:
            stops = ((0.0, p["STONE_W1"]), (0.55, p["STONE_W2"]),
                     (1.0, p["STONE_W3"]))
            rim = p["STONE_W_RIM"]
        grad = QRadialGradient(QPointF(center.x() - r * 0.32,
                                       center.y() - r * 0.34), r * 1.55)
        for pos, col in stops:
            grad.setColorAt(pos, qcolor(col))
        painter.setBrush(QBrush(grad))
        painter.setPen(QPen(qcolor(rim), max(1.0, r * 0.11)))
        painter.drawEllipse(center, r, r)

        # 镜面高光
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 38 if is_black else 90))
        painter.drawEllipse(QPointF(center.x() - r * 0.33,
                                    center.y() - r * 0.37),
                            r * 0.24, r * 0.15)
        painter.restore()

    def _paint_stones(self, painter: QPainter):
        board = self.game.board
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                stone = board[r, c]
                if stone == EMPTY:
                    continue
                self._paint_stone(painter, self._pt(r, c), stone == BLACK)

        # 最后一手：霓虹辉光环
        if self.game.move_history:
            last_r, last_c = self.game.move_history[-1]
            center = self._pt(last_r, last_c)
            accent = qcolor(gui_theme.PALETTE["ACCENT"])
            rr = self.stone_r * 0.5
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for width, alpha in ((self.stone_r * 0.55, 44),
                                 (max(1.6, self.stone_r * 0.16), 238)):
                pen = QPen(QColor(accent.red(), accent.green(),
                                  accent.blue(), alpha))
                pen.setWidthF(width)
                painter.setPen(pen)
                painter.drawEllipse(center, rr, rr)

    def _paint_win_line(self, painter: QPainter):
        if not self.game.win_line or len(self.game.win_line) < 2:
            return
        pts = [self._pt(r, c) for r, c in self.game.win_line]
        danger = qcolor(gui_theme.PALETTE["DANGER"])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for width, alpha in ((self.stone_r * 1.1, 46),
                             (max(2.5, self.stone_r * 0.36), 230)):
            pen = QPen(QColor(danger.red(), danger.green(), danger.blue(), alpha))
            pen.setWidthF(width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(pts[0], pts[-1])
        ring = QPen(QColor(danger.red(), danger.green(), danger.blue(), 235))
        ring.setWidthF(max(1.6, self.stone_r * 0.16))
        painter.setPen(ring)
        for pt in pts:
            painter.drawEllipse(pt, self.stone_r * 1.1, self.stone_r * 1.1)

    def _paint_hover(self, painter: QPainter):
        if not self.hover_cell or self.game.game_over:
            return
        r, c = self.hover_cell
        if not self.game.is_legal_move(r, c):
            return

        accent = qcolor(gui_theme.PALETTE["ACCENT"])
        center = self._pt(r, c)
        span = (BOARD_SIZE - 1) * self.cell

        # 准星辅助线
        guide = QPen(QColor(accent.red(), accent.green(), accent.blue(), 90))
        guide.setWidthF(1.0)
        painter.setPen(guide)
        painter.drawLine(QPointF(self._ox, center.y()),
                         QPointF(self._ox + span, center.y()))
        painter.drawLine(QPointF(center.x(), self._oy),
                         QPointF(center.x(), self._oy + span))

        # 虚影棋子
        self._paint_stone(painter, center,
                          self.game.current_player == BLACK,
                          alpha=0.42, radius=self.stone_r * 0.94)
        ring = QPen(QColor(accent.red(), accent.green(), accent.blue(), 235))
        ring.setWidthF(max(1.4, self.stone_r * 0.1))
        painter.setPen(ring)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, self.stone_r * 0.7, self.stone_r * 0.7)

    def _paint_anim(self, painter: QPainter):
        if not self._anim_cell or self._anim_alpha <= 0:
            return
        r, c, player = self._anim_cell
        radius = self.stone_r * (1.08 - 0.08 * self._anim_alpha)
        self._paint_stone(painter, self._pt(r, c), player == BLACK,
                          alpha=self._anim_alpha, radius=radius)

    # ---------------- 事件 ----------------

    def paintEvent(self, event: QPaintEvent):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._layout()
        painter.drawPixmap(0, 0, self._static_layer())
        self._paint_stones(painter)
        self._paint_win_line(painter)
        self._paint_hover(painter)
        self._paint_anim(painter)
        painter.end()

    def resizeEvent(self, event):
        self._layout()
        super().resizeEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        pos = event.position()
        cell = self._pick(pos.x(), pos.y())
        if cell != self.hover_cell:
            self.hover_cell = cell
            self.update()

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        cell = self._pick(pos.x(), pos.y())
        if cell:
            self.moveRequested.emit(cell[0], cell[1])

    def _tick_anim(self):
        if self._anim_alpha < 1.0:
            self._anim_alpha = min(1.0, self._anim_alpha + 0.14)
            self.update()
        else:
            self._anim_timer.stop()
            self._anim_cell = None
            self.update()

    def _on_theme_changed(self, _name: str):
        self._layer_key = None
        self.update()

    # ---------------- 对外接口 ----------------

    def play(self, row: int, col: int, animate: bool = True) -> bool:
        """落子；成功返回 True。"""
        player = self.game.current_player
        if not self.game.make_move(row, col):
            return False
        self.hover_cell = None
        if animate:
            self._anim_cell = (row, col, player)
            self._anim_alpha = 0.0
            self._anim_timer.start()
        self.stateChanged.emit()
        self.update()
        return True

    def undo(self) -> bool:
        if not self.game.undo_move():
            return False
        self.stateChanged.emit()
        self.update()
        return True

    def clear(self):
        self.game.reset()
        self.hover_cell = None
        self._anim_cell = None
        self._anim_timer.stop()
        self.stateChanged.emit()
        self.update()

    def show_game(self, game: GomokuGame):
        """整体替换显示的棋局（用于并发自对弈的参考局渲染）。"""
        self.game = game.clone()
        self.update()


# ===========================================================================
# 后台线程
# ===========================================================================

class MoveWorker(QThread):
    """单步 MCTS 推理。"""

    moveReady = pyqtSignal(int, int)
    failed = pyqtSignal(str)

    def __init__(self, model: GomokuNet, game: GomokuGame,
                 simulations: int = 400, device: torch.device = None,
                 add_dirichlet_noise: bool = False, temperature: float = 0.0,
                 deterministic: bool = True):
        super().__init__()
        self.model = model
        self.game = game.clone()
        self.simulations = simulations
        self.device = device or torch.device("cpu")
        # 普通对局默认不做探索噪声且确定性选点：人机对弈反映真实棋力。
        # AI vs AI 演示则按访问分布采样，避免每局完全一模一样。
        self.add_dirichlet_noise = bool(add_dirichlet_noise)
        self.temperature = float(temperature)
        self.deterministic = bool(deterministic)

    def run(self):
        try:
            mcts = MCTS(model=self.model, num_simulations=self.simulations,
                        device=self.device)
            probs, _ = mcts.search(
                self.game, temperature=self.temperature,
                add_dirichlet_noise=self.add_dirichlet_noise)
            move = get_best_move_from_probs(
                probs, self.game, deterministic=self.deterministic)
            if move and move != (-1, -1):
                self.moveReady.emit(move[0], move[1])
        except Exception as exc:  # pragma: no cover
            logger.exception("AI 推理失败")
            self.failed.emit(str(exc))


class SelfPlayWorker(QThread):
    """多局并发 AI vs AI 对弈（第 0 局作为参考局渲染到棋盘）。"""

    refMove = pyqtSignal(int, int)
    progress = pyqtSignal(int, int)
    message = pyqtSignal(str)
    completed = pyqtSignal(list)

    def __init__(self, model: GomokuNet, simulations: int = 400,
                 device: torch.device = None, num_games: int = 5):
        super().__init__()
        self.model = model
        self.simulations = simulations
        self.device = device or torch.device("cpu")
        self.num_games = num_games

    def run(self):
        all_data: List = []
        done = [0]
        lock = threading.Lock()
        move_queue: "queue.Queue[Tuple[int, int]]" = queue.Queue()

        def play_one(game_id: int) -> list:
            game = GomokuGame()
            mcts = MCTS(model=self.model, num_simulations=self.simulations,
                        device=self.device)
            game_data = []

            while not game.game_over:
                probs, _ = mcts.search(game, temperature=1.0,
                                       add_dirichlet_noise=True)
                game_data.append((game.get_state_planes(), probs, None, "self"))
                move = get_best_move_from_probs(probs, game, deterministic=False)
                if move == (-1, -1):
                    break
                game.make_move(move[0], move[1])
                if game_id == 0:
                    move_queue.put((move[0], move[1]))

            # 价值回填
            result = game.winner if game.winner else 0
            for i in range(len(game_data)):
                state, policy, _, source = game_data[i]
                if result == 0:
                    v = 0.0
                elif result == BLACK:
                    v = 1.0 if i % 2 == 0 else -1.0
                else:
                    v = -1.0 if i % 2 == 0 else 1.0
                game_data[i] = (state, policy, v, source)

            with lock:
                all_data.extend(game_data)
                done[0] += 1
                self.progress.emit(done[0], self.num_games)
            return game_data

        self.message.emit(
            f"开始 {self.num_games} 局并发对弈（参考局渲染中）...")

        with ThreadPoolExecutor(max_workers=self.num_games) as pool:
            futures = [pool.submit(play_one, i) for i in range(self.num_games)]
            while done[0] < self.num_games:
                try:
                    row, col = move_queue.get(timeout=0.08)
                    self.refMove.emit(row, col)
                except queue.Empty:
                    pass
            for f in futures:
                try:
                    f.result()
                except Exception:  # pragma: no cover
                    logger.exception("并发对弈子任务异常")

        self.message.emit(
            f"{self.num_games} 局对弈完成，共收集 {len(all_data)} 条训练数据")
        self.completed.emit(all_data)


class TrainingWorker(QThread):
    """训练后台线程：子线程跑 train_loop，本线程轮询状态并上报 GUI。"""

    status = pyqtSignal(dict)
    log = pyqtSignal(str)

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.trainer: Optional[Trainer] = None
        self._error: Optional[Exception] = None

    def run(self):
        log_handler = None
        try:
            self.trainer = Trainer(self.config)
            games_per_iter = self.config.get("training", {}).get(
                "games_per_iteration", 5)

            # 把训练器的重要日志（警告 / 错误 / 评估摘要）转发到 GUI 日志框
            emit_log = self.log.emit
            ready = threading.Event()
            ready.set()

            class _Bridge(logging.Handler):
                _KEYS = ("自动评估", "训练已停止", "恢复训练", "难度", "OOM",
                         "保存", "评估完成", "异常", "错误")

                def emit(self, record):
                    try:
                        if record.levelno < logging.WARNING:
                            msg = record.getMessage()
                            if not any(k in msg for k in self._KEYS):
                                return
                            text = msg
                        else:
                            text = record.getMessage()
                        ready.wait(timeout=1.0)
                        emit_log(("⚠️ " if record.levelno == logging.WARNING
                                  else "❌ " if record.levelno >= logging.ERROR
                                  else "") + text)
                    except Exception:
                        pass

            log_handler = _Bridge(level=logging.INFO)
            trainer_logger = logging.getLogger("trainer")
            old_level = trainer_logger.level
            if trainer_logger.level == logging.NOTSET or trainer_logger.level > logging.INFO:
                trainer_logger.setLevel(logging.INFO)
            trainer_logger.addHandler(log_handler)

            def _train():
                try:
                    self.trainer.train_loop(games_per_iteration=games_per_iter)
                except KeyboardInterrupt:
                    self.trainer.stop_reason = "stopped"
                except Exception as exc:  # pragma: no cover
                    self._error = exc
                    if not self.trainer.stop_reason:
                        self.trainer.stop_reason = f"error: {exc}"
                    if not self.trainer.last_error:
                        self.trainer.last_error = str(exc)

            bg = threading.Thread(target=_train, daemon=True)
            bg.start()

            last_step = -1
            last_games = -1
            while bg.is_alive():
                if self.trainer:
                    status = self.trainer.get_status()
                    self.status.emit(status)
                    step = status.get("global_step", 0)
                    total = status.get("total_games", 0)
                    buf = status.get("buffer_size", 0)
                    if step > last_step:
                        self.log.emit(
                            f"训练步 {step} | 经验池 {buf} | 总对弈 {total} 局")
                        last_step = step
                    if total > last_games:
                        self.log.emit(
                            f"已对弈 {total} 局 | 经验池 {buf} | 训练步 {step}")
                        last_games = total
                self.msleep(2000)

            bg.join(timeout=5)
            if self.trainer:
                self.status.emit(self.trainer.get_status())

            reason = getattr(self.trainer, "stop_reason", None) if self.trainer else None
            err_text = None
            if self._error is not None:
                err_text = str(self._error)
            elif reason and str(reason).startswith("error"):
                err_text = (getattr(self.trainer, "last_error", None)
                            or str(reason)[len("error:"):].strip())

            if err_text:
                self.log.emit(f"❌ 训练错误: {err_text}")
            elif reason == "stopped":
                self.log.emit("⏹ 训练已手动停止")
            else:
                self.log.emit(f"训练结束（原因: {reason}）")
        except Exception as exc:  # pragma: no cover
            self.log.emit(f"❌ 训练错误: {exc}")
        finally:
            if log_handler is not None:
                try:
                    logging.getLogger("trainer").removeHandler(log_handler)
                except Exception:
                    pass

    # ---- 控制 ----
    def stop(self):
        if self.trainer:
            self.trainer.stop()

    def pause(self):
        if self.trainer:
            self.trainer.pause()

    def resume(self):
        if self.trainer:
            self.trainer.resume()


# ===========================================================================
# 小组件
# ===========================================================================

class StatTile(QFrame):
    """数值 + 标题的小磁贴。"""

    def __init__(self, caption: str, value: str = "—", parent=None):
        super().__init__(parent)
        self.setObjectName("statTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 5)
        layout.setSpacing(1)
        self.value = QLabel(value)
        self.value.setProperty("role", "stat-value")
        self.value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption = QLabel(caption)
        self.caption.setProperty("role", "stat-label")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.value)
        layout.addWidget(self.caption)

    def set_value(self, text: str):
        self.value.setText(text)


# ===========================================================================
# 训练监控面板
# ===========================================================================

class TrainingConsole(QDialog):
    """训练监控面板：控制 / 硬件 / 监控 三个页面。"""

    def __init__(self, parent=None, config: Optional[dict] = None):
        super().__init__(parent)
        apply_theme()
        self.setWindowTitle("训练监控 · GomokuAI")
        self.setObjectName("dialogRoot")
        self.setMinimumSize(940, 780)

        self.config = config or {}
        self.worker: Optional[TrainingWorker] = None
        self._adjusting = False

        # 图表句柄
        self.fig = None
        self.canvas = None
        self.ax_loss = self.ax_wr = self.ax_mcts = self.ax_lr = None
        self.ax_twin = None
        self.hline_target = None

        self._load_hardware()
        self._build_ui()

        self._poll = QTimer(self)
        self._poll.setInterval(2000)
        self._poll.timeout.connect(self._poll_status)
        self._poll.start()

        register_listener(self._on_theme_changed)

    # ---------------- 硬件信息 ----------------

    def _load_hardware(self):
        try:
            self.hw_summary = get_hardware_summary()
            self.auto_config = load_hardware_config()
            self.hw_text = format_hardware_summary(self.hw_summary)
            self.auto_text = format_auto_config_summary(self.auto_config)
        except Exception:  # pragma: no cover
            self.hw_summary = {"gpu": {"available": False, "name": "未知"},
                               "gpu_tier_name": "未知"}
            self.auto_config = {}
            self.hw_text = "硬件检测失败"
            self.auto_text = "配置生成失败"

    # ---------------- 主题 ----------------

    def _sync_theme_button(self):
        self.btn_theme.setText("☀ 亮色" if is_dark() else "🌙 暗色")

    def _toggle_theme(self):
        toggle_theme()
        self._sync_theme_button()

    def _on_theme_changed(self, _name: str):
        self._sync_theme_button()
        self._restyle_charts()

    # ---------------- UI ----------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # 顶部标题栏
        header = QFrame()
        header.setObjectName("headerBar")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(18, 10, 16, 10)
        h_layout.setSpacing(10)

        logo = QLabel("◈")
        logo.setProperty("role", "logo")
        h_layout.addWidget(logo)

        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        lbl_title = QLabel("TRAINING CONSOLE")
        lbl_title.setProperty("role", "title")
        title_box.addWidget(lbl_title)
        lbl_sub = QLabel("训练监控 · 超参数 · 硬件自适应")
        lbl_sub.setProperty("role", "subtitle")
        title_box.addWidget(lbl_sub)
        h_layout.addLayout(title_box)
        h_layout.addStretch()

        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("themeToggle")
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setToolTip("切换亮色 / 暗色主题 (Ctrl+T)")
        self.btn_theme.clicked.connect(self._toggle_theme)
        h_layout.addWidget(self.btn_theme)
        self._sync_theme_button()
        root.addWidget(header)

        # 分段导航
        nav = QHBoxLayout()
        nav.setSpacing(8)
        self.pages = QStackedWidget()
        self._nav_buttons: List[QPushButton] = []
        for i, (name, page) in enumerate((
                ("训练控制", self._build_control_page()),
                ("硬件信息", self._build_hardware_page()),
                ("监控", self._build_monitor_page()))):
            btn = QPushButton(name)
            btn.setProperty("nav", "true")
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c, idx=i: self.pages.setCurrentIndex(idx))
            nav.addWidget(btn)
            self._nav_buttons.append(btn)
            self.pages.addWidget(page)
        nav.addStretch()
        root.addLayout(nav)
        self._nav_buttons[0].setChecked(True)
        root.addWidget(self.pages, 1)

        QShortcut(QKeySequence("Ctrl+T"), self).activated.connect(self._toggle_theme)

    # ---- 通用：滑块行 ----

    @staticmethod
    def _slider_row(grid: QGridLayout, row: int, title: str,
                    minimum: int, maximum: int, value: int, step: int,
                    fmt: Callable[[int], str], ticks: int = 0):
        grid.addWidget(QLabel(title), row, 0)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.setSingleStep(step)
        if ticks:
            slider.setTickInterval(ticks)
            slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        label = QLabel(fmt(value))
        label.setProperty("role", "stat-value")
        label.setMinimumWidth(84)
        label.setAlignment(Qt.AlignmentFlag.AlignRight |
                           Qt.AlignmentFlag.AlignVCenter)
        slider.valueChanged.connect(
            lambda v, f=fmt, l=label: l.setText(f(v)))
        grid.addWidget(slider, row, 1)
        grid.addWidget(label, row, 2)
        return slider, label

    # ---- 训练控制页 ----

    def _build_control_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(12)

        # 训练模式
        mode_group = QGroupBox("训练模式")
        mode_layout = QHBoxLayout(mode_group)
        mode_layout.setContentsMargins(12, 16, 12, 12)
        mode_layout.setSpacing(18)
        self.cb_self = QCheckBox("自我对弈 (self)")
        self.cb_self.setChecked(True)
        self.cb_trad = QCheckBox("传统AI对抗 (trad)")
        self.cb_trad.setChecked(True)
        self.cb_human = QCheckBox("人机对弈 (human)")
        self.cb_human.setChecked(False)
        self.cb_self.toggled.connect(lambda c: self._on_mode_toggled("self", c))
        self.cb_trad.toggled.connect(lambda c: self._on_mode_toggled("trad", c))
        self.cb_human.toggled.connect(lambda c: self._on_mode_toggled("human", c))
        mode_layout.addWidget(self.cb_self)
        mode_layout.addWidget(self.cb_trad)
        mode_layout.addWidget(self.cb_human)
        mode_layout.addStretch()
        layout.addWidget(mode_group)

        # 超参数（默认值与硬件推荐配置保持一致，避免界面/配置显示错位）
        hw_train = self.auto_config.get("training", {}) if isinstance(self.auto_config, dict) else {}
        default_batch = max(64, min(4096, int(hw_train.get("batch_size", 64))))
        default_lr = float(hw_train.get(
            "learning_rate", recommend_learning_rate(default_batch)))
        default_lr_val = max(1, min(10000, int(round(default_lr * 100000))))
        default_mcts = max(10, min(800, int(hw_train.get("num_mcts_simulations", 50))))
        default_trad_depth = max(1, min(16, int(
            hw_train.get("traditional", {}).get("initial_depth", 1))))

        param_group = QGroupBox("超参数")
        grid = QGridLayout(param_group)
        grid.setContentsMargins(12, 16, 12, 12)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)

        self.slider_lr, self.lbl_lr = self._slider_row(
            grid, 0, "学习率", 1, 10000, default_lr_val, 10,
            lambda v: f"{v / 100000:.5f}")
        self.slider_batch, self.lbl_batch = self._slider_row(
            grid, 1, "批量大小", 64, 4096, default_batch, 64, str, ticks=512)
        self.slider_mcts, self.lbl_mcts = self._slider_row(
            grid, 2, "MCTS 模拟次数", 10, 800, default_mcts, 50, str, ticks=100)
        self.slider_steps, self.lbl_steps = self._slider_row(
            grid, 3, "计划步数(不自动停)", 10000, 1000000, 500000, 10000, str,
            ticks=100000)
        self.slider_steps.setToolTip(
            "仅用于进度条与学习率调度参考；不会自动停止训练，需手动点击停止训练")
        self.slider_save, self.lbl_save = self._slider_row(
            grid, 4, "自动保存间隔", 1, 60, 5, 1, lambda v: f"{v} 分钟")
        self.slider_eval, self.lbl_eval = self._slider_row(
            grid, 5, "周期评估局数", 10, 200, 20, 10, lambda v: f"{v} 局",
            ticks=20)
        self.slider_eval.setToolTip("每隔一段时间评估 NN vs 传统AI 时跑的局数")
        self.slider_trad_depth, self.lbl_trad_depth = self._slider_row(
            grid, 6, "传统AI初始层数", 1, 16, default_trad_depth, 1, str, ticks=1)
        self.slider_trad_depth.setToolTip(
            "仅起跑/阶段切换时生效：若与上次保存的初始层数不同，会重置难度等级")
        self.slider_games, self.lbl_games = self._slider_row(
            grid, 7, "每轮对弈局数", 1, 20, 4, 1, str, ticks=2)
        self.slider_games.setToolTip(
            "每轮 self+trad 合计生成的对局总数，按采样权重拆分，固定不被自动改写")
        hw_trad = hw_train.get("traditional", {}) if isinstance(hw_train, dict) else {}
        default_min_samples = max(10, min(100, int(hw_trad.get("min_samples", 20))))
        default_games_adjust = max(1, min(50, int(hw_trad.get("games_per_adjust", 10))))
        default_window = max(20, min(500, int(hw_trad.get("win_rate_window", 100))))
        self.slider_min_samples, self.lbl_min_samples = self._slider_row(
            grid, 8, "难度最少样本数", 10, 100, default_min_samples, 5,
            lambda v: f"{v} 局", ticks=10)
        self.slider_games_adjust, self.lbl_games_adjust = self._slider_row(
            grid, 9, "难度调整间隔", 1, 50, default_games_adjust, 1,
            lambda v: f"{v} 局", ticks=5)
        self.slider_window, self.lbl_window = self._slider_row(
            grid, 10, "难度胜率窗口", 20, 500, default_window, 20,
            lambda v: f"{v} 局", ticks=50)
        default_capacity = 500000
        self.slider_capacity, self.lbl_capacity = self._slider_row(
            grid, 11, "经验池容量", 50000, 2000000, default_capacity, 50000,
            lambda v: f"{v // 1000}k", ticks=250000)
        self.slider_capacity.setToolTip(
            "经验池最大条目数；2M 条约占 9GB 内存，6GB 显卡/16GB 机器建议 300k~600k")
        layout.addWidget(param_group)

        # 采样权重
        mix_group = QGroupBox("数据采样权重（总和恒为 100%）")
        mix_grid = QGridLayout(mix_group)
        mix_grid.setContentsMargins(12, 16, 12, 12)
        mix_grid.setHorizontalSpacing(12)
        mix_grid.setVerticalSpacing(10)
        mix_grid.setColumnStretch(1, 1)
        self.slider_self, self.lbl_self = self._slider_row(
            mix_grid, 0, "Self", 0, 100, 60, 1, lambda v: f"{v}%")
        self.slider_trad, self.lbl_trad = self._slider_row(
            mix_grid, 1, "Trad", 0, 100, 30, 1, lambda v: f"{v}%")
        self.slider_human, self.lbl_human = self._slider_row(
            mix_grid, 2, "Human", 0, 100, 10, 1, lambda v: f"{v}%")
        layout.addWidget(mix_group)

        self.slider_self.valueChanged.connect(self._on_weight_self)
        self.slider_trad.valueChanged.connect(self._on_weight_trad)
        self.slider_human.valueChanged.connect(self._on_weight_human)

        # 控制按钮
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_start = QPushButton("开始训练")
        self.btn_start.setProperty("variant", "primary")
        self.btn_start.clicked.connect(self._start_training)
        self.btn_pause = QPushButton("暂停")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._pause_training)
        self.btn_stop = QPushButton("停止训练")
        self.btn_stop.setProperty("variant", "danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_training)
        self.btn_save = QPushButton("保存检查点")
        self.btn_save.clicked.connect(self._save_checkpoint)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_pause)
        btn_row.addWidget(self.btn_stop)
        btn_row.addWidget(self.btn_save)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        layout.addStretch()

        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return page

    # ---- 硬件信息页 ----

    def _build_hardware_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        hw_group = QGroupBox("硬件检测报告")
        hw_layout = QVBoxLayout(hw_group)
        hw_layout.setContentsMargins(12, 16, 12, 12)
        self.hw_view = QTextEdit()
        self.hw_view.setReadOnly(True)
        self.hw_view.setFont(QFont("Consolas", 9))
        self.hw_view.setText(self.hw_text)
        hw_layout.addWidget(self.hw_view)
        layout.addWidget(hw_group, 1)

        cfg_group = QGroupBox("自动推荐配置")
        cfg_layout = QVBoxLayout(cfg_group)
        cfg_layout.setContentsMargins(12, 16, 12, 12)
        self.cfg_view = QTextEdit()
        self.cfg_view.setReadOnly(True)
        self.cfg_view.setFont(QFont("Consolas", 9))
        self.cfg_view.setText(self.auto_text)
        cfg_layout.addWidget(self.cfg_view)
        layout.addWidget(cfg_group, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_apply = QPushButton("应用推荐配置到训练参数")
        btn_apply.setProperty("variant", "primary")
        btn_apply.clicked.connect(self._apply_hardware_config)
        btn_bench = QPushButton("运行 GPU 基准测试（约 10 秒）")
        btn_bench.clicked.connect(self._run_gpu_benchmark)
        btn_row.addWidget(btn_apply)
        btn_row.addWidget(btn_bench)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        return page

    # ---- 监控页 ----

    def _build_monitor_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.tile_step = StatTile("训练步数", "0")
        self.tile_buffer = StatTile("经验池", "0")
        self.tile_loss = StatTile("损失", "—")
        self.tile_lr = StatTile("学习率", "—")
        self.tile_wr = StatTile("胜率", "—")
        self.tile_depth = StatTile("难度", "—")
        self.tile_elo = StatTile("ELO", "—")
        for tile in (self.tile_step, self.tile_buffer, self.tile_loss,
                     self.tile_lr, self.tile_wr, self.tile_depth,
                     self.tile_elo):
            tiles.addWidget(tile)
        layout.addLayout(tiles)

        self.chart_host = QWidget()
        self.chart_host.setMinimumHeight(320)
        self.chart_host.setSizePolicy(QSizePolicy.Policy.Expanding,
                                      QSizePolicy.Policy.Expanding)
        self.chart_layout = QVBoxLayout(self.chart_host)
        self.chart_layout.setContentsMargins(0, 0, 0, 0)
        self._init_charts()
        layout.addWidget(self.chart_host, 1)

        self.progress = QProgressBar()
        self.progress.setMaximumHeight(18)
        layout.addWidget(self.progress)

        lbl_log = QLabel("训练日志")
        lbl_log.setProperty("role", "card-title")
        layout.addWidget(lbl_log)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(140)
        self.log_view.setObjectName("logText")
        layout.addWidget(self.log_view)
        return page

    # ---------------- 图表 ----------------

    def _init_charts(self):
        if not MATPLOTLIB_OK or Figure is None:
            self._add_chart_error("未安装 matplotlib，无法显示图表")
            return
        try:
            p = gui_theme.PALETTE
            self.fig = Figure(figsize=(8, 4.5), dpi=100)
            self.fig.patch.set_facecolor(p["SURFACE"])

            self.ax_loss = self.fig.add_subplot(2, 2, 1)
            self._style_ax(self.ax_loss, "损失曲线", "步数", "损失")
            self.line_total, = self.ax_loss.plot(
                [], [], p["DANGER"], lw=1.6, label="总损失")
            self.line_policy, = self.ax_loss.plot(
                [], [], p["SUCCESS"], lw=0.9, alpha=0.8, label="策略")
            self.line_value, = self.ax_loss.plot(
                [], [], p["ACCENT"], lw=0.9, alpha=0.8, label="价值")
            self.ax_loss.legend(fontsize=7, loc="upper right")
            self._add_waiting_text(self.ax_loss)

            self.ax_wr = self.fig.add_subplot(2, 2, 2)
            self._style_ax(self.ax_wr, "NN vs 传统AI 胜率", "局数", "胜率")
            self.line_wr, = self.ax_wr.plot([], [], p["ACCENT"], lw=1.6)
            self.hline_target = self.ax_wr.axhline(
                0.40, color=p["INFO"], ls="--", lw=0.9, alpha=0.7,
                label="目标40%")
            self.ax_wr.set_ylim(-0.05, 1.05)
            self.ax_wr.legend(fontsize=7, loc="upper left")
            self._add_waiting_text(self.ax_wr)

            self.ax_mcts = self.fig.add_subplot(2, 2, 3)
            self._style_ax(self.ax_mcts, "自动参数趋势", "步数", "MCTS模拟")
            self.line_mcts, = self.ax_mcts.plot(
                [], [], p["ACCENT"], lw=1.5, label="MCTS")
            self.ax_twin = self.ax_mcts.twinx()
            self.ax_twin.set_ylabel("温度", fontsize=8)
            self.line_temp, = self.ax_twin.plot(
                [], [], p["DANGER"], lw=1.0, label="温度")
            self.ax_mcts.legend(fontsize=7, loc="upper left")
            self._add_waiting_text(self.ax_mcts)

            self.ax_lr = self.fig.add_subplot(2, 2, 4)
            self._style_ax(self.ax_lr, "学习率", "步数", "LR")
            self.line_lr, = self.ax_lr.plot([], [], p["SUCCESS"], lw=1.5)
            self._add_waiting_text(self.ax_lr)

            self.fig.tight_layout(pad=1.5)

            self.canvas = FigureCanvas(self.fig)
            self.canvas.setMinimumHeight(300)
            self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,
                                      QSizePolicy.Policy.Expanding)
            self.chart_layout.addWidget(self.canvas)
            self._restyle_charts()
        except Exception as exc:  # pragma: no cover
            self.fig = None
            self.canvas = None
            self._add_chart_error(f"图表加载失败: {exc}")

    def _add_chart_error(self, message: str):
        label = QLabel(message)
        label.setProperty("role", "faint")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chart_layout.addWidget(label)

    @staticmethod
    def _style_ax(ax, title: str, xlabel: str, ylabel: str):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.set_ylabel(ylabel, fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.12, linestyle="-")

    @staticmethod
    def _add_waiting_text(ax):
        ax.text(0.5, 0.5, "等待训练数据...", transform=ax.transAxes,
                ha="center", va="center", fontsize=10, style="italic")

    @staticmethod
    def _clear_waiting_text(ax):
        for txt in list(ax.texts):
            if "等待训练数据" in txt.get_text():
                txt.remove()

    def _restyle_charts(self):
        """按当前主题重新着色已创建的图表。"""
        if self.fig is None:
            return
        p = gui_theme.PALETTE
        self.fig.patch.set_facecolor(p["SURFACE"])

        axes = [ax for ax in (self.ax_loss, self.ax_wr, self.ax_mcts,
                              self.ax_lr) if ax is not None]
        for ax in axes:
            ax.set_facecolor(p["SURFACE"])
            for spine in ax.spines.values():
                spine.set_color(p["BORDER"])
            ax.tick_params(colors=p["TEXT_FAINT"], labelsize=7)
            ax.title.set_color(p["TEXT_DIM"])
            ax.xaxis.label.set_color(p["TEXT_DIM"])
            ax.yaxis.label.set_color(p["TEXT_DIM"])
            ax.grid(True, alpha=0.12, linestyle="-")
            legend = ax.get_legend()
            if legend is not None:
                frame = legend.get_frame()
                frame.set_facecolor(p["SURFACE"])
                frame.set_edgecolor(p["BORDER"])
                for text in legend.get_texts():
                    text.set_color(p["TEXT_DIM"])
            for txt in ax.texts:
                if "等待训练数据" in txt.get_text():
                    txt.set_color(p["TEXT_FAINT"])

        if self.ax_twin is not None:
            self.ax_twin.tick_params(colors=p["DANGER"], labelsize=7)
            self.ax_twin.yaxis.label.set_color(p["DANGER"])

        for line, color in (
            (getattr(self, "line_total", None), p["DANGER"]),
            (getattr(self, "line_policy", None), p["SUCCESS"]),
            (getattr(self, "line_value", None), p["ACCENT"]),
            (getattr(self, "line_wr", None), p["ACCENT"]),
            (getattr(self, "line_mcts", None), p["ACCENT"]),
            (getattr(self, "line_temp", None), p["DANGER"]),
            (getattr(self, "line_lr", None), p["SUCCESS"]),
            (self.hline_target, p["INFO"]),
        ):
            if line is not None:
                line.set_color(color)

        if self.canvas is not None:
            self.canvas.draw_idle()

    def _update_charts(self, status: dict):
        if self.fig is None:
            return
        loss_hist = status.get("loss_history", []) or []
        wr_hist = status.get("win_rate_history", []) or []

        # 损失曲线
        if loss_hist:
            self._clear_waiting_text(self.ax_loss)
            steps = [h.get("step", 0) for h in loss_hist]
            self.line_total.set_data(
                steps, [h.get("total_loss", 0) for h in loss_hist])
            self.line_policy.set_data(
                steps, [h.get("policy_loss", 0) for h in loss_hist])
            self.line_value.set_data(
                steps, [h.get("value_loss", 0) for h in loss_hist])
            self.ax_loss.relim()
            self.ax_loss.autoscale_view()
            if len(steps) > 200:
                self.ax_loss.set_xlim(steps[-200], steps[-1])
        else:
            self.line_total.set_data([], [])
            self.line_policy.set_data([], [])
            self.line_value.set_data([], [])

        # 胜率曲线：优先画训练过程中的实时滚动胜率（每局更新）
        live_hist = status.get("trad_win_rate_history") or []
        if live_hist:
            self._clear_waiting_text(self.ax_wr)
            xs = [float(h.get("point", i + 1)) for i, h in enumerate(live_hist)]
            rates = [float(h.get("win_rate", 0.0)) for h in live_hist]
            self.line_wr.set_data(xs, rates)
            self.ax_wr.relim()
            self.ax_wr.autoscale_view()
            if len(xs) > 1:
                self.ax_wr.set_xlim(xs[0], xs[-1])
        elif wr_hist:
            self._clear_waiting_text(self.ax_wr)
            idx = list(range(len(wr_hist)))
            rates = []
            for h in wr_hist:
                if h.get("nn_win_rate") is not None:
                    v = h.get("nn_win_rate")
                elif h.get("win_rate") is not None:
                    v = h.get("win_rate")
                else:
                    v = 0.5
                rates.append(float(v))
            self.line_wr.set_data(idx, rates)
            self.ax_wr.relim()
            self.ax_wr.autoscale_view()
        else:
            self.line_wr.set_data([], [])

        # 自动参数趋势（MCTS + 温度）
        auto = status.get("auto_params", {}) or {}
        if auto:
            self._clear_waiting_text(self.ax_mcts)
            param_steps = ([h.get("step", 0) for h in loss_hist[::20]]
                           if loss_hist else [0])
            self.line_mcts.set_data(
                param_steps,
                [auto.get("mcts_simulations", 50)] * len(param_steps))
            self.line_temp.set_data(
                param_steps,
                [auto.get("temperature", 1.5)] * len(param_steps))
            self.ax_mcts.relim()
            self.ax_mcts.autoscale_view()
        else:
            self.line_mcts.set_data([], [])
            self.line_temp.set_data([], [])

        # 学习率
        if loss_hist:
            self._clear_waiting_text(self.ax_lr)
            lr_steps = [h.get("step", 0) for h in loss_hist]
            lr_vals = [h.get("learning_rate", 0) for h in loss_hist]
            if any(lr_vals):
                self.line_lr.set_data(lr_steps, lr_vals)
            else:
                self.line_lr.set_data([], [])
            self.ax_lr.relim()
            self.ax_lr.autoscale_view()
        else:
            self.line_lr.set_data([], [])

        if self.canvas is not None:
            self.canvas.draw_idle()

    # ---------------- 采样权重联动 ----------------

    def _weight_widgets(self):
        sliders = {"self": self.slider_self, "trad": self.slider_trad,
                   "human": self.slider_human}
        labels = {"self": self.lbl_self, "trad": self.lbl_trad,
                  "human": self.lbl_human}
        return sliders, labels

    def _on_mode_toggled(self, source: str, checked: bool):
        """训练模式勾选切换 → 同步对应采样权重。

        取消勾选 → 该模式权重归零，余量按原比例分给其余两项；
        勾选     → 从其余两项按比例匀出 10 给该模式。
        """
        self._adjusting = True
        sliders, labels = self._weight_widgets()
        others = [s for s in sliders if s != source]

        if not checked:
            old_val = sliders[source].value()
            sliders[source].setValue(0)
            labels[source].setText("0%")
            if old_val > 0:
                total_other = sum(sliders[s].value() for s in others)
                if total_other > 0:
                    for i, s in enumerate(others):
                        if i < len(others) - 1:
                            new_val = round(
                                sliders[s].value()
                                + old_val * (sliders[s].value() / total_other))
                        else:
                            new_val = 100 - sliders[others[0]].value()
                        new_val = max(0, min(100, new_val))
                        sliders[s].setValue(new_val)
                        labels[s].setText(f"{new_val}%")
        else:
            if sliders[source].value() == 0:
                current_others = sum(sliders[s].value() for s in others)
                if current_others > 0:
                    for i, s in enumerate(others):
                        if i < len(others) - 1:
                            new_val = max(0, round(
                                sliders[s].value() * 90 / current_others))
                        else:
                            new_val = 90 - sliders[others[0]].value()
                        new_val = max(0, min(100, new_val))
                        sliders[s].setValue(new_val)
                        labels[s].setText(f"{new_val}%")
                sliders[source].setValue(10)
                labels[source].setText("10%")

        self._adjusting = False

    def _on_weight_self(self, v: int):
        self.lbl_self.setText(f"{v}%")
        if not self._adjusting:
            self._balance_weights("self", v)

    def _on_weight_trad(self, v: int):
        self.lbl_trad.setText(f"{v}%")
        if not self._adjusting:
            self._balance_weights("trad", v)

    def _on_weight_human(self, v: int):
        self.lbl_human.setText(f"{v}%")
        if not self._adjusting:
            self._balance_weights("human", v)

    def _balance_weights(self, changed: str, new_val: int):
        """调整另两个权重滑条，使三者总和恒为 100。"""
        self._adjusting = True
        remaining = 100 - new_val
        sliders, labels = self._weight_widgets()
        others = [s for s in ("self", "trad", "human") if s != changed]
        old_sum = sum(sliders[s].value() for s in others)

        if old_sum == 0:
            for i, s in enumerate(others):
                val = remaining // 2 if i == 0 else remaining - remaining // 2
                val = max(0, min(100, val))
                sliders[s].setValue(val)
                labels[s].setText(f"{val}%")
        else:
            assigned = []
            for i, s in enumerate(others):
                if i < len(others) - 1:
                    val = max(0, min(
                        100, round(remaining * sliders[s].value() / old_sum)))
                else:
                    val = max(0, min(100, remaining - sum(assigned)))
                assigned.append(val)
                sliders[s].setValue(val)
                labels[s].setText(f"{val}%")

        self._adjusting = False

    # ---------------- 训练控制 ----------------

    def _collect_config(self) -> Optional[dict]:
        modes = []
        if self.cb_self.isChecked():
            modes.append("self")
        if self.cb_trad.isChecked():
            modes.append("trad")
        if self.cb_human.isChecked():
            modes.append("human")
        if not modes:
            QMessageBox.warning(self, "警告", "请至少选择一种训练模式")
            return None

        hw_net = self.auto_config.get("network", {})
        hw_train = self.auto_config.get("training", {})

        checked = {"self": self.cb_self.isChecked(),
                   "trad": self.cb_trad.isChecked(),
                   "human": self.cb_human.isChecked()}
        raw = {"self": self.slider_self.value() / 100.0,
               "trad": self.slider_trad.value() / 100.0,
               "human": self.slider_human.value() / 100.0}
        total = sum(raw[m] for m in checked if checked[m])
        if total > 0:
            w_self = raw["self"] / total if checked["self"] else 0.0
            w_trad = raw["trad"] / total if checked["trad"] else 0.0
            w_human = raw["human"] / total if checked["human"] else 0.0
        else:
            w_self = w_trad = w_human = 0.0

        return {
            "network": {
                "num_filters": hw_net.get("num_filters", 128),
                "num_res_blocks": hw_net.get("num_res_blocks", 7),
                "policy_channels": hw_net.get("policy_channels", 32),
                "value_channels": hw_net.get("value_channels", 32),
                "value_hidden": hw_net.get("value_hidden", 128),
            },
            "training": {
                "modes": modes,
                "learning_rate": self.slider_lr.value() / 100000.0,
                "batch_size": self.slider_batch.value(),
                "num_mcts_simulations": self.slider_mcts.value(),
                "total_steps": self.slider_steps.value(),
                "use_cuda": torch.cuda.is_available(),
                "mixed_precision": hw_train.get("mixed_precision", True),
                "gradient_accumulation_steps": hw_train.get(
                    "gradient_accumulation_steps", 1),
                "eval_interval_steps": hw_train.get("eval_interval_steps", 5000),
                "num_workers": hw_train.get("num_workers", 4),
                "model_dir": os.path.join(PROJECT_DIR, "models"),
                "log_dir": os.path.join(PROJECT_DIR, "logs"),
                "save_interval_minutes": self.slider_save.value(),
                "auto_eval_games": self.slider_eval.value(),
                "games_per_iteration": self.slider_games.value(),
                "self_play": {
                    "num_processes": hw_train.get("self_play", {}).get(
                        "num_processes", 4),
                    "mcts_simulations": self.slider_mcts.value(),
                },
                "replay_buffer": {
                    "capacity": self.slider_capacity.value(),
                    "prioritized_alpha": 0.6,
                    "prioritized_beta": 0.4,
                    "sampling_weights": {"self": w_self, "trad": w_trad,
                                         "human": w_human},
                },
                "augmentation": {
                    "enabled": hw_train.get("augmentation", {}).get(
                        "enabled", True),
                    "symmetry": True,
                },
                "traditional": {
                    "initial_depth": self.slider_trad_depth.value(),
                    "depth_range": [1, 16],
                    "games_per_adjust": self.slider_games_adjust.value(),
                    "target_win_rate": 0.40,
                    "upper_margin": 0.08,
                    "min_samples": self.slider_min_samples.value(),
                    "win_rate_window": self.slider_window.value(),
                    "adjust_step": 1,
                },
                "human": {
                    "enabled": checked["human"],
                    "temperature_for_human_moves": 0.1,
                },
            },
        }

    def _start_training(self):
        if self.worker and self.worker.isRunning():
            self._append_log("训练已在运行中")
            return

        config = self._collect_config()
        if config is None:
            return

        self.worker = TrainingWorker(config)
        self.worker.status.connect(self._update_status)
        self.worker.log.connect(self._append_log)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)

        # 训练启动后隐藏主窗口，只保留监控面板
        main_window = self.parent()
        if main_window:
            main_window.hide()

        modes = config["training"]["modes"]
        self._append_log("训练已启动...")
        self._append_log(f"模式: {modes}")
        self._append_log(
            f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
        self._append_log(
            f"MCTS模拟: {self.slider_mcts.value()}次 | "
            f"学习率: {self.slider_lr.value() / 100000:.5f} | "
            f"批量: {self.slider_batch.value()} (增强后上限 512) | "
            f"自动保存: 每{self.slider_save.value()}分钟")
        self._append_log(
            f"周期评估: 每{self.slider_eval.value()}局 | "
            f"难度参数: 最少{self.slider_min_samples.value()}局样本 / "
            f"每{self.slider_games_adjust.value()}局调整 / "
            f"窗口{self.slider_window.value()}局 | "
            f"每轮合计{self.slider_games.value()}局 | "
            f"经验池{self.slider_capacity.value() // 1000}k")

    def _pause_training(self):
        if not self.worker or not self.worker.trainer:
            return
        if not self.worker.trainer.paused:
            self.worker.pause()
            self.btn_pause.setText("恢复")
            self._append_log("训练已暂停")
        else:
            self.worker.resume()
            self.btn_pause.setText("暂停")
            self._append_log("训练已恢复")

    def _stop_training(self):
        if self.worker:
            self.worker.stop()
            self._append_log("训练正在停止...")
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

        main_window = self.parent()
        if main_window:
            main_window.show()

    def _on_worker_finished(self):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_pause.setText("暂停")
        main_window = self.parent()
        if main_window is not None:
            # 训练结束后主窗口模型还是启动时的旧模型：重新加载刚保存的模型
            if hasattr(main_window, "_load_model"):
                try:
                    main_window._load_model()
                    self._append_log("主窗口已重新加载最新训练模型")
                except Exception as exc:
                    logger.warning(f"主窗口重新加载模型失败: {exc}")
            if not main_window.isVisible():
                main_window.show()

    def _save_checkpoint(self):
        if self.worker and self.worker.trainer:
            self.worker.trainer._save_checkpoint()
            self._append_log("模型已覆盖保存")

    # ---------------- 状态刷新 ----------------

    def _append_log(self, message: str):
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_view.append(f"[{ts}] {message}")

    def _poll_status(self):
        if self.worker and self.worker.trainer:
            self._update_status(self.worker.trainer.get_status())

    def _update_status(self, status: dict):
        self.tile_step.set_value(str(status.get("global_step", 0)))
        self.tile_buffer.set_value(str(status.get("buffer_size", 0)))
        recent_total = int(status.get("trad_recent_total", 0) or 0)
        recent_wins = int(status.get("trad_recent_wins", 0) or 0)
        if recent_total > 0:
            wr = status.get("trad_win_rate")
            if wr is None:
                wr = recent_wins / recent_total
            self.tile_wr.set_value(f"{float(wr):.0%}")
            self.tile_wr.caption.setText(f"胜率 {recent_wins}/{recent_total}")
        else:
            self.tile_wr.set_value("—")
            self.tile_wr.caption.setText("胜率")
        level = status.get("trad_level", status.get("trad_depth", "-"))
        depth = status.get("trad_depth", "-")
        self.tile_depth.set_value(f"L{level}·{depth}")
        self.tile_elo.set_value(f"{status.get('elo_current', 0):.0f}")

        loss_hist = status.get("loss_history") or []
        if loss_hist:
            last = loss_hist[-1]
            self.tile_loss.set_value(f"{last.get('total_loss', 0):.3f}")
            self.tile_lr.set_value(f"{last.get('learning_rate', 0):.5f}")

        total_steps = self.slider_steps.value()
        if total_steps > 0:
            self.progress.setValue(min(
                100, int(status.get("global_step", 0) / total_steps * 100)))

        # 自动调参结果 → 同步到滑条
        auto = status.get("auto_params", {}) or {}
        auto_mcts = auto.get("mcts_simulations")
        if auto_mcts and auto_mcts != self.slider_mcts.value():
            self.slider_mcts.blockSignals(True)
            self.slider_mcts.setValue(auto_mcts)
            self.lbl_mcts.setText(str(auto_mcts))
            self.slider_mcts.blockSignals(False)

        auto_games = auto.get("games_per_iteration")
        if auto_games and auto_games != self.slider_games.value():
            self.slider_games.blockSignals(True)
            self.slider_games.setValue(auto_games)
            self.lbl_games.setText(str(auto_games))
            self.slider_games.blockSignals(False)

        trad_depth = status.get("trad_depth")
        if trad_depth and trad_depth != self.slider_trad_depth.value():
            self.slider_trad_depth.blockSignals(True)
            self.slider_trad_depth.setValue(trad_depth)
            self.lbl_trad_depth.setText(str(trad_depth))
            self.slider_trad_depth.blockSignals(False)

        self._update_charts(status)

    # ---------------- 硬件配置 ----------------

    def _apply_hardware_config(self):
        try:
            train = self.auto_config.get("training", {})
            self.slider_lr.setValue(int(round(
                train.get("learning_rate", 0.00125) * 100000)))
            self.slider_batch.setValue(int(train.get("batch_size", 64)))
            self.slider_mcts.setValue(int(train.get("num_mcts_simulations", 50)))
            trad_hw = train.get("traditional", {})
            self.slider_trad_depth.setValue(int(trad_hw.get("initial_depth", 1)))
            self.slider_min_samples.setValue(int(trad_hw.get("min_samples", 20)))
            self.slider_games_adjust.setValue(int(trad_hw.get("games_per_adjust", 10)))
            self.slider_window.setValue(int(trad_hw.get("win_rate_window", 100)))
            self.slider_eval.setValue(int(train.get("auto_eval_games", 20)))
            cpu_threads = self.auto_config.get("hardware", {}).get(
                "cpu_threads", 8)
            self.slider_games.setValue(max(2, min(10, cpu_threads // 4)))

            self._append_log("✅ 已应用硬件推荐配置参数")
            self._append_log(
                f"  Batch: {train.get('batch_size', 1024)}, "
                f"MCTS: {train.get('num_mcts_simulations', 400)}, "
                f"LR: {train.get('learning_rate', 0.02):.5f}")
        except Exception as exc:
            self._append_log(f"❌ 应用配置失败: {exc}")

    def _run_gpu_benchmark(self):
        self._append_log("开始 GPU 基准测试（约 10 秒）...")
        try:
            from hardware_auto_config import benchmark_gpu_memory
            if not torch.cuda.is_available():
                self._append_log("  没有检测到 GPU，跳过基准测试")
                return
            net = self.auto_config.get("network", {})
            train = self.auto_config.get("training", {})
            result = benchmark_gpu_memory(
                num_filters=net.get("num_filters", 128),
                num_res_blocks=net.get("num_res_blocks", 7),
                batch_size=train.get("batch_size", 1024),
            )
            if result.get("safe", False):
                self._append_log("  ✅ 基准测试完成:")
                self._append_log(
                    f"    前向推理: {result['forward_time_ms']:.2f} ms")
                self._append_log(
                    f"    显存使用: {result['memory_used_mb']:.1f} MB")
                self._append_log(
                    f"    推荐 Batch: {result['recommended_batch']}")
                self.slider_batch.setValue(result["recommended_batch"])
            else:
                self._append_log(
                    f"  ⚠️ 测试不通过: {result.get('error', '未知')}")
        except Exception as exc:
            self._append_log(f"  ❌ 基准测试失败: {exc}")

    # ---------------- 关闭 ----------------

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            event.ignore()
            self._append_log("训练仍在进行：如要结束训练，请先点击“停止训练”")
            self.show()
            self.raise_()
            return
        unregister_listener(self._on_theme_changed)
        main_window = self.parent()
        if main_window and not main_window.isVisible():
            main_window.show()
        super().closeEvent(event)


# ===========================================================================
# 主窗口
# ===========================================================================

class MainWindow(QMainWindow):
    """五子棋 AI 主窗口。"""

    MODES = ["human_black", "human_white", "ai_vs_ai", "trad_vs_nn"]

    def __init__(self):
        super().__init__()

        gpu_name = (torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else "CPU")
        hw_tier = HW_SUMMARY.get("gpu_tier_name", "未知")
        self.setWindowTitle(f"五子棋神经网络AI — {gpu_name} [{hw_tier}]")
        self.setMinimumSize(1040, 720)

        # 硬件推荐参数
        train_cfg = HW_CONFIG.get("training", {})
        self.recommended_mcts = train_cfg.get("num_mcts_simulations", 400)
        self.recommended_trad_depth = train_cfg.get(
            "traditional", {}).get("initial_depth", 1)

        # 对局状态
        self.game_mode = "human_black"
        self.training_mode = False
        self.demo_parallel_games = 3
        self._ref_game = GomokuGame()

        # AI 引擎
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu")
        self.model: Optional[GomokuNet] = None
        self.move_worker: Optional[MoveWorker] = None
        self.selfplay_worker: Optional[SelfPlayWorker] = None
        self.ai_thinking = False
        self.simulations = self.recommended_mcts
        self.traditional_ai = TraditionalAI(
            search_depth=self.recommended_trad_depth)

        self.ai_timer = QTimer(self)
        self.ai_timer.timeout.connect(self._on_timer)

        self._build_ui()
        self._load_model()
        register_listener(self._on_theme_changed)

        hw_gpu = HW_SUMMARY.get("gpu", {})
        self.status_bar.showMessage(
            f"硬件: {hw_gpu.get('name', 'CPU')} "
            f"({hw_gpu.get('total_memory_mb', 0)}MB) | "
            f"推荐MCTS: {self.recommended_mcts}次 | "
            f"推荐深度: {self.recommended_trad_depth}层")

    # ---------------- UI ----------------

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("appRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 8)
        root.setSpacing(12)

        gpu_tag = "GPU" if self.device.type == "cuda" else "CPU"
        gpu_name = HW_SUMMARY.get("gpu", {}).get("name", "CPU")
        gpu_mem = HW_SUMMARY.get("gpu", {}).get("total_memory_mb", 0)

        # ── 顶部品牌栏 ──
        header = QFrame()
        header.setObjectName("headerBar")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(18, 10, 16, 10)
        h_layout.setSpacing(10)

        logo = QLabel("◈")
        logo.setProperty("role", "logo")
        h_layout.addWidget(logo)

        brand = QVBoxLayout()
        brand.setSpacing(1)
        lbl_brand = QLabel("GOMOKU AI")
        lbl_brand.setProperty("role", "title")
        brand.addWidget(lbl_brand)
        lbl_sub = QLabel("五子棋神经网络 · AlphaZero 风格训练系统")
        lbl_sub.setProperty("role", "subtitle")
        brand.addWidget(lbl_sub)
        h_layout.addLayout(brand)
        h_layout.addStretch()

        chip_text = (f"⚡ GPU · {gpu_name} · {gpu_mem} MB"
                     if self.device.type == "cuda" else "⚡ CPU 推理模式")
        chip = QLabel(chip_text)
        chip.setProperty("role", "chip")
        h_layout.addWidget(chip)

        mcts_chip = QLabel(f"MCTS · {self.simulations}")
        mcts_chip.setProperty("role", "chip")
        h_layout.addWidget(mcts_chip)

        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("themeToggle")
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setToolTip("切换亮色 / 暗色主题 (Ctrl+T)")
        self.btn_theme.clicked.connect(self._toggle_theme)
        h_layout.addWidget(self.btn_theme)
        self._sync_theme_button()
        root.addWidget(header)

        # ── 主体：棋盘 + 右侧面板 ──
        content = QHBoxLayout()
        content.setSpacing(14)

        board_card = QFrame()
        board_card.setObjectName("boardCard")
        board_layout = QVBoxLayout(board_card)
        board_layout.setContentsMargins(12, 10, 12, 12)
        board_layout.setSpacing(0)

        hud = QHBoxLayout()
        hud.setContentsMargins(4, 0, 4, 6)
        hud.setSpacing(8)
        self.lbl_board_mode = QLabel("玩家(黑) vs AI(白)")
        self.lbl_board_mode.setProperty("role", "chip")
        hud.addWidget(self.lbl_board_mode)
        hud.addStretch()
        self.lbl_last_move = QLabel("最后一手: —")
        self.lbl_last_move.setProperty("role", "faint")
        hud.addWidget(self.lbl_last_move)
        board_layout.addLayout(hud)

        self.board = BoardView()
        self.board.moveRequested.connect(self._on_human_move)
        self.board.stateChanged.connect(self._update_info)
        board_layout.addWidget(self.board, 1)
        content.addWidget(board_card, 1)

        side = QFrame()
        side.setObjectName("sidePanel")
        side.setFixedWidth(340)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(14, 14, 14, 12)
        side_layout.setSpacing(12)

        # 回合信息卡
        turn_card = QFrame()
        turn_card.setObjectName("turnCard")
        turn_layout = QVBoxLayout(turn_card)
        turn_layout.setContentsMargins(14, 12, 14, 12)
        turn_layout.setSpacing(8)

        turn_head = QHBoxLayout()
        turn_head.setSpacing(8)
        lbl_turn_title = QLabel("当前回合")
        lbl_turn_title.setProperty("role", "card-title")
        turn_head.addWidget(lbl_turn_title)
        turn_head.addStretch()
        self.lbl_status = QLabel("等待落子")
        self.lbl_status.setProperty("role", "pill")
        self.lbl_status.setProperty("state", "idle")
        turn_head.addWidget(self.lbl_status)
        turn_layout.addLayout(turn_head)

        self.lbl_turn = QLabel("● 黑棋回合")
        self.lbl_turn.setProperty("role", "turn-text")
        turn_layout.addWidget(self.lbl_turn)

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.tile_moves = StatTile("步数", "0")
        self.tile_device = StatTile("设备", gpu_tag)
        self.tile_mcts = StatTile("MCTS", str(self.simulations))
        for tile in (self.tile_moves, self.tile_device, self.tile_mcts):
            tiles.addWidget(tile)
        turn_layout.addLayout(tiles)
        side_layout.addWidget(turn_card)

        # 对局模式
        mode_group = QGroupBox("对局模式")
        mode_layout = QVBoxLayout(mode_group)
        mode_layout.setContentsMargins(12, 16, 12, 12)
        mode_layout.setSpacing(10)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["玩家(黑) vs AI(白)", "玩家(白) vs AI(黑)",
                                "AI vs AI", "传统AI(黑) vs NN(白)"])
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        mode_layout.addWidget(self.cmb_mode)
        self.cb_training = QCheckBox("训练数据收集模式")
        self.cb_training.toggled.connect(self._on_training_mode_toggled)
        mode_layout.addWidget(self.cb_training)
        side_layout.addWidget(mode_group)

        # 操作
        ctrl_group = QGroupBox("操作")
        ctrl_layout = QGridLayout(ctrl_group)
        ctrl_layout.setContentsMargins(12, 16, 12, 12)
        ctrl_layout.setHorizontalSpacing(8)
        ctrl_layout.setVerticalSpacing(8)

        self.btn_new_game = QPushButton("新局")
        self.btn_new_game.setProperty("variant", "primary")
        self.btn_new_game.setToolTip("开始新局 (Ctrl+N)")
        self.btn_new_game.clicked.connect(self._new_game)
        ctrl_layout.addWidget(self.btn_new_game, 0, 0)

        self.btn_undo = QPushButton("悔棋")
        self.btn_undo.setToolTip("悔棋两步 (Ctrl+Z)")
        self.btn_undo.clicked.connect(self._undo_move)
        ctrl_layout.addWidget(self.btn_undo, 0, 1)

        self.btn_load_model = QPushButton("加载模型")
        self.btn_load_model.clicked.connect(self._load_model_dialog)
        ctrl_layout.addWidget(self.btn_load_model, 1, 0)

        self.btn_training_panel = QPushButton("训练面板")
        self.btn_training_panel.setProperty("variant", "success")
        self.btn_training_panel.setToolTip("打开训练监控面板 (Ctrl+Shift+T)")
        self.btn_training_panel.clicked.connect(self._open_training_panel)
        ctrl_layout.addWidget(self.btn_training_panel, 1, 1)

        self.btn_status_monitor = QPushButton("状态监控")
        self.btn_status_monitor.setToolTip("打开只读训练状态监控窗口（可同时运行后台训练）")
        self.btn_status_monitor.clicked.connect(self._open_status_monitor)
        ctrl_layout.addWidget(self.btn_status_monitor, 2, 0, 1, 2)
        side_layout.addWidget(ctrl_group)

        # 棋谱
        move_group = QGroupBox("棋谱")
        move_layout = QVBoxLayout(move_group)
        move_layout.setContentsMargins(12, 16, 12, 12)
        self.move_list = QListWidget()
        move_layout.addWidget(self.move_list)
        side_layout.addWidget(move_group, 1)

        gpu_status = "GPU (CUDA)" if self.device.type == "cuda" else "CPU"
        self.lbl_gpu_status = QLabel(
            f"🧠 {gpu_status} | {gpu_name} ({gpu_mem}MB)")
        self.lbl_gpu_status.setProperty("role", "faint")
        self.lbl_gpu_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side_layout.addWidget(self.lbl_gpu_status)

        content.addWidget(side)
        root.addLayout(content, 1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

        QShortcut(QKeySequence("Ctrl+N"), self).activated.connect(self._new_game)
        QShortcut(QKeySequence("Ctrl+Z"), self).activated.connect(self._undo_move)
        QShortcut(QKeySequence("Ctrl+T"), self).activated.connect(self._toggle_theme)
        QShortcut(QKeySequence("Ctrl+Shift+T"), self).activated.connect(
            self._open_training_panel)

    # ---------------- 主题 ----------------

    def _sync_theme_button(self):
        self.btn_theme.setText("☀ 亮色" if is_dark() else "🌙 暗色")

    def _toggle_theme(self):
        toggle_theme()
        self._sync_theme_button()

    def _on_theme_changed(self, _name: str):
        self._sync_theme_button()

    def _set_status(self, text: str, state: str = "idle"):
        """更新状态胶囊（idle / busy / done / alert）。"""
        self.lbl_status.setText(text)
        if self.lbl_status.property("state") != state:
            self.lbl_status.setProperty("state", state)
            self.lbl_status.style().unpolish(self.lbl_status)
            self.lbl_status.style().polish(self.lbl_status)

    # ---------------- 模型 ----------------

    def _new_network(self) -> GomokuNet:
        net_cfg = HW_CONFIG.get("network", {})
        return GomokuNet(
            num_filters=net_cfg.get("num_filters", 128),
            num_res_blocks=net_cfg.get("num_res_blocks", 7),
            use_se=True,
        ).to(self.device)

    def _load_model(self):
        model_path = os.path.join(PROJECT_DIR, "models", "model.pt")
        if os.path.exists(model_path):
            try:
                self.model, info = GomokuNet.load_checkpoint(
                    model_path, self.device)
                params = self.model.count_parameters()
                self.status_bar.showMessage(
                    f"模型已加载: step={info.get('step', 0)}, "
                    f"参数={params:,}, elo={info.get('elo', '-')}")
                return
            except Exception as exc:
                self.status_bar.showMessage(f"模型加载失败: {exc}，创建新模型")
                self.model = self._new_network()
                return
        self.model = self._new_network()
        net_cfg = HW_CONFIG.get("network", {})
        params = self.model.count_parameters()
        self.status_bar.showMessage(
            f"新建网络: {net_cfg.get('num_filters')}通道, "
            f"{net_cfg.get('num_res_blocks')}残差块, 参数={params:,}")

    def _load_model_dialog(self):
        default_dir = os.path.join(PROJECT_DIR, "models")
        path, _ = QFileDialog.getOpenFileName(
            self, "加载模型", default_dir, "PyTorch模型 (*.pt)")
        if not path:
            return
        try:
            self.model, info = GomokuNet.load_checkpoint(path, self.device)
            self.status_bar.showMessage(
                f"模型已加载: {path} (step={info.get('step', 0)})")
        except Exception as exc:
            QMessageBox.critical(self, "错误", f"模型加载失败: {exc}")

    # ---------------- 对局流程 ----------------

    def _new_game(self):
        self.board.clear()
        self.move_list.clear()
        self.lbl_last_move.setText("最后一手: —")
        self._update_info()
        self._start_ai_if_needed()

    def _undo_move(self):
        if self.game_mode in ("ai_vs_ai", "trad_vs_nn"):
            return  # AI 对弈不允许悔棋
        if self.game_mode in ("human_black", "human_white"):
            if len(self.board.game.move_history) >= 2:
                self.board.undo()
                self.board.undo()
                self._update_move_list()
                self._update_info()
                self._start_ai_if_needed()

    def _on_human_move(self, row: int, col: int):
        if self.ai_thinking:
            return
        game = self.board.game
        if game.game_over:
            return
        if self.game_mode in ("ai_vs_ai", "trad_vs_nn"):
            return
        if self.game_mode == "human_black" and game.current_player != BLACK:
            return
        if self.game_mode == "human_white" and game.current_player != WHITE:
            return

        if self.board.play(row, col):
            self._update_move_list()
            self._update_info()
            if not game.game_over:
                self._start_ai_if_needed()

    def _update_info(self):
        game = self.board.game
        if game.game_over:
            if game.winner == BLACK:
                self.lbl_turn.setText("● 黑棋获胜！")
            elif game.winner == WHITE:
                self.lbl_turn.setText("○ 白棋获胜！")
            else:
                self.lbl_turn.setText("平局！")
            self._set_status("对局结束", "done")
            self.ai_thinking = False
        else:
            self.lbl_turn.setText(
                "● 黑棋回合" if game.current_player == BLACK else "○ 白棋回合")
            if self.ai_thinking:
                self._set_status("AI思考中...", "busy")
            else:
                self._set_status("等待落子", "idle")
        self.tile_moves.set_value(str(len(game.move_history)))

    def _update_move_list(self):
        self.move_list.clear()
        history = self.board.game.move_history
        for i, (r, c) in enumerate(history):
            symbol = "●" if i % 2 == 0 else "○"
            coord = f"{chr(ord('A') + c)}{r + 1}"
            self.move_list.addItem(f"{i + 1:2d}. {symbol} {coord}")
        if self.move_list.count() > 0:
            self.move_list.scrollToBottom()

        if history:
            r, c = history[-1]
            self.lbl_last_move.setText(f"最后一手: {chr(ord('A') + c)}{r + 1}")
        else:
            self.lbl_last_move.setText("最后一手: —")

    def _on_mode_changed(self, index: int):
        self.game_mode = self.MODES[index]
        self.lbl_board_mode.setText(self.cmb_mode.currentText())
        self._new_game()

    def _on_training_mode_toggled(self, checked: bool):
        self.training_mode = checked
        self.status_bar.showMessage(
            "训练数据收集模式已开启" if checked else "训练数据收集模式已关闭")

    # ---------------- AI 走子 ----------------

    def _start_ai_if_needed(self):
        game = self.board.game
        if game.game_over:
            return

        # 训练数据收集模式 + AI vs AI：多局并发对弈
        if self.training_mode and self.game_mode == "ai_vs_ai":
            if not self.ai_thinking:
                self._start_selfplay()
            return

        need_ai = False
        if self.game_mode == "human_black" and game.current_player == WHITE:
            need_ai = True
        elif self.game_mode == "human_white" and game.current_player == BLACK:
            need_ai = True
        elif self.game_mode in ("ai_vs_ai", "trad_vs_nn"):
            need_ai = True

        if need_ai and not self.ai_thinking:
            self._request_ai_move()

    def _on_timer(self):
        """计时器触发：AI 走子 / 演示模式自动新局。"""
        self.ai_timer.stop()
        game = self.board.game
        if game.game_over:
            if self.game_mode in ("ai_vs_ai", "trad_vs_nn"):
                self._new_game()
            return
        self._start_ai_if_needed()

    def _request_ai_move(self):
        game = self.board.game
        if game.game_over:
            return

        # trad_vs_nn：传统 AI 走黑棋（同步，无需模型）
        if self.game_mode == "trad_vs_nn" and game.current_player == BLACK:
            self._do_traditional_move()
            return

        if self.model is None:
            return

        self.ai_thinking = True
        self._set_status("AI思考中...", "busy")
        self.status_bar.showMessage("AI思考中...")

        demo_noise = (self.game_mode == "ai_vs_ai")
        self.move_worker = MoveWorker(
            model=self.model, game=self.board.game,
            simulations=self.simulations, device=self.device,
            add_dirichlet_noise=demo_noise,
            temperature=1.0 if demo_noise else 0.0,
            deterministic=not demo_noise)
        self.move_worker.moveReady.connect(self._on_ai_move)
        self.move_worker.failed.connect(self._on_ai_failed)
        self.move_worker.finished.connect(self._on_ai_finished)
        self.move_worker.start()

    def _do_traditional_move(self):
        game = self.board.game
        move = self.traditional_ai.get_best_move(game)
        if move is None:
            return
        self.board.play(move[0], move[1])
        self._update_move_list()
        self._update_info()

        stats = self.traditional_ai.get_stats()
        engine_tag = "[C++]" if stats.get("backend") == "cpp" else "[Python]"
        self.status_bar.showMessage(
            f"传统AI L{stats.get('level', stats['depth'])}·{stats['depth']}层 "
            f"{engine_tag} → {chr(ord('A') + move[1])}{move[0] + 1} "
            f"耗时 {stats['time']:.3f}s")

        if not game.game_over:
            if self.game_mode == "trad_vs_nn":
                self.ai_timer.start(300)
        elif self.game_mode == "trad_vs_nn":
            self.status_bar.showMessage("对局结束，2秒后自动开始新局...")
            self.ai_timer.start(2000)

    def _on_ai_move(self, row: int, col: int):
        self.board.play(row, col)
        self._update_move_list()

    def _on_ai_failed(self, message: str):
        self.status_bar.showMessage(f"AI 推理错误: {message}")

    def _on_ai_finished(self):
        self.ai_thinking = False
        self.status_bar.showMessage("就绪")
        self._update_info()

        game = self.board.game
        demo_modes = ("ai_vs_ai", "trad_vs_nn")
        if not game.game_over:
            if self.game_mode in demo_modes:
                self.ai_timer.start(500)
            return

        if self.game_mode in demo_modes:
            self.status_bar.showMessage("对局结束，2秒后自动开始新局...")
            self.ai_timer.start(2000)
        elif self.game_mode in ("human_black", "human_white"):
            self._set_status("对局结束，点击新局开始", "done")

    # ---------------- 训练数据收集（并发自对弈） ----------------

    def _start_selfplay(self):
        if self.model is None:
            return
        ngames = self.demo_parallel_games
        self.ai_thinking = True
        self._set_status(f"AI训练对弈中({ngames}局并发)...", "busy")
        self.status_bar.showMessage(
            f"训练数据收集: {ngames}局并发对弈进行中...")

        self._ref_game = GomokuGame()
        self.selfplay_worker = SelfPlayWorker(
            model=self.model, simulations=self.simulations,
            device=self.device, num_games=ngames)
        self.selfplay_worker.refMove.connect(self._on_ref_move)
        self.selfplay_worker.progress.connect(self._on_selfplay_progress)
        self.selfplay_worker.message.connect(self.status_bar.showMessage)
        self.selfplay_worker.completed.connect(self._on_selfplay_done)
        self.selfplay_worker.start()

    def _on_ref_move(self, row: int, col: int):
        self._ref_game.make_move(row, col)
        self.board.show_game(self._ref_game)
        self._update_move_list()
        self._update_info()

    def _on_selfplay_progress(self, completed: int, total: int):
        self.status_bar.showMessage(
            f"训练数据收集: {completed}/{total} 局完成...")

    def _on_selfplay_done(self, all_data: list):
        self.ai_thinking = False
        self.status_bar.showMessage(
            f"训练数据收集完成: 共{len(all_data)}条经验")

        save_dir = os.path.join(PROJECT_DIR, "training_data")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(
            save_dir, f"training_data_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        try:
            states = np.array([d[0] for d in all_data], dtype=np.float32)
            policies = np.array([d[1] for d in all_data], dtype=np.float32)
            values = np.array([d[2] for d in all_data], dtype=np.float32)
            np.savez_compressed(save_path, states=states, policies=policies,
                                values=values)
            self.status_bar.showMessage(
                f"训练数据已保存: {save_path} ({len(all_data)}条) "
                f"→ 2秒后自动开始下一轮...")
        except Exception as exc:
            self.status_bar.showMessage(f"保存训练数据失败: {exc}")

        self._ref_game = GomokuGame()
        self.board.clear()
        self.move_list.clear()
        self.lbl_last_move.setText("最后一手: —")
        self._update_info()
        self._set_status(
            f"训练数据收集: 本轮{len(all_data)}条，2秒后继续...", "busy")

        if self.training_mode:
            self.ai_timer.start(2000)

    # ---------------- 训练面板 ----------------

    def _open_training_panel(self):
        panel = TrainingConsole(self)
        panel.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        panel.show()

    def _open_status_monitor(self):
        """打开只读训练状态监控窗口（不干扰后台训练进程）。"""
        try:
            from training_monitor import MonitorWindow
        except Exception as exc:
            QMessageBox.critical(self, "错误", f"无法加载训练监控面板: {exc}")
            return
        old = getattr(self, "_status_monitor", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        win = MonitorWindow(project_dir=PROJECT_DIR)
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        win.destroyed.connect(lambda *_: setattr(self, "_status_monitor", None))
        self._status_monitor = win
        win.show()


# ===========================================================================
# 入口
# ===========================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="五子棋神经网络AI")
    parser.add_argument("--mode", type=str, default="gui",
                        choices=["gui", "train", "service"],
                        help="运行模式: gui / train / service")
    parser.add_argument("--config", type=str, default="train_config.json",
                        help="训练配置文件路径")
    args = parser.parse_args()

    if args.mode == "gui":
        app = QApplication(sys.argv)
        app.setApplicationName("五子棋神经网络AI")
        apply_theme(app)  # 应用上次保存的亮 / 暗主题
        window = MainWindow()
        window.show()
        sys.exit(app.exec())

    if args.mode == "train":
        import json
        config_path = (args.config if os.path.isabs(args.config)
                       else os.path.join(PROJECT_DIR, args.config))
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        Trainer(config).train_loop()
        return

    print("请使用 train_service.py 运行后台服务")
    sys.exit(1)


if __name__ == "__main__":
    main()
