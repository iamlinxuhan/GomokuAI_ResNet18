# -*- coding: utf-8 -*-
"""五子棋 AI 训练状态监控面板（只读）。

不启动/不控制训练进程，只读取训练日志与模型目录，可安全地与后台训练同时运行。

自动兼容两种训练数据：
  - 持续自对弈版：models/selfplay/metrics.json + logs/selfplay_stdout.log
  - 旧版混合训练：logs/training.log + models/model.pt

独立运行：
    python training_monitor.py [--dir 项目目录]
GUI 内集成：由主窗口「状态监控」按钮打开。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QApplication, QAbstractItemView, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QPlainTextEdit, QProgressBar, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

HERE = Path(__file__).resolve().parent

# ---- 持续自对弈版日志 -----------------------------------------------------
RE_SP_CURRENT = re.compile(r"第\s*(\d+)\s*轮\s+(生成棋局|深度复盘|学习)\s+(\d+)/(\d+)")
RE_SP_DONE = re.compile(
    r"完成第\s*(\d+)\s*轮，本轮\s*(\d+)\s*局，(\d+)\s*条样本，策略损失\s*([\d.]+)，价值损失\s*([\d.]+)")
RE_SP_SAVED = re.compile(
    r"已保存\s*·\s*([^\s·]+)\s*·\s*(\d+)\s*局\s*·\s*(\d+)\s*步\s*·\s*最佳第\s*(\d+)\s*轮\s*·\s*每手预算\s*(\d+)")
PHASE_NAMES = {"生成棋局": "对弈采集", "深度复盘": "深度复盘", "学习": "参数更新"}

# ---- 旧版混合训练日志 -----------------------------------------------------
RE_LG_STEP = re.compile(
    r"训练步\s+(\d+)\s*\|\s*loss=([\d.]+)\s*\(p=([\d.]+),\s*v=([\d.]+)\)\s*\|\s*"
    r"batch=(\d+)\s*\((\d+)×(\d+)\)\s*\|\s*buffer=(\d+)\s*\|\s*"
    r"lr=([\d.]+),\s*warmup=(\d+)/(\d+)")
RE_LG_EVAL = re.compile(
    r"自动评估完成:\s*NN胜率=([\d.]+%)\s*\((\d+)W/(\d+)L/(\d+)D\).*?"
    r"传统AI:\s*(L\d+)\((\d+)层\)→(L\d+)\((\d+)层\)")
RE_LG_INIT = re.compile(r"初始化完成:\s*batch=(\d+),\s*effective_batch=(\d+),\s*MCTS=(\d+)")
RE_LG_PLAN = re.compile(r"计划参考步数:\s*(\d+)")
RE_LG_EVAL_PROGRESS = re.compile(
    r"评估:\s*(\d+)/(\d+)\s*\|\s*NN胜:\s*(\d+)\s*\|\s*传统AI胜:\s*(\d+)\s*\|\s*胜率:\s*([\d.]+%)")


def tail_text(path: Path, n: int = 65536) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            f.seek(max(0, size - n))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _mtime(path: Path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, creationflags=0x08000000, timeout=2.5)
        first = out.decode(errors="replace").strip().splitlines()[0]
        return [x.strip() for x in first.split(",")]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 数据采集：持续自对弈版
# ---------------------------------------------------------------------------

def _snapshot_selfplay(base: Path):
    metrics_path = base / "models" / "selfplay" / "metrics.json"
    log_path = base / "logs" / "selfplay_stdout.log"
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(metrics, list):
            metrics = []
    except Exception:
        metrics = []
    last = metrics[-1] if metrics else {}

    lines_all = [ln.strip() for ln in tail_text(log_path).splitlines() if ln.strip()]
    cur = done = saved = None
    for ln in lines_all:
        m = RE_SP_CURRENT.search(ln)
        if m:
            cur = (int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)))
        m = RE_SP_DONE.search(ln)
        if m:
            done = (int(m.group(1)), int(m.group(2)), int(m.group(3)),
                    float(m.group(4)), float(m.group(5)))
        m = RE_SP_SAVED.search(ln)
        if m:
            saved = (m.group(1), int(m.group(2)), int(m.group(3)),
                     int(m.group(4)), int(m.group(5)))

    gates = [r for r in metrics if isinstance(r, dict) and r.get("gate")]
    best_round = 72
    for r in gates:
        if r["gate"].get("passed"):
            best_round = int(r["gate"]["generation"])
    if saved:
        best_round = saved[3]

    return {
        "mode": "selfplay",
        "cur": cur, "saved": saved, "last": last, "gates": gates,
        "best_round": best_round,
        "total_games": saved[1] if saved else last.get("total_games", 0),
        "total_steps": saved[2] if saved else last.get("total_steps", 0),
        "sims": saved[4] if saved else last.get("sims", 0),
        "lines": lines_all[-400:],
        "log_age": (time.time() - _mtime(log_path)) if _mtime(log_path) else None,
        "best_mtime": _mtime(base / "models" / "selfplay" / "best.pt"),
        "log_path": log_path,
        "table_visible": True,
    }


# ---------------------------------------------------------------------------
# 数据采集：旧版混合训练
# ---------------------------------------------------------------------------

def _snapshot_legacy(base: Path):
    log_path = base / "logs" / "training.log"
    model_path = base / "models" / "model.pt"
    state_path = base / "models" / "training_state.pt"

    lines_all = [ln.strip() for ln in tail_text(log_path, 262144).splitlines() if ln.strip()]
    step = loss = ploss = vloss = None
    batch = raw_batch = aug = buffer = lr = None
    warm_cur = warm_total = warm_step = None
    eval_info = None
    eval_progress = None
    init_batch = init_eff = mcts = None
    plan_steps = None
    for ln in lines_all:
        m = RE_LG_STEP.search(ln)
        if m:
            step = int(m.group(1))
            loss, ploss, vloss = float(m.group(2)), float(m.group(3)), float(m.group(4))
            batch, raw_batch, aug = int(m.group(5)), int(m.group(6)), int(m.group(7))
            buffer = int(m.group(8))
            lr = float(m.group(9))
            warm_cur, warm_total = int(m.group(10)), int(m.group(11))
        m = RE_LG_EVAL.search(ln)
        if m:
            eval_info = {
                "win_rate": m.group(1), "wins": int(m.group(2)),
                "losses": int(m.group(3)), "draws": int(m.group(4)),
                "level_before": m.group(5), "depth_before": int(m.group(6)),
                "level_after": m.group(7), "depth_after": int(m.group(8)),
            }
        m = RE_LG_EVAL_PROGRESS.search(ln)
        if m:
            eval_progress = (int(m.group(1)), int(m.group(2)),
                             int(m.group(3)), int(m.group(4)), m.group(5))
        m = RE_LG_INIT.search(ln)
        if m:
            init_batch, init_eff, mcts = int(m.group(1)), int(m.group(2)), int(m.group(3))
        m = RE_LG_PLAN.search(ln)
        if m:
            plan_steps = int(m.group(1))

    return {
        "mode": "legacy",
        "step": step, "loss": loss, "ploss": ploss, "vloss": vloss,
        "batch": batch or init_batch, "raw_batch": raw_batch, "aug": aug,
        "buffer": buffer, "lr": lr,
        "warm_cur": warm_cur if warm_cur is not None else warm_step,
        "warm_total": warm_total,
        "eval": eval_info, "eval_progress": eval_progress,
        "mcts": mcts, "plan_steps": plan_steps,
        "lines": lines_all[-400:],
        "log_age": (time.time() - _mtime(log_path)) if _mtime(log_path) else None,
        "model_mtime": _mtime(model_path),
        "state_mtime": _mtime(state_path),
        "log_path": log_path,
        "table_visible": False,
    }


def snapshot(project_dir: Path):
    base = Path(project_dir)
    sp_metrics = base / "models" / "selfplay" / "metrics.json"
    sp_log = base / "logs" / "selfplay_stdout.log"
    if sp_metrics.exists() or sp_log.exists():
        return _snapshot_selfplay(base)
    return _snapshot_legacy(base)


class Tile(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("tile")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 9, 14, 9)
        lay.setSpacing(1)
        self.title = QLabel(title)
        self.title.setObjectName("tileTitle")
        self.value = QLabel("—")
        self.value.setObjectName("tileValue")
        self.cap = QLabel("")
        self.cap.setObjectName("tileCap")
        lay.addWidget(self.title)
        lay.addWidget(self.value)
        lay.addWidget(self.cap)

    def set_title(self, title: str):
        self.title.setText(title)

    def set(self, value: str, cap: str = ""):
        self.value.setText(value)
        self.cap.setText(cap)


class MonitorWindow(QWidget):
    def __init__(self, project_dir=None):
        super().__init__()
        self.project_dir = Path(project_dir).resolve() if project_dir else HERE
        self.setWindowTitle("GomokuAI 训练状态监控（只读）")
        self.resize(1080, 820)
        self.setMinimumSize(860, 640)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 10)
        root.setSpacing(10)

        head = QHBoxLayout()
        title = QLabel("训练状态监控")
        title.setObjectName("title")
        head.addWidget(title)
        self.lbl_meta = QLabel(f"项目目录：{self.project_dir}")
        self.lbl_meta.setObjectName("footer")
        head.addSpacing(14)
        head.addWidget(self.lbl_meta)
        head.addStretch()
        self.lbl_status = QLabel("读取中…")
        self.lbl_status.setObjectName("chip")
        head.addWidget(self.lbl_status)
        root.addLayout(head)

        # 第一排：训练进度
        row1 = QHBoxLayout()
        self.t_round = Tile("当前轮次")
        self.t_phase = Tile("当前阶段")
        self.t_games = Tile("累计对局")
        self.t_steps = Tile("累计参数更新")
        self.t_best = Tile("最佳模型轮次")
        self.t_sims = Tile("每手 MCTS 预算")
        for t in (self.t_round, self.t_phase, self.t_games, self.t_steps, self.t_best, self.t_sims):
            row1.addWidget(t, 1)
        root.addLayout(row1)

        # 进度条
        prog_box = QFrame()
        prog_box.setObjectName("panel")
        pl = QVBoxLayout(prog_box)
        pl.setContentsMargins(14, 8, 14, 10)
        pl.setSpacing(5)
        self.lbl_prog = QLabel("当前阶段进度")
        self.lbl_prog.setObjectName("section")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setTextVisible(True)
        pl.addWidget(self.lbl_prog)
        pl.addWidget(self.bar)
        root.addWidget(prog_box)

        # 第二排：上一轮统计
        row2 = QHBoxLayout()
        self.t_lr = Tile("学习率")
        self.t_ploss = Tile("策略损失 Policy Loss")
        self.t_vloss = Tile("价值损失 Value Loss")
        self.t_pos = Tile("上一轮样本数")
        for t in (self.t_lr, self.t_ploss, self.t_vloss, self.t_pos):
            row2.addWidget(t, 1)
        root.addLayout(row2)

        # 第三排：GPU
        row3 = QHBoxLayout()
        self.t_gpu_util = Tile("GPU 利用率")
        self.t_gpu_mem = Tile("显存占用")
        self.t_gpu_temp = Tile("GPU 温度")
        self.t_gpu_power = Tile("GPU 功耗")
        for t in (self.t_gpu_util, self.t_gpu_mem, self.t_gpu_temp, self.t_gpu_power):
            row3.addWidget(t, 1)
        root.addLayout(row3)

        # 考核记录（仅自对弈版有）
        self.gate_box = QFrame()
        self.gate_box.setObjectName("panel")
        gl = QVBoxLayout(self.gate_box)
        gl.setContentsMargins(14, 8, 14, 10)
        gl.setSpacing(6)
        lbl_gate = QLabel("最近晋级考核（候选 vs 当前最佳）")
        lbl_gate.setObjectName("section")
        gl.addWidget(lbl_gate)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["轮次", "对手", "纯网络得分", "带搜索得分", "结果", "详情（胜/负/和）"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(170)
        gl.addWidget(self.table)
        root.addWidget(self.gate_box)

        # 日志
        log_box = QFrame()
        log_box.setObjectName("panel")
        ll = QVBoxLayout(log_box)
        ll.setContentsMargins(14, 8, 14, 10)
        ll.setSpacing(6)
        self.lbl_log = QLabel("训练日志（实时）")
        self.lbl_log.setObjectName("section")
        ll.addWidget(self.lbl_log)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        self.log_view.setFont(QFont("Consolas", 9))
        ll.addWidget(self.log_view, 1)
        root.addWidget(log_box, 1)

        self.footer = QLabel("")
        self.footer.setObjectName("footer")
        root.addWidget(self.footer)

        self._last_log = None
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    # ------------------------------------------------------------------
    def _refresh_selfplay(self, s):
        for t, title in ((self.t_round, "当前轮次"), (self.t_phase, "当前阶段"),
                         (self.t_games, "累计对局"), (self.t_steps, "累计参数更新"),
                         (self.t_best, "最佳模型轮次"), (self.t_sims, "每手 MCTS 预算"),
                         (self.t_lr, "学习率"), (self.t_ploss, "策略损失 Policy Loss"),
                         (self.t_vloss, "价值损失 Value Loss"), (self.t_pos, "上一轮样本数")):
            t.set_title(title)
        self.gate_box.setVisible(True)
        self.lbl_log.setText("训练日志（实时）")

        cur = s["cur"]
        last = s["last"]
        if cur:
            gen, phase, done, goal = cur
            self.t_round.set(f"第 {gen} 轮", "当前正在运行")
            self.t_phase.set(PHASE_NAMES.get(phase, phase), f"{done} / {goal}")
            self.lbl_prog.setText(f"当前阶段：第 {gen} 轮 · {PHASE_NAMES.get(phase, phase)}  {done}/{goal}")
            pct = int(done * 1000 / max(1, goal))
            self.bar.setValue(pct)
            self.bar.setFormat(f"{pct / 10:.1f}%（{done}/{goal}）")
        else:
            self.t_round.set("—", "等待新日志…")
            self.t_phase.set("—")
            self.bar.setValue(0)
            self.bar.setFormat("—")

        self.t_games.set(f"{s['total_games']:,}", "自对弈累计完局数")
        self.t_steps.set(f"{s['total_steps']:,}", "累计参数更新步数")
        self.t_best.set(f"第 {s['best_round']} 轮", "通过换色考核的最佳模型")
        self.t_sims.set(str(s["sims"] or "—"), "每步落子搜索模拟次数")

        if last:
            self.t_lr.set(f"{last.get('lr', 0):.6f}", "当前基础学习率")
            self.t_ploss.set(f"{last.get('policy_loss', 0):.3f}", "上一轮平均值")
            self.t_vloss.set(f"{last.get('value_loss', 0):.3f}", "上一轮平均值")
            self.t_pos.set(f"{last.get('positions', 0):,}", f"第 {last.get('generation', '?')} 轮")
        else:
            for t in (self.t_lr, self.t_ploss, self.t_vloss, self.t_pos):
                t.set("—")

        gates = s["gates"][-8:][::-1]
        self.table.setRowCount(len(gates))
        for i, rec in enumerate(gates):
            g = rec["gate"]
            pol, srch = g["policy"], g["search"]
            stats = pol["stats"]["all"]
            detail = (f"纯 {stats['W']}/{stats['L']}/{stats['D']} · "
                      f"搜 {srch['stats']['all']['W']}/{srch['stats']['all']['L']}/{srch['stats']['all']['D']}")
            vals = [
                str(g["generation"]), f"第 {g.get('opponent', '?')} 轮",
                f"{pol['score'] * 100:.1f}%", f"{srch['score'] * 100:.1f}%",
                "晋级" if g.get("passed") else ("回退" if g.get("rollback") else "保留"),
                detail,
            ]
            for c, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 4:
                    item.setForeground(QColor("#4fe3b0") if g.get("passed") else QColor("#9db3c4"))
                self.table.setItem(i, c, item)

        best_mtime = s["best_mtime"]
        bm = time.strftime("%H:%M:%S", time.localtime(best_mtime)) if best_mtime else "—"
        self.footer.setText(
            f"模型目录：{self.project_dir / 'models' / 'selfplay'}   ·   "
            f"best.pt 更新于 {bm}（第 {s['best_round']} 轮）   ·   数据：metrics.json + selfplay_stdout.log")

    # ------------------------------------------------------------------
    def _refresh_legacy(self, s):
        self.gate_box.setVisible(False)
        self.lbl_log.setText(f"训练日志（实时）  {s['log_path']}")
        for t, title in ((self.t_round, "最新训练步"),
                         (self.t_phase, "当前阶段"),
                         (self.t_games, "经验池样本"),
                         (self.t_steps, "Batch"),
                         (self.t_best, "训练配置"),
                         (self.t_sims, "模型更新时间"),
                         (self.t_lr, "学习率"),
                         (self.t_ploss, "策略损失 Policy Loss"),
                         (self.t_vloss, "价值损失 Value Loss"),
                         (self.t_pos, "最近自动评估胜率")):
            t.set_title(title)

        if s["step"] is not None:
            self.t_round.set(f"{s['step']:,}", f"计划参考 {s['plan_steps']:,} 步" if s["plan_steps"] else "")
            self.lbl_prog.setText(f"训练进度（参考）：{s['step']:,} / {s['plan_steps']:,}" if s["plan_steps"] else f"最新训练步 {s['step']:,}")
            if s["plan_steps"]:
                pct = int(min(1.0, s["step"] / max(1, s["plan_steps"])) * 1000)
                self.bar.setValue(pct)
                self.bar.setFormat(f"{pct / 10:.1f}%（{s['step']:,}/{s['plan_steps']:,}）")
            else:
                self.bar.setValue(0)
                self.bar.setFormat("—")
        else:
            self.t_round.set("—", "日志中还没有训练步")
            self.lbl_prog.setText("等待训练日志…")
            self.bar.setValue(0)
            self.bar.setFormat("—")

        if s["warm_total"]:
            phase = "学习率预热" if s["warm_cur"] < s["warm_total"] else "训练中"
            self.t_phase.set(phase, f"warmup {s['warm_cur']}/{s['warm_total']}")
        else:
            self.t_phase.set("—")
        self.t_games.set(f"{s['buffer']:,}" if s["buffer"] is not None else "—", "经验回放池样本数")
        if s["batch"] is not None:
            cap = f"{s['raw_batch']}×{s['aug']}（增强后）" if s["raw_batch"] and s["aug"] else "单步训练样本"
            self.t_steps.set(f"{s['batch']:,}", cap)
        else:
            self.t_steps.set("—")
        self.t_best.set(f"MCTS {s['mcts']}" if s["mcts"] else "—", "每步搜索模拟次数")
        mm = s.get("model_mtime")
        self.t_sims.set(time.strftime("%H:%M:%S", time.localtime(mm)) if mm else "—",
                        "models/model.pt 最后保存")

        if s["lr"] is not None:
            self.t_lr.set(f"{s['lr']:.6f}", "当前学习率")
            self.t_ploss.set(f"{s['ploss']:.4f}", "最近一步")
            self.t_vloss.set(f"{s['vloss']:.4f}", "最近一步")
        else:
            for t in (self.t_lr, self.t_ploss, self.t_vloss):
                t.set("—")

        ev = s.get("eval")
        if ev:
            self.t_pos.set(ev["win_rate"], f"{ev['wins']}W/{ev['losses']}L/{ev['draws']}D · 传统AI {ev['level_before']}")
        elif s.get("eval_progress"):
            i, n, w, l, wr = s["eval_progress"]
            self.t_pos.set(wr, f"评估中 {i}/{n}（NN {w} 胜 / 传统AI {l} 胜）")
        else:
            self.t_pos.set("—")

        self.footer.setText(
            f"模型文件：{self.project_dir / 'models' / 'model.pt'}   ·   "
            f"日志：{s['log_path']}   ·   只读监控，不影响训练")

    # ------------------------------------------------------------------
    def refresh(self):
        try:
            s = snapshot(self.project_dir)
        except Exception as exc:  # 监控面板自身不能影响训练
            self.lbl_status.setText(f"读取失败: {exc}")
            return

        if s["mode"] == "selfplay":
            self._refresh_selfplay(s)
        else:
            self._refresh_legacy(s)

        gpu = gpu_info()
        if gpu and len(gpu) >= 5:
            try:
                used = float(gpu[1]) / 1024.0
                total = float(gpu[2]) / 1024.0
                self.t_gpu_util.set(f"{int(float(gpu[0]))}%", "NVIDIA GPU")
                self.t_gpu_mem.set(f"{used:.1f} / {total:.1f} GB", "显存占用")
                self.t_gpu_temp.set(f"{gpu[3]} ℃", "GPU 温度")
                self.t_gpu_power.set(f"{gpu[4]} W", "GPU 功耗")
            except Exception:
                pass
        else:
            for t in (self.t_gpu_util, self.t_gpu_mem, self.t_gpu_temp, self.t_gpu_power):
                t.set("N/A")

        tail = "\n".join(s["lines"][-80:])
        if tail != self._last_log:
            self._last_log = tail
            self.log_view.setPlainText(tail)
            sb = self.log_view.verticalScrollBar()
            sb.setValue(sb.maximum())

        age = s["log_age"]
        if age is None:
            status = "未找到训练日志"
        elif age < 30:
            status = f"训练运行中 · 日志 {age:.0f}s 前更新"
        else:
            status = f"训练未运行 / 已空闲 · 日志 {age:.0f}s 前更新"
        self.lbl_status.setText(status)


STYLE = """
QWidget { background: #0e1821; color: #dbe7ee; font-family: "Microsoft YaHei UI", "Segoe UI"; font-size: 13px; }
QLabel#title { font-size: 20px; font-weight: 700; color: #63e6c4; }
QLabel#chip { background: #17382f; color: #6ff2cf; border-radius: 10px; padding: 4px 12px; }
QLabel#section { color: #8fa8ba; font-size: 12px; font-weight: 600; }
QLabel#footer { color: #7890a1; font-size: 11px; }
QFrame#tile { background: #152330; border: 1px solid #23384a; border-radius: 10px; }
QLabel#tileTitle { color: #8098aa; font-size: 12px; }
QLabel#tileValue { color: #5fe3c3; font-size: 21px; font-weight: 700; }
QLabel#tileCap { color: #7f97a9; font-size: 11px; }
QFrame#panel { background: #111d27; border: 1px solid #23384a; border-radius: 10px; }
QProgressBar { border: 1px solid #23384a; border-radius: 7px; background: #0a1218; text-align: center; color: #dbe7ee; min-height: 20px; }
QProgressBar::chunk { background: #2fc09c; border-radius: 6px; }
QTableWidget { background: #0e1821; alternate-background-color: #111f2a; gridline-color: #1c2e3d; border: none; }
QHeaderView::section { background: #152330; color: #8fa8ba; border: none; padding: 4px; font-weight: 600; }
QPlainTextEdit { background: #0a1218; color: #b8cfde; border: 1px solid #23384a; border-radius: 6px; padding: 4px; }
"""


def main():
    project_dir = HERE
    if "--dir" in sys.argv:
        i = sys.argv.index("--dir")
        if i + 1 < len(sys.argv):
            project_dir = Path(sys.argv[i + 1]).resolve()
    if "--once" in sys.argv:
        s = snapshot(project_dir)
        if s["mode"] == "selfplay":
            print("mode=selfplay")
            print({k: s[k] for k in ("cur", "saved", "best_round", "total_games", "total_steps", "sims")})
            print("last:", {k: s["last"].get(k) for k in ("generation", "lr", "policy_loss", "value_loss", "positions")})
            print("gates:", [(r["gate"]["generation"], r["gate"]["policy"]["score"],
                               r["gate"]["search"]["score"], r["gate"]["passed"]) for r in s["gates"][-4:]])
        else:
            print("mode=legacy")
            print({k: s.get(k) for k in ("step", "loss", "ploss", "vloss", "batch", "raw_batch",
                                         "aug", "buffer", "lr", "warm_cur", "warm_total", "mcts",
                                         "plan_steps", "eval")})
        return
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = MonitorWindow(project_dir)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
