"""
传统 AI 动态难度配置（C++ 引擎版）
====================================

C++ 引擎没有内置难度表，所有搜索参数由 Python 侧随每次请求下发。这里把
“难度等级”映射成一组搜索参数，**以搜索层数（max_depth）为主轴**：

  等级 1  → max_depth=1, qply=0, vcf_budget=0, time_limit=0.05s
  等级 2  → max_depth=2, qply=2, vcf_budget=0, time_limit=0.15s
  ...
  等级越高 → 层数越深、静态搜索层数越多、VCF 预算越大

等级 1 是可降低限度的最低值：C++ 侧 ``max_depth`` 下限就是 1 层，同时关闭
VCF 与静止搜索，只做“落一子 + 静态评估”的一层搜索，比 C++ 引擎自带的
“新手”档（2 层 + 2 层静止搜索）还要弱。
"""

from __future__ import annotations

from typing import Dict

#: 目标胜率：神经网络 vs 传统 AI 的动态平衡点
DEFAULT_TARGET_WIN_RATE = 0.40

#: 可降低限度的最低等级
MIN_LEVEL = 1

#: 等级上限（与 C++ 引擎 MAX_PLY 的实用范围一致）
MAX_LEVEL = 16

#: 等级 → 搜索参数。层数就是等级本身，其余参数随层数阶梯式变化。
_PROFILE_TABLE: Dict[int, dict] = {
    1:  dict(time_limit=0.05, vcf_budget=0.00, qply=0, enhance=False, name="1层·极简"),
    2:  dict(time_limit=0.15, vcf_budget=0.00, qply=2, enhance=False, name="2层·入门"),
    3:  dict(time_limit=0.30, vcf_budget=0.00, qply=4, enhance=False, name="3层·初级"),
    4:  dict(time_limit=0.50, vcf_budget=0.10, qply=4, enhance=False, name="4层·初级+"),
    5:  dict(time_limit=0.80, vcf_budget=0.20, qply=4, enhance=False, name="5层·中级-"),
    6:  dict(time_limit=1.20, vcf_budget=0.30, qply=6, enhance=False, name="6层·中级"),
    7:  dict(time_limit=1.80, vcf_budget=0.40, qply=6, enhance=False, name="7层·中级+"),
    8:  dict(time_limit=2.50, vcf_budget=0.50, qply=8, enhance=False, name="8层·高级-"),
    9:  dict(time_limit=3.00, vcf_budget=0.60, qply=8, enhance=False, name="9层·高级"),
    10: dict(time_limit=4.00, vcf_budget=0.80, qply=8, enhance=False, name="10层·高级+"),
    11: dict(time_limit=5.00, vcf_budget=1.00, qply=10, enhance=False, name="11层·专家"),
    12: dict(time_limit=6.00, vcf_budget=1.20, qply=10, enhance=False, name="12层·专家+"),
    13: dict(time_limit=7.00, vcf_budget=1.50, qply=10, enhance=True, name="13层·大师-"),
    14: dict(time_limit=8.00, vcf_budget=1.80, qply=12, enhance=True, name="14层·大师"),
    15: dict(time_limit=10.0, vcf_budget=2.00, qply=12, enhance=True, name="15层·宗师-"),
    16: dict(time_limit=12.0, vcf_budget=2.50, qply=12, enhance=True, name="16层·宗师"),
}


def clamp_level(level: int) -> int:
    return max(MIN_LEVEL, min(MAX_LEVEL, int(level)))


def profile_for_level(level: int) -> dict:
    """返回某等级的完整搜索配置（可直接传给 TraditionalAI / C++ 引擎）。"""
    lvl = clamp_level(level)
    base = _PROFILE_TABLE[lvl]
    return {
        "level": lvl,
        "name": base["name"],
        "max_depth": lvl,
        "time_limit": float(base["time_limit"]),
        "vcf_budget": float(base["vcf_budget"]),
        "qply": int(base["qply"]),
        "enhance": bool(base["enhance"]),
        "bias": None,
    }


def profile_summary(cfg: dict) -> str:
    """给日志 / UI 用的一行摘要。"""
    return (
        f"L{cfg.get('level', '?')} {cfg.get('name', '')} "
        f"(层数={cfg.get('max_depth', '?')}, "
        f"时限={cfg.get('time_limit', 0):.2f}s, "
        f"VCF={cfg.get('vcf_budget', 0):.2f}s, "
        f"qply={cfg.get('qply', 0)})"
    )
