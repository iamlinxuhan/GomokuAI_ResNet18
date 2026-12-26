"""
=============================================================================
训练系统模块 v2.0 — 硬件感知 + 优先经验回放 + 数据增强
=============================================================================

v2.0 优化要点：
  1. 【硬件感知初始化】自动检测 GPU/CPU，使用 hardware_auto_config 推荐参数
  2. 【优先经验回放】根据 TD-error 进行优先级采样，加速收敛
  3. 【数据增强集成】训练时自动应用 8 种对称变换
  4. 【梯度累积】支持更大有效 batch_size，减少显存压力
  5. 【学习率热重启】Cosine Annealing with Warm Restarts
  6. 【自适应参数强化】结合硬件信息和训练状态智能调参
  7. 【混合精度优化】根据 GPU Tensor Cores 自动适配 AMP 策略

适配您的戴尔 G16 (i7-12700H + RTX 3060 6GB)，充分发挥硬件潜力。
"""

import os
import gc
import time
import math
import json
import random
import logging
import threading
import multiprocessing as mp
from collections import deque
from typing import Tuple, List, Optional, Dict, Any, Union
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler

from game import GomokuGame, BOARD_SIZE, BLACK, WHITE, EMPTY
from network import GomokuNet
from mcts import MCTS, get_best_move_from_probs
from traditional_ai import TraditionalAI
from traditional_difficulty import (
    DEFAULT_TARGET_WIN_RATE,
    MIN_LEVEL,
    MAX_LEVEL,
    clamp_level,
    profile_for_level,
    profile_summary,
)

# 项目根目录
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

logger = logging.getLogger(__name__)


# ============================================================================
# 经验回放池 v2.0 — 支持优先经验回放 (Prioritized Experience Replay)
# ============================================================================

@dataclass
class Experience:
    """单条经验数据"""
    state: np.ndarray          # (4, 15, 15)
    policy_target: np.ndarray  # (225,) 策略目标
    value_target: float        # 价值目标 [-1, 1]
    source: str                # 来源: 'self', 'trad', 'human'
    priority: float = 1.0      # 采样优先级（PER 用）


class _SumTree:
    """优先级线段树：O(log N) 更新与按权重采样。"""

    def __init__(self, capacity: int):
        n = 1
        while n < max(1, int(capacity)):
            n <<= 1
        self.n = n
        self.capacity = max(1, int(capacity))
        self.tree = np.zeros(2 * n, dtype=np.float64)

    def update(self, pos: int, value: float) -> None:
        pos = int(pos)
        if pos < 0 or pos >= self.capacity:
            return
        i = self.n + pos
        self.tree[i] = max(0.0, float(value))
        i >>= 1
        tree = self.tree
        while i:
            tree[i] = tree[i << 1] + tree[(i << 1) | 1]
            i >>= 1

    def get(self, pos: int) -> float:
        return float(self.tree[self.n + int(pos)])

    def total(self) -> float:
        return float(self.tree[1])

    def find(self, value: float) -> int:
        """返回前缀和第一个大于 value 的叶子位置。"""
        tree = self.tree
        total = tree[1]
        if total <= 0:
            return -1
        if value < 0:
            value = 0.0
        elif value >= total:
            value = total * (1.0 - 1e-12)
        i = 1
        n = self.n
        while i < n:
            left = i << 1
            if value < tree[left]:
                i = left
            else:
                value -= tree[left]
                i = left | 1
        pos = i - n
        if pos >= self.capacity:
            return -1
        return int(pos)

    def rebuild(self, leaf_values: np.ndarray) -> None:
        """用按位置排列的叶子权重重建整棵树。"""
        n = self.n
        self.tree[:] = 0.0
        if len(leaf_values) > 0:
            m = min(len(leaf_values), n)
            self.tree[n:n + m] = leaf_values[:m]
            if n > 1:
                i = n >> 1
                while i >= 1:
                    self.tree[i:2 * i] = (self.tree[2 * i:4 * i:2] +
                                          self.tree[2 * i + 1:4 * i:2])
                    i >>= 1


class _BufferView:
    """把环形存储暴露成按逻辑顺序（旧→新）可索引的只读视图（兼容旧 .buffer 接口）。"""

    def __init__(self, rb: 'ReplayBuffer'):
        self._rb = rb

    def __len__(self) -> int:
        return self._rb._size

    def __iter__(self):
        for i in range(self._rb._size):
            yield self._rb._get_logical(i)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self._rb._get_logical(i)
                    for i in range(*idx.indices(self._rb._size))]
        if idx < 0:
            idx += self._rb._size
        if 0 <= idx < self._rb._size:
            return self._rb._get_logical(int(idx))
        raise IndexError(idx)


_SOURCE_TO_ID = {'self': 0, 'trad': 1, 'human': 2}
_ID_TO_SOURCE = ['self', 'trad', 'human', 'other']


class ReplayBuffer:
    """
    经验回放池 v3.0 — 真正的 Prioritized Experience Replay。

    完整实现：
      - 环形存储，容量固定，O(log N) SumTree 按优先级加权随机采样；
      - 有效权重 = 来源采样权重 × priority^alpha，同时满足多来源混合与 PER；
      - 无放回采样，避免同一批内重复样本；
      - 返回重要性采样（IS）权重用于损失加权；
      - 优先级的更新基于**每条样本自己的 TD-error**；
      - 保存/加载使用 numpy 数组而非 Python 对象，速度与体积大幅改善。
    """

    def __init__(self, capacity: int = 2000000, sampling_weights: Dict[str, float] = None,
                 prioritized_alpha: float = 0.6, prioritized_beta: float = 0.4):
        self.capacity = max(1, int(capacity))
        self._store: List[Optional[Experience]] = [None] * self.capacity
        self._write = 0
        self._size = 0
        self.lock = threading.RLock()
        self.buffer = _BufferView(self)
        self.sampling_weights = dict(
            sampling_weights or {'self': 0.6, 'trad': 0.3, 'human': 0.1})

        self.prioritized_alpha = float(prioritized_alpha)
        self.prioritized_beta = float(prioritized_beta)
        self._max_priority = 1.0

        self.source_counts: Dict[str, int] = {'self': 0, 'trad': 0, 'human': 0}
        self._tree = _SumTree(self.capacity)

    # ---- 索引映射（环形缓冲） ----

    def _start_pos(self) -> int:
        return (self._write - self._size) % self.capacity

    def _logical_to_pos(self, i: int) -> int:
        return (self._start_pos() + int(i)) % self.capacity

    def _pos_to_logical(self, pos: int) -> int:
        return (int(pos) - self._start_pos()) % self.capacity

    def _get_logical(self, i: int) -> Optional[Experience]:
        return self._store[self._logical_to_pos(i)]

    def _weight_of(self, exp: Experience) -> float:
        sw = float(self.sampling_weights.get(exp.source, 0.0))
        if sw <= 0.0:
            return 0.0
        pr = max(float(exp.priority), 1e-8)
        if self.prioritized_alpha > 0:
            return sw * (pr ** self.prioritized_alpha)
        return sw

    # ---- 写入 ----

    def _append_locked(self, exp: Experience) -> int:
        pos = self._write
        if self._size == self.capacity:
            old = self._store[pos]
            if old is not None and old.source in self.source_counts:
                self.source_counts[old.source] -= 1
        else:
            self._size += 1
        self._store[pos] = exp
        self._write = (pos + 1) % self.capacity
        if exp.source in self.source_counts:
            self.source_counts[exp.source] += 1
        if exp.priority > self._max_priority:
            self._max_priority = exp.priority
        self._tree.update(pos, self._weight_of(exp))
        return pos

    def add(self, state: np.ndarray, policy_target: np.ndarray,
            value_target: float, source: str, priority: float = None):
        """添加经验数据（带优先级）。"""
        with self.lock:
            if priority is None:
                priority = self._max_priority
            exp = Experience(
                state=np.asarray(state, dtype=np.float32).copy(),
                policy_target=np.asarray(policy_target, dtype=np.float32).copy(),
                value_target=float(value_target),
                source=source,
                priority=float(priority),
            )
            self._append_locked(exp)

    def add_batch(self, experiences: List[Tuple[np.ndarray, np.ndarray, float, str]]):
        """批量添加经验。"""
        with self.lock:
            for state, policy, value, source in experiences:
                exp = Experience(
                    state=np.asarray(state, dtype=np.float32).copy(),
                    policy_target=np.asarray(policy, dtype=np.float32).copy(),
                    value_target=float(value),
                    source=source,
                    priority=self._max_priority,
                )
                self._append_locked(exp)

    # ---- PER 工具 ----

    def _compute_probs_from_priorities(self, priorities: np.ndarray) -> np.ndarray:
        """根据优先级计算采样概率（alpha=0 时均匀）。"""
        p = np.asarray(priorities, dtype=np.float64)
        if p.size == 0:
            return p
        if self.prioritized_alpha > 0:
            w = np.maximum(p, 1e-8) ** self.prioritized_alpha
        else:
            w = np.ones_like(p)
        s = w.sum()
        if s <= 0:
            return np.ones_like(w) / len(w)
        return w / s

    def _compute_is_weights(self, probs: np.ndarray) -> np.ndarray:
        """重要性采样权重 (N·P(i))^-beta，归一化到最大值为 1。"""
        p = np.asarray(probs, dtype=np.float64)
        if p.size == 0:
            return np.ones(0, dtype=np.float32)
        if self.prioritized_beta <= 0:
            return np.ones_like(p, dtype=np.float32)
        p = np.maximum(p, 1e-12)
        w = (len(p) * p) ** (-self.prioritized_beta)
        mx = w.max()
        if mx > 0:
            w = w / mx
        return w.astype(np.float32)

    def update_priority(self, indices: List[int], td_errors: List[float]):
        """用每条样本的 TD-error 更新优先级。"""
        with self.lock:
            for idx, td_err in zip(indices, td_errors):
                try:
                    idx = int(idx)
                except Exception:
                    continue
                if not (0 <= idx < self._size):
                    continue
                pos = self._logical_to_pos(idx)
                exp = self._store[pos]
                if exp is None:
                    continue
                priority = abs(float(td_err)) + 1e-6
                exp.priority = priority
                if priority > self._max_priority:
                    self._max_priority = priority
                self._tree.update(pos, self._weight_of(exp))

    def sample_with_weights(self, batch_size: int, beta: float = None
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int], np.ndarray]:
        """
        按 来源权重 × 优先级^alpha 无放回采样，并返回 IS 权重。

        Returns:
            states, policy_targets, value_targets, indices(逻辑索引), weights
        """
        batch_size = max(0, int(batch_size))
        beta = self.prioritized_beta if beta is None else float(beta)
        with self.lock:
            n = self._size
            if n == 0 or batch_size == 0:
                return (np.zeros((0, 4, 15, 15), dtype=np.float32),
                        np.zeros((0, 225), dtype=np.float32),
                        np.zeros((0, 1), dtype=np.float32),
                        [], np.zeros((0,), dtype=np.float32))

            total_orig = self._tree.total()
            selected_pos: List[int] = []
            selected_weights: List[float] = []

            if batch_size >= n:
                # 样本不足：返回全部样本，不重复填充
                selected_pos = [self._logical_to_pos(i) for i in range(n)]
                selected_weights = [max(self._tree.get(p), 0.0)
                                    for p in selected_pos]
                # 某些来源权重为 0 的样本不参与（保持与采样权重一致）
                keep = [(p, w) for p, w in zip(selected_pos, selected_weights)
                        if w > 0]
                if keep:
                    selected_pos = [p for p, _ in keep]
                    selected_weights = [w for _, w in keep]
                # 若全为 0（例如权重配置异常），退化为均匀
                if not selected_pos:
                    selected_pos = [self._logical_to_pos(i) for i in range(n)]
                    selected_weights = [1.0] * n
                    total_orig = float(n)
            else:
                if total_orig <= 0:
                    # 没有有效权重：均匀无放回采样
                    idxs = random.sample(range(n), batch_size)
                    selected_pos = [self._logical_to_pos(i) for i in idxs]
                    selected_weights = [1.0] * len(selected_pos)
                    total_orig = float(len(selected_pos))
                else:
                    # 无放回：选中后临时把叶子权重置 0，结束后恢复
                    for _ in range(batch_size):
                        t = self._tree.total()
                        if t <= 0:
                            break
                        r = random.random() * t
                        pos = self._tree.find(r)
                        if pos < 0 or self._store[pos] is None:
                            break
                        w = self._tree.get(pos)
                        if w <= 0:
                            break
                        selected_pos.append(pos)
                        selected_weights.append(w)
                        self._tree.update(pos, 0.0)
                    for pos, w in zip(selected_pos, selected_weights):
                        if pos < len(self._store) and self._store[pos] is not None:
                            self._tree.update(pos, self._leaf_weight_for_pos(pos, w))
                    # 若有效来源样本数不足（例如某来源权重为 0），只返回实际选到的

            exps = [self._store[p] for p in selected_pos]
            m = len(exps)
            if m == 0:
                return (np.zeros((0, 4, 15, 15), dtype=np.float32),
                        np.zeros((0, 225), dtype=np.float32),
                        np.zeros((0, 1), dtype=np.float32),
                        [], np.zeros((0,), dtype=np.float32))

            indices = [self._pos_to_logical(p) for p in selected_pos]
            if total_orig <= 0:
                probs = np.ones(m, dtype=np.float64) / max(1, m)
            else:
                probs = np.asarray(selected_weights, dtype=np.float64) / total_orig
            weights = self._compute_is_weights(probs)

            states = np.stack([exp.state for exp in exps]).astype(np.float32, copy=False)
            policies = np.stack([exp.policy_target for exp in exps]).astype(np.float32, copy=False)
            values = np.array([[exp.value_target] for exp in exps], dtype=np.float32)
            return states, policies, values, indices, weights

    def _leaf_weight_for_pos(self, pos: int, fallback: float) -> float:
        exp = self._store[pos] if 0 <= pos < self.capacity else None
        if exp is None:
            return fallback
        w = self._weight_of(exp)
        return w if w > 0 else fallback

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
        """兼容旧接口：返回 (states, policy_targets, value_targets, indices)。"""
        if self._size == 0:
            return (np.zeros((batch_size, 4, 15, 15), dtype=np.float32),
                    np.zeros((batch_size, 225), dtype=np.float32),
                    np.zeros((batch_size, 1), dtype=np.float32), [])
        states, policies, values, indices, _weights = self.sample_with_weights(batch_size)
        return states, policies, values, indices

    def __len__(self) -> int:
        return self._size

    def get_stats(self) -> Dict[str, Any]:
        return {
            'total': self._size,
            'source_counts': self.source_counts.copy(),
            'max_priority': self._max_priority,
        }

    def save(self, path: str):
        """高速保存：直接存 numpy 数组（不再逐条转 Python list 再 pickle 压缩）。"""
        with self.lock:
            n = self._size
            if n == 0:
                states = np.zeros((0, 4, 15, 15), dtype=np.uint8)
                policies = np.zeros((0, 225), dtype=np.float32)
                values = np.zeros((0,), dtype=np.float32)
                priorities = np.zeros((0,), dtype=np.float32)
                sources = np.zeros((0,), dtype='<U16')
            else:
                exps = [self._logical_to_pos(i) for i in range(n)]
                exps = [self._store[p] for p in exps]
                st = np.stack([exp.state for exp in exps])
                # 棋盘状态平面是 0/1，uint8 保存可省 4 倍体积；非二值则保留 float32
                if np.all((st == 0) | (st == 1)):
                    states = st.astype(np.uint8)
                else:
                    states = st.astype(np.float32)
                policies = np.stack([exp.policy_target for exp in exps]).astype(np.float32)
                values = np.array([exp.value_target for exp in exps], dtype=np.float32)
                priorities = np.array([exp.priority for exp in exps], dtype=np.float32)
                sources = np.array([exp.source for exp in exps], dtype='<U16')
            with open(path, 'wb') as f:
                np.savez(f, states=states, policies=policies, values=values,
                         priorities=priorities, sources=sources)

    def load(self, path: str):
        """从文件加载经验池，兼容旧的 object 数组格式。"""
        loaded = np.load(path, allow_pickle=True)
        with self.lock:
            new_exps: List[Experience] = []
            if 'states' in loaded.files and 'policies' in loaded.files:
                states = loaded['states']
                policies = loaded['policies']
                values = loaded['values'] if 'values' in loaded.files else np.zeros(len(states))
                priorities = (loaded['priorities'] if 'priorities' in loaded.files
                              else np.ones(len(states)))
                sources = (loaded['sources'] if 'sources' in loaded.files
                           else np.array(['self'] * len(states)))
                for i in range(len(states)):
                    new_exps.append(Experience(
                        state=np.asarray(states[i], dtype=np.float32),
                        policy_target=np.asarray(policies[i], dtype=np.float32),
                        value_target=float(values[i]),
                        source=str(sources[i]),
                        priority=float(priorities[i]),
                    ))
            elif 'data' in loaded.files:
                for item in loaded['data']:
                    new_exps.append(Experience(
                        state=np.array(item['state'], dtype=np.float32),
                        policy_target=np.array(item['policy'], dtype=np.float32),
                        value_target=float(item['value']),
                        source=str(item['source']),
                        priority=float(item.get('priority', 1.0)),
                    ))

            for exp in new_exps:
                self._append_locked(exp)
            if new_exps:
                # 一次性重建 SumTree，避免逐条更新的重复开销
                leaves = np.zeros(self.capacity, dtype=np.float64)
                for i in range(self._size):
                    pos = self._logical_to_pos(i)
                    exp = self._store[pos]
                    if exp is not None:
                        leaves[pos] = self._weight_of(exp)
                self._tree.rebuild(leaves)


# ============================================================================
# 数据增强 v2.0
# ============================================================================

class DataAugmentation:
    """数据增强：随机旋转和翻转"""

    @staticmethod
    def augment(state: np.ndarray, policy: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        生成所有 8 种对称变换。

        Args:
            state: (4, 15, 15)
            policy: (225,)
        Returns:
            List of (state, policy) tuples
        """
        results = []
        policy_2d = policy.reshape(BOARD_SIZE, BOARD_SIZE)

        for k in [0, 1, 2, 3]:
            # 旋转
            s_rot = np.rot90(state, k, axes=(1, 2)).copy()
            p_rot = np.rot90(policy_2d, k).flatten()
            results.append((s_rot, p_rot))

            # 水平翻转
            s_flip = np.flip(s_rot, axis=2).copy()
            p_flip = np.flip(p_rot.reshape(BOARD_SIZE, BOARD_SIZE), axis=1).flatten()
            results.append((s_flip, p_flip))

        return results

    @staticmethod
    def augment_batch(states: np.ndarray, policies: np.ndarray,
                      values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        对整批数据进行数据增强并返回扩充后的批次。

        Args:
            states: (B, 4, 15, 15)
            policies: (B, 225)
            values: (B, 1)
        Returns:
            (8*B, 4, 15, 15), (8*B, 225), (8*B, 1)
        """
        augmented_states = []
        augmented_policies = []
        augmented_values = []

        for i in range(len(states)):
            aug_list = DataAugmentation.augment(states[i], policies[i])
            for aug_state, aug_policy in aug_list:
                augmented_states.append(aug_state)
                augmented_policies.append(aug_policy)
                augmented_values.append(values[i])

        return (np.array(augmented_states, dtype=np.float32),
                np.array(augmented_policies, dtype=np.float32),
                np.array(augmented_values, dtype=np.float32))


# ============================================================================
# 自我对弈数据生成器
# ============================================================================

class SelfPlayWorker:
    """自我对弈工作进程"""

    def __init__(self, model: GomokuNet, num_simulations: int = 400,
                 device: torch.device = None,
                 temperature: float = 1.0, temperature_cutoff: int = 15,
                 dirichlet_alpha: float = 0.03, dirichlet_epsilon: float = 0.25,
                 c_puct: float = 2.5):
        self.model = model
        self.num_simulations = num_simulations
        self.device = device or torch.device('cpu')
        self.temperature = temperature
        self.temperature_cutoff = temperature_cutoff
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.c_puct = c_puct

    def play_game(self) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
        """
        进行一局自我对弈

        Returns:
            List of (state, policy_target, value_target, source)
        """
        game = GomokuGame()
        mcts = MCTS(
            model=self.model,
            num_simulations=self.num_simulations,
            device=self.device,
            c_puct=self.c_puct
        )

        game_data = []
        move_count = 0

        while not game.game_over:
            temperature = self.temperature if move_count < self.temperature_cutoff else 0.1

            action_probs, _ = mcts.search(
                game,
                temperature=temperature,
                add_dirichlet_noise=True,
                dirichlet_alpha=self.dirichlet_alpha,
                dirichlet_epsilon=self.dirichlet_epsilon
            )

            state = game.get_state_planes()
            game_data.append((state, action_probs, None, 'self'))

            move = get_best_move_from_probs(action_probs, game, deterministic=False)
            if move == (-1, -1):
                break
            game.make_move(move[0], move[1])
            move_count += 1

        # 根据最终结果填充价值目标
        result = game.winner if game.winner else 0
        filled_data = []
        for i, (state, policy, _, source) in enumerate(game_data):
            if result == 0:
                v = 0.0
            elif result == BLACK:
                v = 1.0 if i % 2 == 0 else -1.0
            else:
                v = -1.0 if i % 2 == 0 else 1.0
            filled_data.append((state, policy, v, source))

        return filled_data


# ============================================================================
# 传统AI对抗数据生成器
# ============================================================================

class TraditionalOpponentWorker:
    """传统AI对抗数据生成器 — 使用 C++ 搜索引擎，支持动态难度配置"""

    def __init__(self, model: GomokuNet, trad_depth: int = 1,
                 mcts_simulations: int = 50, device: torch.device = None,
                 engine_config: Optional[dict] = None):
        """
        Args:
            model: 神经网络模型
            trad_depth: 传统AI搜索深度（未提供 engine_config 时用于生成默认配置）
            mcts_simulations: MCTS 模拟次数
            device: 计算设备
            engine_config: 完整难度配置（max_depth/time_limit/vcf_budget/qply/enhance）
        """
        self.model = model
        self.mcts_simulations = mcts_simulations
        self.device = device or torch.device('cpu')

        if engine_config is None:
            engine_config = profile_for_level(clamp_level(trad_depth))
        self.engine_config = dict(engine_config)
        self.trad_depth = int(self.engine_config.get('max_depth', trad_depth))
        self.last_nn_time = 0.0
        self.last_trad_time = 0.0
        self.last_winner = 0
        self.last_nn_player = WHITE
        self.last_nn_won = False

        self.trad_ai = TraditionalAI(
            search_depth=self.trad_depth,
            training_mode=True,
            max_time_ms=30000,
            engine_config=self.engine_config,
        )
        logger.info(f"TraditionalOpponentWorker: {profile_summary(self.engine_config)}, "
                    f"引擎={self.trad_ai.backend}, MCTS={mcts_simulations}")

    def play_game(self, nn_as_black: bool = False, eval_mode: bool = False
                  ) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
        """
        进行一局神经网络 vs 传统AI对弈。

        Args:
            nn_as_black: 神经网络是否执黑（默认False=传统AI执黑先手）
            eval_mode: 评估模式 —— 关闭 Dirichlet 噪声并做确定性选点，
                       只用于衡量真实棋力，不用于生成训练探索数据。
        Returns:
            List of (state, policy_target, value_target, source)
        """
        game = GomokuGame()
        mcts = MCTS(
            model=self.model,
            num_simulations=self.mcts_simulations,
            device=self.device
        )

        nn_player = BLACK if nn_as_black else WHITE
        game_data = []
        move_count = 0
        self.last_nn_time = 0.0
        self.last_trad_time = 0.0

        while not game.game_over:
            if game.current_player == nn_player:
                # 神经网络走子（使用MCTS）
                _t0 = time.perf_counter()
                if eval_mode:
                    action_probs, _ = mcts.search(
                        game, temperature=0.1, add_dirichlet_noise=False)
                    move = get_best_move_from_probs(
                        action_probs, game, deterministic=True)
                else:
                    action_probs, _ = mcts.search(
                        game,
                        temperature=0.5,
                        add_dirichlet_noise=True,
                        dirichlet_epsilon=0.1
                    )
                    move = get_best_move_from_probs(
                        action_probs, game, deterministic=False)
                self.last_nn_time += time.perf_counter() - _t0
                state = game.get_state_planes()
                game_data.append((state, action_probs, None, 'trad'))
            else:
                # 传统AI走子（C++ 引擎，毫秒级）
                _t0 = time.perf_counter()
                move = self.trad_ai.get_best_move(game)
                self.last_trad_time += time.perf_counter() - _t0
                if move:
                    state = game.get_state_planes()
                    action_probs = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)
                    action_probs[move[0] * BOARD_SIZE + move[1]] = 1.0
                    game_data.append((state, action_probs, None, 'trad'))

            if move is None or move == (-1, -1):
                break
            game.make_move(move[0], move[1])
            move_count += 1

        # 记录真实胜者与神经网络是否获胜（不能用最后一条价值标签判断）
        result = game.winner if game.winner else 0
        self.last_winner = result
        self.last_nn_player = nn_player
        self.last_nn_won = bool(result != 0 and result == nn_player)

        # 填充价值目标
        filled_data = []
        for i, (state, policy, _, source) in enumerate(game_data):
            if result == 0:
                v = 0.0
            elif result == BLACK:
                v = 1.0 if i % 2 == 0 else -1.0
            else:
                v = -1.0 if i % 2 == 0 else 1.0
            filled_data.append((state, policy, v, source))

        return filled_data


# ============================================================================
# 难度自动调控器 v2.0
# ============================================================================

class AutoDifficultyAdjuster:
    """传统AI动态难度调控器（C++ 引擎版）

    目标：让神经网络 vs 传统AI 的胜率稳定在 ``target_win_rate``（默认 40%）
    左右。

    调整规则（每 ``games_per_adjust`` 局、且窗口样本足够时判断一次）：
      * 胜率 < 目标（40%）→ 立即降低一个难度等级（削减层数、静止搜索、VCF），
        直到最低等级 ``MIN_LEVEL``（1 层 · 极简）为止；到达最低值后保持不动。
      * 胜率 > 目标 + ``upper_margin`` → 连续两次确认后提高一个等级。
      * 介于两者之间 → 保持当前等级（滞回带，避免震荡）。

    难度等级就是搜索层数（1..16），每级的完整参数见
    ``traditional_difficulty.profile_for_level``。
    """

    def __init__(self,
                 initial_depth: int = 1,
                 depth_range: Tuple[int, int] = (1, 8),
                 games_per_adjust: int = 10,
                 target_win_rate: float = DEFAULT_TARGET_WIN_RATE,
                 win_rate_window: int = 100,
                 upper_margin: float = 0.08,
                 min_samples: int = 20):
        lo = max(MIN_LEVEL, min(MAX_LEVEL, int(depth_range[0])))
        hi = max(lo, min(MAX_LEVEL, int(depth_range[1])))
        self.min_level = lo
        self.max_level = hi
        self.depth_range = (lo, hi)
        self.current_level = max(lo, min(hi, int(initial_depth)))
        self.current_depth = self.current_level  # 兼容旧字段名
        self.games_per_adjust = max(1, int(games_per_adjust))
        self.target_win_rate = float(target_win_rate)
        self.win_rate_window = max(10, int(win_rate_window))
        self.upper_margin = max(0.0, float(upper_margin))
        self.min_samples = max(10, min(self.win_rate_window, int(min_samples)))

        self.recent_results: deque = deque(maxlen=self.win_rate_window)
        self.games_since_adjust = 0
        self.adjust_history: List[Dict] = []

        # 上调需要连续确认，下调立即执行
        self._consecutive_over = 0
        self._consecutive_under = 0
        self._floor_warned = False

    def _set_level(self, level: int):
        self.current_level = max(self.min_level, min(self.max_level, int(level)))
        self.current_depth = self.current_level

    def reset_to(self, level: int):
        """阶段切换用：重置到指定等级并清空胜率窗口与计数。"""
        self._set_level(level)
        self.recent_results.clear()
        self.games_since_adjust = 0
        self._consecutive_over = 0
        self._consecutive_under = 0
        self._floor_warned = False

    def record_result(self, nn_won: bool):
        self.recent_results.append(1 if nn_won else 0)
        self.games_since_adjust += 1

    def should_adjust(self) -> bool:
        return (self.games_since_adjust >= self.games_per_adjust
                and len(self.recent_results) >= self.min_samples)

    def get_win_rate(self) -> float:
        if len(self.recent_results) < 10:
            return 0.5
        return sum(self.recent_results) / len(self.recent_results)

    def get_engine_config(self) -> Dict[str, Any]:
        """当前等级对应的 C++ 搜索配置。"""
        return profile_for_level(self.current_level)

    # 兼容别名
    get_profile = get_engine_config

    def adjust(self) -> Dict[str, Any]:
        """按当前窗口胜率调整难度等级。"""
        if not self.should_adjust():
            return {
                'adjusted': False,
                'old_depth': self.current_depth,
                'new_depth': self.current_depth,
                'old_level': self.current_level,
                'new_level': self.current_level,
            }

        win_rate = self.get_win_rate()
        old_level = self.current_level
        old_depth = self.current_depth
        adjusted = False

        if win_rate < self.target_win_rate:
            # 低于目标：立即降低智能度
            self._consecutive_over = 0
            self._consecutive_under = 0
            if self.current_level > self.min_level:
                self._set_level(self.current_level - 1)
                adjusted = True
                self._floor_warned = False
            elif not self._floor_warned:
                self._floor_warned = True
                logger.info(
                    f"自动难度: 胜率 {win_rate:.2%} 低于目标 "
                    f"{self.target_win_rate:.0%}，但已到最低难度 "
                    f"L{self.current_level}（{self.current_depth}层），无法继续降低")
            else:
                self._consecutive_under += 1
        elif win_rate > self.target_win_rate + self.upper_margin:
            self._floor_warned = False
            self._consecutive_over += 1
            self._consecutive_under = 0
            if self._consecutive_over >= 2 and self.current_level < self.max_level:
                self._set_level(self.current_level + 1)
                adjusted = True
                self._consecutive_over = 0
        else:
            # 处在目标附近的滞回带内：保持
            self._consecutive_over = 0
            self._consecutive_under = 0
            self._floor_warned = False

        profile = self.get_engine_config()
        info = {
            'adjusted': adjusted,
            'old_depth': old_depth,
            'new_depth': self.current_depth,
            'old_level': old_level,
            'new_level': self.current_level,
            'win_rate': win_rate,
            'games_in_window': len(self.recent_results),
            'profile': profile,
        }

        self.adjust_history.append(info)
        self.games_since_adjust = 0

        if adjusted:
            direction = "提升" if self.current_level > old_level else "降低"
            logger.info(
                f"自动难度: {direction} L{old_level}({old_depth}层) → "
                f"L{self.current_level}({self.current_depth}层) | "
                f"胜率={win_rate:.2%} | {profile_summary(profile)}")

        return info

    # ---- 状态持久化 ----

    def state_dict(self) -> Dict[str, Any]:
        return {
            'current_level': self.current_level,
            'recent_results': [int(x) for x in self.recent_results],
            'games_since_adjust': self.games_since_adjust,
            'consecutive_over': self._consecutive_over,
            'consecutive_under': self._consecutive_under,
            'floor_warned': self._floor_warned,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        try:
            self._set_level(int(state.get('current_level',
                                           state.get('current_depth',
                                                     self.current_level))))
            results = state.get('recent_results') or []
            self.recent_results = deque(
                [int(x) for x in results][-self.win_rate_window:],
                maxlen=self.win_rate_window)
            self.games_since_adjust = int(state.get('games_since_adjust', 0))
            self._consecutive_over = int(state.get('consecutive_over', 0))
            self._consecutive_under = int(state.get('consecutive_under', 0))
            self._floor_warned = bool(state.get('floor_warned', False))
        except Exception as exc:
            logger.warning(f"难度调控器状态加载失败，忽略: {exc}")


# ============================================================================
# ELO评级系统
# ============================================================================

class ELOSystem:
    """ELO评级系统"""

    def __init__(self, initial_elo: float = 1500.0, k_factor: float = 32.0):
        self.elo_scores: Dict[str, float] = {'current': initial_elo, 'best': initial_elo}
        self.k_factor = k_factor
        self.history: List[Dict] = []

    def update(self, winner_id: str, loser_id: str, num_games: int):
        winner_elo = self.elo_scores.get(winner_id, 1500)
        loser_elo = self.elo_scores.get(loser_id, 1500)

        expected = 1.0 / (1.0 + 10 ** ((loser_elo - winner_elo) / 400.0))
        delta = self.k_factor * (1.0 - expected)

        self.elo_scores[winner_id] = winner_elo + delta
        self.elo_scores[loser_id] = loser_elo - delta

        self.history.append({
            'winner': winner_id,
            'loser': loser_id,
            'delta': delta,
            'num_games': num_games,
        })

    def get_elo(self, model_id: str) -> float:
        return self.elo_scores.get(model_id, 1500)


# ============================================================================
# 智能参数自动调控器 v2.0 — 硬件感知 + 训练状态自适应
# ============================================================================

@dataclass
class AutoParams:
    """自动调控的训练参数快照"""
    temperature: float = 1.5
    temperature_cutoff: int = 15
    mcts_simulations: int = 200
    dirichlet_alpha: float = 0.03
    dirichlet_epsilon: float = 0.25
    c_puct: float = 2.5
    games_per_iteration: int = 5
    noise_scale: float = 1.0


class AutoParameterController:
    """
    智能参数自动调控器 v2.0

    v2.0 改进：
      - 结合硬件信息决定参数初始值和范围
      - 更精细的阶段划分（5个阶段替代3个）
      - Loss 收敛检测更敏感
      - 胜率趋势分析和提前预警
      - 针对 RTX 3060 的 MCTS 模拟次数动态调整
    """

    def __init__(self,
                 initial_mcts: int = 200,
                 mcts_range: Tuple[int, int] = (100, 800),
                 initial_temperature: float = 1.5,
                 temperature_min: float = 0.1,
                 hardware_config: dict = None,
                 eval_interval_games: int = 100,
                 initial_games: int = 5,
                 auto_adjust_mcts: bool = False,
                 auto_adjust_games: bool = False):
        # 如果提供了硬件配置，使用硬件推荐值
        if hardware_config:
            training_cfg = hardware_config.get('training', {})
            configured_mcts = max(1, int(training_cfg.get('num_mcts_simulations', initial_mcts)))
            initial_mcts = min(initial_mcts, configured_mcts)
            # 下限不超过用户设置值：否则 Phase1 的 60~80 会被自动控制器硬抬到 100
            mcts_range = (min(100, configured_mcts), max(400, configured_mcts * 2))

        self.mcts_simulations = initial_mcts
        self.mcts_range = mcts_range
        self.temperature = initial_temperature
        self.temperature_min = temperature_min
        self.dirichlet_epsilon = 0.25
        self.dirichlet_epsilon_min = 0.05
        self.dirichlet_alpha = 0.03
        self.c_puct = 2.5
        self.games_per_iteration = max(1, int(initial_games))
        self.temperature_cutoff = 15
        # 默认尊重用户在 GUI / 配置中指定的 MCTS 与每轮对弈局数，不自动改写；
        # 需要旧的自动调节行为时可在配置里显式打开。
        self.auto_adjust_mcts = bool(auto_adjust_mcts)
        self.auto_adjust_games = bool(auto_adjust_games)

        # 统计追踪
        self.recent_losses: deque = deque(maxlen=500)
        self.recent_win_rates: deque = deque(maxlen=50)
        self.loss_stable_count = 0
        self.last_mcts_adjust_step = 0
        # MCTS 调整冷却步数 = 自动调参评估局数 × 20（让MCTS随用户设定的评估节奏调整）
        self.mcts_adjust_cooldown = max(100, eval_interval_games * 20)

        # v2.0 新追踪指标
        self.recent_value_losses: deque = deque(maxlen=200)
        self.recent_policy_losses: deque = deque(maxlen=200)
        self._stagnation_counter = 0  # 停滞计数
        self._loss_trend = 0.0        # loss 变化趋势

        # 阶段追踪（v2.0: 5个阶段）
        self.phase = 'warmup'  # warmup / early / mid / late / converge
        # 阶段阈值: warmup→early→mid→late→converge
        self._phase_thresholds = (0.05, 0.15, 0.50, 0.85)

        logger.info(f"[AutoParams] 初始化: MCTS={initial_mcts}, "
                    f"温度={initial_temperature}, MCTS范围={mcts_range}")

    def update(self, global_step: int, total_steps: int,
               loss_info: Optional[Dict] = None,
               win_rate: Optional[float] = None,
               buffer_size: int = 0) -> AutoParams:
        """
        每次训练迭代后调用，自动调整参数。

        v2.0 改进：
          - 5阶段精细控制
          - Loss 趋势分析
          - 停滞检测（防止陷入局部最优）
        """
        progress = min(1.0, global_step / max(1, total_steps))

        # ── 阶段判定（v2.0: 5个阶段） ──
        if progress < self._phase_thresholds[0]:
            self.phase = 'warmup'
        elif progress < self._phase_thresholds[1]:
            self.phase = 'early'
        elif progress < self._phase_thresholds[2]:
            self.phase = 'mid'
        elif progress < self._phase_thresholds[3]:
            self.phase = 'late'
        else:
            self.phase = 'converge'

        # ── 1. 温度控制：随进度衰减 ──
        phase_map = {
            'warmup':  (1.5, 1.2),   # (起始, 结束)
            'early':   (1.2, 0.6),
            'mid':     (0.6, 0.2),
            'late':    (0.2, 0.1),
            'converge':(0.1, 0.08),
        }
        temp_range = phase_map.get(self.phase, (1.0, 0.1))
        phase_progress = self._get_phase_progress(progress)
        self.temperature = temp_range[0] + (temp_range[1] - temp_range[0]) * phase_progress
        self.temperature = max(self.temperature_min, self.temperature)

        # ── 2. Dirichlet 噪声：随进度衰减 ──
        self.dirichlet_epsilon = max(
            self.dirichlet_epsilon_min,
            0.25 * (1.0 - progress * 0.9)
        )

        # ── 3. 温度截止步数 ──
        cutoff_map = {
            'warmup': 10, 'early': 15, 'mid': 20,
            'late': 12, 'converge': 8,
        }
        self.temperature_cutoff = cutoff_map.get(self.phase, 15)

        # ── 4. 收集统计信息 ──
        if win_rate is not None:
            self.recent_win_rates.append(win_rate)

        if loss_info and 'total_loss' in loss_info:
            self.recent_losses.append(loss_info['total_loss'])
            if 'value_loss' in loss_info:
                self.recent_value_losses.append(loss_info['value_loss'])
            if 'policy_loss' in loss_info:
                self.recent_policy_losses.append(loss_info['policy_loss'])

        # ── 5. MCTS 模拟次数（默认保持用户设定值） ──
        if (self.auto_adjust_mcts
                and global_step - self.last_mcts_adjust_step >= self.mcts_adjust_cooldown):
            self._adjust_mcts(global_step)
            self.last_mcts_adjust_step = global_step

        # ── 6. PUCT 探索常数 ──
        self._adjust_puct()

        # ── 7. 每轮对弈局数（默认保持用户设定值） ──
        if self.auto_adjust_games:
            if buffer_size < 1000:
                self.games_per_iteration = 1
            elif buffer_size < 5000:
                self.games_per_iteration = 2
            elif buffer_size > 200000:
                self.games_per_iteration = 2
            elif buffer_size > 100000:
                self.games_per_iteration = 3
            else:
                self.games_per_iteration = 4

        # ── 8. 停滞检测：如果 loss 长时间不下降，临时增加探索 ──
        self._detect_stagnation()

        return self.get_params()

    def _get_phase_progress(self, global_progress: float) -> float:
        """计算在当前阶段内的进度 (0~1)"""
        thresholds = [0.0] + list(self._phase_thresholds) + [1.0]
        phase_names = ['warmup', 'early', 'mid', 'late', 'converge']
        phase_idx = phase_names.index(self.phase)
        phase_start = thresholds[phase_idx]
        phase_end = thresholds[phase_idx + 1]
        phase_len = phase_end - phase_start
        if phase_len <= 0:
            return 1.0
        return min(1.0, max(0.0, (global_progress - phase_start) / phase_len))

    def _adjust_mcts(self, step: int):
        """根据近期胜率趋势调整MCTS模拟次数"""
        if len(self.recent_win_rates) < 10:
            return

        avg_wr = sum(self.recent_win_rates) / len(self.recent_win_rates)

        # 根据阶段调整
        if self.phase in ('warmup', 'early'):
            # 早期：快速试探，胜率高则加速增加
            if avg_wr > 0.45:
                self.mcts_simulations = min(self.mcts_range[1], self.mcts_simulations + 50)
            elif avg_wr < 0.25:
                self.mcts_simulations = max(self.mcts_range[0], self.mcts_simulations - 20)
        elif self.phase == 'mid':
            # 中期：稳健调整
            if avg_wr > 0.55:
                self.mcts_simulations = min(self.mcts_range[1], self.mcts_simulations + 30)
            elif avg_wr < 0.30:
                self.mcts_simulations = max(self.mcts_range[0], self.mcts_simulations - 20)
        else:
            # 后期：大搜索量
            target = int(self.mcts_range[1] * 0.85)
            if self.mcts_simulations < target:
                self.mcts_simulations = min(self.mcts_range[1], self.mcts_simulations + 20)

    def _adjust_puct(self):
        """根据 Loss 收敛状态微调 PUCT"""
        if len(self.recent_losses) < 100:
            return

        losses = list(self.recent_losses)[-100:]
        avg_loss = sum(losses) / len(losses)
        loss_std = (sum((l - avg_loss) ** 2 for l in losses) / len(losses)) ** 0.5

        # 计算 loss 趋势（最近 20 步 vs 前 20 步）
        if len(losses) >= 40:
            recent_20 = sum(losses[-20:]) / 20
            prev_20 = sum(losses[-40:-20]) / 20
            self._loss_trend = prev_20 - recent_20  # 正数表示在下降

        if loss_std < 0.05 and avg_loss < 1.0:
            self.c_puct = max(1.2, self.c_puct - 0.03)
        elif loss_std > 0.3:
            self.c_puct = min(4.0, self.c_puct + 0.05)

    def _detect_stagnation(self):
        """检测训练停滞，临时增加探索"""
        if len(self.recent_losses) < 200:
            return

        losses = list(self.recent_losses)

        # 比较最近 100 步和前 100 步的平均 loss
        recent_100 = sum(losses[-100:]) / 100
        prev_100 = sum(losses[-200:-100]) / 100

        # 如果 recent >= prev * 0.98，说明 loss 几乎没下降
        if recent_100 >= prev_100 * 0.98:
            self._stagnation_counter += 1
        else:
            self._stagnation_counter = 0

        # 连续 3 次检测到停滞，增加探索
        if self._stagnation_counter >= 3:
            self.temperature = min(0.5, self.temperature + 0.1)
            self.c_puct = min(4.0, self.c_puct + 0.2)
            logger.info(f"[AutoParams] 检测到训练停滞，临时增加探索: "
                        f"temp={self.temperature:.3f}, puct={self.c_puct:.2f}")
            self._stagnation_counter = 0

    def get_params(self) -> AutoParams:
        return AutoParams(
            temperature=self.temperature,
            temperature_cutoff=self.temperature_cutoff,
            mcts_simulations=self.mcts_simulations,
            dirichlet_alpha=self.dirichlet_alpha,
            dirichlet_epsilon=self.dirichlet_epsilon,
            c_puct=self.c_puct,
            games_per_iteration=self.games_per_iteration,
        )

    def get_summary(self) -> Dict[str, Any]:
        return {
            'phase': self.phase,
            'mcts_simulations': self.mcts_simulations,
            'temperature': round(self.temperature, 3),
            'dirichlet_epsilon': round(self.dirichlet_epsilon, 3),
            'c_puct': round(self.c_puct, 2),
            'games_per_iteration': self.games_per_iteration,
            'temperature_cutoff': self.temperature_cutoff,
            'loss_trend': round(self._loss_trend, 4),
        }


# ============================================================================
# 训练器 v2.0 — 硬件感知 + PER + 数据增强
# ============================================================================

class Trainer:
    """主训练器 v2.0 — 硬件自适应 + 全面优化"""

    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: 训练配置字典（可由 hardware_auto_config.get_auto_config() 生成）
        """
        self.config = config

        # ── 硬件配置 ──
        self.device = torch.device('cuda:0' if torch.cuda.is_available() and
                                    config.get('training', {}).get('use_cuda', True)
                                    else 'cpu')

        # 检测 Tensor Cores 和 GPU 能力
        self._has_tensor_cores = False
        if self.device.type == 'cuda':
            try:
                props = torch.cuda.get_device_properties(0)
                self._has_tensor_cores = (props.major >= 7)
            except Exception:
                pass

        logger.info(f"训练设备: {self.device}")
        logger.info(f"Tensor Cores: {'✅ 支持' if self._has_tensor_cores else '❌ 不支持'}")

        # ── 模型（支持硬件自适应网络规模） ──
        net_cfg = config.get('network', {})
        self.model = GomokuNet(
            num_filters=net_cfg.get('num_filters', 128),
            num_res_blocks=net_cfg.get('num_res_blocks', 7),
            policy_channels=net_cfg.get('policy_channels', 32),
            value_channels=net_cfg.get('value_channels', 32),
            value_hidden=net_cfg.get('value_hidden', 128),
        ).to(self.device)
        self.best_model = GomokuNet(
            num_filters=net_cfg.get('num_filters', 128),
            num_res_blocks=net_cfg.get('num_res_blocks', 7),
            policy_channels=net_cfg.get('policy_channels', 32),
            value_channels=net_cfg.get('value_channels', 32),
            value_hidden=net_cfg.get('value_hidden', 128),
        ).to(self.device)

        param_count = self.model.count_parameters()
        logger.info(f"模型参数: {param_count:,} ({param_count/1e6:.2f}M)")

        # ── 优化器 ──
        train_cfg = config.get('training', {})
        lr = train_cfg.get('learning_rate', 0.02)
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9,
                                   weight_decay=1e-4)

        # 混合精度梯度缩放器
        self.scaler = GradScaler('cuda') if self.device.type == 'cuda' else None

        # ── 学习率调度（v2.0: Cosine Annealing with Warm Restarts） ──
        total_steps = train_cfg.get('total_steps', 500000)
        # 预热步数最多 2000 步（旧版 5% 在 50 万步下要 2.5 万步，太久）
        warmup_cfg = train_cfg.get('warmup_steps')
        if warmup_cfg is not None:
            warmup_steps = max(1, int(warmup_cfg))
        else:
            warmup_steps = max(50, min(2000, int(total_steps * 0.01)))
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=max(1, warmup_steps * 4), T_mult=2, eta_min=lr * 0.01
        )
        self.warmup_steps = warmup_steps
        self.base_lr = lr

        # ── 梯度累积 ──
        self.gradient_accumulation_steps = train_cfg.get('gradient_accumulation_steps', 1)
        logger.info(f"梯度累积步数: {self.gradient_accumulation_steps}")

        # ── 经验回放池 v2.0（PER 支持） ──
        replay_cfg = config.get('training', {}).get('replay_buffer', {})
        capacity = replay_cfg.get('capacity', 500000)
        sampling_weights = replay_cfg.get('sampling_weights',
                                           {'self': 0.6, 'trad': 0.3, 'human': 0.1})
        self.replay_buffer = ReplayBuffer(
            capacity=capacity,
            sampling_weights=sampling_weights,
            prioritized_alpha=replay_cfg.get('prioritized_alpha', 0.6),
            prioritized_beta=replay_cfg.get('prioritized_beta', 0.4),
        )

        # ── 数据增强 ──
        aug_cfg = config.get('training', {}).get('augmentation', {})
        self.augmentation_enabled = aug_cfg.get('enabled', True) and self.device.type == 'cuda'

        # ── 基本配置参数 ──
        self.batch_size = train_cfg.get('batch_size', 1024)
        # 单步实际送入网络的最大样本数（含 8 倍数据增强后的总样本）。
        # RTX 3060 6GB 上 128ch/7blocks 网络的安全上限约 512 条；超过会 OOM。
        # 可通过配置 training.max_train_samples 覆盖。
        self.max_train_samples = max(64, int(train_cfg.get('max_train_samples', 512)))
        if self.augmentation_enabled:
            self.effective_batch_size = min(
                self.batch_size, max(8, self.max_train_samples // 8)) * 8
        else:
            self.effective_batch_size = min(self.batch_size, self.max_train_samples)
        self.effective_batch_size *= self.gradient_accumulation_steps
        self.num_mcts_simulations = train_cfg.get('num_mcts_simulations', 400)
        self.save_interval_minutes = train_cfg.get('save_interval_minutes', 5)
        self.auto_eval_games = train_cfg.get('auto_eval_games', 100)
        self.eval_interval_steps = train_cfg.get('eval_interval_steps', 5000)

        # ── 混合精度 ──
        self.mixed_precision = train_cfg.get('mixed_precision', True) and self.device.type == 'cuda'

        # ── 训练模式 ──
        self.modes = train_cfg.get('modes', ['self'])

        # ── 传统AI相关（C++ 引擎 + 动态难度） ──
        trad_cfg = train_cfg.get('traditional', {})
        self.trad_depth = trad_cfg.get('initial_depth', 1)
        self.adjuster = AutoDifficultyAdjuster(
            initial_depth=self.trad_depth,
            depth_range=tuple(trad_cfg.get('depth_range', [1, 8])),
            games_per_adjust=trad_cfg.get('games_per_adjust', 10),
            target_win_rate=trad_cfg.get('target_win_rate',
                                         DEFAULT_TARGET_WIN_RATE),
            win_rate_window=trad_cfg.get('win_rate_window', 100),
            upper_margin=trad_cfg.get('upper_margin', 0.08),
            min_samples=trad_cfg.get('min_samples', 20),
        )
        logger.info(f"传统AI动态难度: 初始 {profile_summary(self.adjuster.get_engine_config())}, "
                    f"目标胜率={self.adjuster.target_win_rate:.0%}, "
                    f"等级范围=L{self.adjuster.min_level}~L{self.adjuster.max_level}")

        # ── ELO系统 ──
        self.elo_system = ELOSystem()

        # ── 智能参数自动调控器 v2.0（传入硬件配置） ──
        self.auto_params = AutoParameterController(
            initial_mcts=max(1, int(self.num_mcts_simulations)),
            mcts_range=(min(100, max(10, int(self.num_mcts_simulations))),
                        max(400, self.num_mcts_simulations * 2)),
            initial_temperature=1.5,
            temperature_min=0.1,
            hardware_config=config,
            eval_interval_games=self.auto_eval_games,
            initial_games=train_cfg.get('games_per_iteration', 5),
            auto_adjust_mcts=train_cfg.get('auto_adjust_mcts', False),
            auto_adjust_games=train_cfg.get('auto_adjust_games', False),
        )

        # ── 训练状态 ──
        self.global_step = 0
        self.total_games_self = 0
        self.total_games_trad = 0
        self.total_games_human = 0
        self.total_nn_wins = 0
        self.running = False
        self.paused = False
        self.stop_reason: Optional[str] = None
        self.last_error: Optional[str] = None

        # 训练历史记录
        self.loss_history: List[Dict] = []
        self.win_rate_history: List[Dict] = []
        self._round_split_toggle = 0
        # 训练过程中每一局 NN vs 传统AI 的滚动胜率（用于监控页实时曲线）
        self.trad_win_rate_history: List[Dict] = []
        self._trad_hist_point = 0

        # PER 追踪
        self._last_sampled_indices: List[int] = []

        # 模型目录
        model_dir = train_cfg.get('model_dir', './models')
        if not os.path.isabs(model_dir):
            model_dir = os.path.join(PROJECT_DIR, model_dir.lstrip('./\\'))
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

        # 加载已有模型
        self._load_latest_model()

        # ── 自适应参数追踪（OOM降级后自动恢复用） ──
        self._target_batch_size = self.batch_size          # 原始目标值
        self._target_max_train_samples = self.max_train_samples
        self._target_augmentation = self.augmentation_enabled
        self._oom_unsafe_levels: set = set()               # 已确认不安全的降级级别
        self._oom_count = 0                                # OOM 累计次数
        self._last_restore_check = 0                       # 上次检查恢复的步数
        self._restore_interval = 500                       # 每500步检查一次
        self._target_games = train_cfg.get('games_per_iteration', 3)
        self._auto_games_current = self._target_games

        logger.info(f"训练器 v2.0 初始化完成: batch={self.batch_size}, "
                    f"effective_batch={self.effective_batch_size}, "
                    f"MCTS={self.num_mcts_simulations}, "
                    f"AMP={'开启' if self.mixed_precision else '关闭'}, "
                    f"数据增强={'开启' if self.augmentation_enabled else '关闭'}, "
                    f"PER={'开启' if replay_cfg.get('prioritized_alpha', 0) > 0 else '关闭'}")

    def _rebuild_optimizer_and_scheduler(self):
        """按当前 self.model 的参数重建优化器与学习率调度器。"""
        from torch import optim
        self.optimizer = optim.SGD(
            self.model.parameters(), lr=self.base_lr,
            momentum=0.9, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=max(1, self.warmup_steps * 4),
            T_mult=2, eta_min=self.base_lr * 0.01)

    def _load_latest_model(self):
        """加载最新模型"""
        model_path = os.path.join(self.model_dir, 'model.pt')
        if os.path.exists(model_path):
            try:
                model, info = GomokuNet.load_checkpoint(model_path, self.device)
                # 检查网络结构是否匹配
                if model.num_filters == self.model.num_filters and \
                   model.num_res_blocks == self.model.num_res_blocks:
                    self.model = model
                    # 关键修复：优化器必须重新绑定到加载后的模型参数，
                    # 否则 optimizer.step() 更新的是初始化时那份旧参数。
                    self._rebuild_optimizer_and_scheduler()
                    try:
                        self.best_model.load_state_dict(self.model.state_dict())
                    except Exception:
                        pass
                    self.global_step = info.get('step', 0)
                    logger.info(f"加载模型: step={self.global_step}, elo={info.get('elo', '-')}")
                else:
                    logger.warning("网络结构不匹配（保存的 vs 配置的），使用新模型")
            except Exception as e:
                logger.warning(f"模型加载失败: {e}")

        # 加载训练状态
        state_path = os.path.join(self.model_dir, 'training_state.pt')
        if os.path.exists(state_path):
            try:
                state = torch.load(state_path, map_location=self.device)
                self.global_step = state.get('step', self.global_step)
                saved_base_lr = state.get('base_lr')
                lr_changed = (saved_base_lr is not None
                              and abs(float(saved_base_lr) - float(self.base_lr)) > 1e-12)
                if lr_changed:
                    logger.info(f"检测到学习率变化: {saved_base_lr} → {self.base_lr}，"
                                f"重置优化器状态并应用新学习率")
                    self._rebuild_optimizer_and_scheduler()
                    if self.optimizer.param_groups:
                        self.optimizer.param_groups[0]['lr'] = self.base_lr
                elif state.get('optimizer_state_dict'):
                    try:
                        self.optimizer.load_state_dict(state['optimizer_state_dict'])
                    except Exception as opt_err:
                        logger.warning(f"优化器状态加载失败（网络结构可能已改变）: {opt_err}")
                # 传统AI难度状态：若阶段配置改变了 initial_depth，则按新初始层数重置；
                # 否则恢复上次保存的当前等级。
                if state.get('trad_adjuster'):
                    saved_initial = state.get('trad_initial_depth')
                    if (saved_initial is not None
                            and int(saved_initial) != int(self.trad_depth)):
                        self.adjuster.reset_to(self.trad_depth)
                        logger.info(
                            f"检测到传统AI初始层数变化: {saved_initial} → {self.trad_depth}，"
                            f"按新初始层数重启难度调节")
                    else:
                        self.adjuster.load_state_dict(state['trad_adjuster'])
                        logger.info(f"恢复传统AI难度: "
                                    f"{profile_summary(self.adjuster.get_engine_config())}")
                logger.info(f"加载训练状态: step={self.global_step}")
                self.total_games_self = state.get('total_games_self', 0)
                self.total_games_trad = state.get('total_games_trad', 0)
                self.total_games_human = state.get('total_games_human', 0)
                self.total_nn_wins = state.get('total_nn_wins', 0)
                if state.get('trad_win_rate_history'):
                    self.trad_win_rate_history = list(state['trad_win_rate_history'])
                    self._trad_hist_point = max(
                        [int(h.get('point', 0)) for h in self.trad_win_rate_history]
                        + [len(self.trad_win_rate_history)])
            except Exception as e:
                logger.warning(f"训练状态加载失败: {e}")

        # 加载经验池（断点续训不丢数据）——独立于训练状态，避免被上面的失败阻断
        for _name in ('replay_buffer.npz', 'replay_buffer.pt.npz',
                      'replay_buffer.pt'):
            buf_path = os.path.join(self.model_dir, _name)
            if os.path.exists(buf_path):
                try:
                    self.replay_buffer.load(buf_path)
                    logger.info(f"加载经验池: {len(self.replay_buffer)}条")
                    break
                except Exception as e:
                    logger.warning(f"经验池加载失败({_name}): {e}")

    def _save_checkpoint(self):
        """安全保存模型和训练状态（先写临时文件再覆盖，防止OOM导致文件损坏）"""
        # 保存模型
        model_path = os.path.join(self.model_dir, 'model.pt')
        model_tmp = model_path + '.tmp'
        self.model.save_checkpoint(
            model_tmp,
            step=self.global_step,
            extra={'elo': self.elo_system.get_elo('current')}
        )
        os.replace(model_tmp, model_path)  # 原子覆盖

        # 保存训练状态
        state_path = os.path.join(self.model_dir, 'training_state.pt')
        state_tmp = state_path + '.tmp'
        try:
            torch.save({
                'step': self.global_step,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'total_games_self': self.total_games_self,
                'total_games_trad': self.total_games_trad,
                'total_games_human': self.total_games_human,
                'total_nn_wins': self.total_nn_wins,
                'auto_params': {
                    'mcts_simulations': self.auto_params.mcts_simulations,
                    'temperature': self.auto_params.temperature,
                    'dirichlet_epsilon': self.auto_params.dirichlet_epsilon,
                    'c_puct': self.auto_params.c_puct,
                    'games_per_iteration': self.auto_params.games_per_iteration,
                },
                'elo_current': self.elo_system.get_elo('current'),
                'elo_best': self.elo_system.get_elo('best'),
                'trad_adjuster': self.adjuster.state_dict(),
                'trad_win_rate_history': self.trad_win_rate_history[-300:],
                'trad_initial_depth': int(self.trad_depth),
                'base_lr': float(self.base_lr),
            }, state_tmp)
            os.replace(state_tmp, state_path)
        except Exception:
            if os.path.exists(state_tmp):
                os.remove(state_tmp)

        # 保存经验池（让重启后能接着训练，不丢数据）
        buf_path = os.path.join(self.model_dir, 'replay_buffer.npz')
        try:
            self.replay_buffer.save(buf_path)
        except Exception as e:
            logger.warning(f"经验池保存失败: {e}")

    def _split_round_games(self, total_games: int):
        """把“每轮对弈局数”按采样权重拆分给 self / trad（总数 = 配置值）。"""
        total = max(0, int(total_games))
        has_self = 'self' in self.modes
        has_trad = 'trad' in self.modes
        if total == 0:
            return 0, 0
        if has_self and not has_trad:
            return total, 0
        if has_trad and not has_self:
            return 0, total
        if not has_self and not has_trad:
            return 0, 0
        if total == 1:
            self._round_split_toggle = 1 - self._round_split_toggle
            return (1, 0) if self._round_split_toggle == 0 else (0, 1)
        ws = max(0.0, float(self.replay_buffer.sampling_weights.get('self', 1.0)))
        wt = max(0.0, float(self.replay_buffer.sampling_weights.get('trad', 1.0)))
        if ws + wt <= 0:
            ws = wt = 1.0
        self_n = int(round(total * ws / (ws + wt)))
        self_n = max(1, min(total - 1, self_n))
        return self_n, total - self_n

    def _generate_self_play_data(self, num_games: int = 1):
        """生成自我对弈数据（使用智能调控参数）"""
        ap = self.auto_params.get_params()
        worker = SelfPlayWorker(
            model=self.model,
            num_simulations=ap.mcts_simulations,
            device=self.device,
            temperature=ap.temperature,
            temperature_cutoff=ap.temperature_cutoff,
            dirichlet_alpha=ap.dirichlet_alpha,
            dirichlet_epsilon=ap.dirichlet_epsilon,
            c_puct=ap.c_puct,
        )
        for _ in range(num_games):
            if not self.running or self.paused:
                break
            _t0 = time.perf_counter()
            data = worker.play_game()
            logger.info(
                f"自我对弈一局: {time.perf_counter() - _t0:.1f}s ({len(data)}步)")
            self.replay_buffer.add_batch(data)
            self.total_games_self += 1

    def _record_trad_result(self, nn_won: bool, count_win: bool = True):
        """记录一局 NN vs 传统AI 的结果，并维护供 GUI 实时显示的滚动胜率曲线。"""
        self.adjuster.record_result(nn_won)
        if nn_won and count_win:
            self.total_nn_wins += 1
        results = self.adjuster.recent_results
        wins = sum(1 for r in results if r)
        total = len(results)
        rate = wins / total if total > 0 else 0.0
        self._trad_hist_point += 1
        self.trad_win_rate_history.append({
            'point': self._trad_hist_point,
            'step': self.global_step,
            'win_rate': rate,
            'wins': wins,
            'total': total,
            'level': self.adjuster.current_level,
            'depth': self.adjuster.current_depth,
        })
        if len(self.trad_win_rate_history) > 1000:
            self.trad_win_rate_history = self.trad_win_rate_history[-1000:]

    def _generate_traditional_data(self, num_games: int = 1):
        """生成传统AI对抗数据（C++ 引擎，按动态难度配置搜索）"""
        engine_cfg = self.adjuster.get_engine_config()
        ap = self.auto_params.get_params()
        # 与自对弈使用同一套当前 MCTS 次数，不再硬编码 min(50, ...)
        train_mcts = max(1, int(ap.mcts_simulations))
        worker = TraditionalOpponentWorker(
            model=self.model,
            trad_depth=engine_cfg['max_depth'],
            mcts_simulations=train_mcts,
            device=self.device,
            engine_config=engine_cfg,
        )
        for i in range(num_games):
            if not self.running or self.paused:
                break
            # 每局开始前清掉引擎的跨局面搜索状态
            if hasattr(worker.trad_ai, 'new_game'):
                worker.trad_ai.new_game()
            # 传统AI始终执黑先手（走天元），引导神经网络学习中盘应对
            _t0 = time.perf_counter()
            data = worker.play_game(nn_as_black=False)
            _elapsed = time.perf_counter() - _t0
            logger.info(
                f"NN vs 传统AI 一局: {_elapsed:.1f}s "
                f"(NN思考 {worker.last_nn_time:.1f}s, "
                f"传统AI落子合计 {worker.last_trad_time:.2f}s, "
                f"{len(data)}步)")
            self.replay_buffer.add_batch(data)
            self.total_games_trad += 1

            nn_won = bool(getattr(worker, 'last_nn_won', False))
            self._record_trad_result(nn_won)

            if self.adjuster.should_adjust():
                self.adjuster.adjust()

    def _train_step(self) -> Dict[str, float]:
        """
        单步训练（PER + 数据增强 + 梯度累积）。

        修复点：
          * PER 使用真正的按优先级概率无放回采样与 IS 权重；
          * 数据增强后按原始样本映射 IS 权重，且不超过 max_train_samples；
          * 用每条样本自己的 TD-error 更新优先级，而不是整批 loss 一个数。
        """
        min_train_samples = 64
        buf_size = len(self.replay_buffer)
        if buf_size < min_train_samples:
            return {}

        self.model.train()

        # ── 自适应采样（按显存安全上限裁剪） ──
        do_aug = (self.augmentation_enabled
                  and min(buf_size, self.batch_size) >= 32
                  and self.max_train_samples >= 16)
        if do_aug:
            # 增强后样本数 = 8 * base ≤ max_train_samples
            base_limit = max(1, self.max_train_samples // 8)
            actual_batch = min(buf_size, self.batch_size, base_limit)
        else:
            actual_batch = min(buf_size, self.batch_size, self.max_train_samples)

        (states, policy_targets, value_targets,
         indices, sample_weights) = self.replay_buffer.sample_with_weights(actual_batch)
        self._last_sampled_indices = indices
        if len(indices) == 0:
            return {}

        # ── 数据增强（8倍扩增），权重按同一顺序扩展 ──
        if do_aug:
            states, policy_targets, value_targets = DataAugmentation.augment_batch(
                states, policy_targets, value_targets
            )
            sample_weights = np.repeat(sample_weights, 8)[:len(states)]

        batch_total = len(states)
        states = torch.from_numpy(states).to(self.device)
        policy_targets = torch.from_numpy(policy_targets).to(self.device)
        value_targets = torch.from_numpy(value_targets).to(self.device)
        sample_weights_t = torch.from_numpy(
            np.asarray(sample_weights, dtype=np.float32)).to(self.device)

        # ── 梯度累积 ──
        accumulated_loss = 0.0
        accumulated_policy_loss = 0.0
        accumulated_value_loss = 0.0
        td_chunks: List[torch.Tensor] = []

        # 计算每份大小
        per_step = (batch_total + self.gradient_accumulation_steps - 1) // self.gradient_accumulation_steps

        self.optimizer.zero_grad()

        for step_idx in range(self.gradient_accumulation_steps):
            start = step_idx * per_step
            end = min(start + per_step, batch_total)
            if start >= end:
                break

            s = states[start:end]
            p = policy_targets[start:end]
            v = value_targets[start:end]
            w = sample_weights_t[start:end]

            if self.mixed_precision and self.scaler is not None:
                with autocast('cuda'):
                    policy_logits, values = self.model(s)
                    p_loss_vec = F.cross_entropy(policy_logits, p, reduction='none').float()
                    v_loss_vec = F.mse_loss(values.float(), v.float(), reduction='none').reshape(-1)
                    w_f = w.float()
                    policy_loss = (p_loss_vec * w_f).mean()
                    value_loss = (v_loss_vec * w_f).mean()
                    total_loss = (policy_loss + value_loss) / self.gradient_accumulation_steps
                self.scaler.scale(total_loss).backward()
            else:
                policy_logits, values = self.model(s)
                p_loss_vec = F.cross_entropy(policy_logits, p, reduction='none').float()
                v_loss_vec = F.mse_loss(values.float(), v.float(), reduction='none').reshape(-1)
                w_f = w.float()
                policy_loss = (p_loss_vec * w_f).mean()
                value_loss = (v_loss_vec * w_f).mean()
                total_loss = (policy_loss + value_loss) / self.gradient_accumulation_steps
                total_loss.backward()

            with torch.no_grad():
                td_chunks.append((values.detach().float() - v.float()).abs().reshape(-1).cpu())

            accumulated_loss += total_loss.item() * self.gradient_accumulation_steps
            accumulated_policy_loss += policy_loss.item()
            accumulated_value_loss += value_loss.item()

        # ── 梯度裁剪 / 优化器步进 ──
        if self.mixed_precision and self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

        # ── 学习率预热 + 调度 ──
        if self.global_step < self.warmup_steps:
            lr_scale = (self.global_step + 1) / max(1, self.warmup_steps)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.base_lr * lr_scale
        else:
            self.scheduler.step()

        self.global_step += 1

        # ── 更新 PER 优先级（每条样本自己的 TD-error） ──
        if td_chunks and len(indices) > 0:
            td_all = torch.cat(td_chunks).numpy()
            if do_aug:
                n_base = len(indices)
                usable = min(len(td_all), n_base * 8)
                td_all = td_all[:usable]
                if usable < n_base * 8:
                    # 异常兜底：按已有数量逐条映射
                    td_per_base = np.zeros(n_base, dtype=np.float32)
                    counts = np.zeros(n_base, dtype=np.float32)
                    for j in range(usable):
                        bi = j // 8
                        td_per_base[bi] += td_all[j]
                        counts[bi] += 1
                    td_all = np.divide(td_per_base, np.maximum(counts, 1))
                else:
                    td_all = td_all.reshape(n_base, 8).mean(axis=1)
            self.replay_buffer.update_priority(indices, td_all[:len(indices)])

        # 日志（每 10 步）
        if self.global_step % 10 == 0:
            logger.info(
                f"训练步 {self.global_step} | "
                f"loss={accumulated_loss:.4f} "
                f"(p={accumulated_policy_loss:.4f}, v={accumulated_value_loss:.4f}) | "
                f"batch={batch_total} ({actual_batch}×{'8' if do_aug else '1'}) | "
                f"buffer={buf_size} | "
                f"lr={self.optimizer.param_groups[0]['lr']:.6f}, "
                f"warmup={self.global_step}/{self.warmup_steps}"
            )

        return {
            'total_loss': accumulated_loss,
            'policy_loss': accumulated_policy_loss,
            'value_loss': accumulated_value_loss,
            'learning_rate': self.optimizer.param_groups[0]['lr'],
        }

    def _train_immediately(self, min_samples: int = 64):
        """
        立即执行若干训练步（边生成数据边训练，确保图表及时更新）。

        与 _train_step 不同，此方法：
          - 自动决定训练步数（根据经验池大小）
          - 记录 loss 到 history
          - 保存最后 loss 供 auto_params.update 使用
        """
        buf_size = len(self.replay_buffer)
        if buf_size < min_samples:
            return

        # 根据经验池大小决定训练步数：刚起步时少训练，池子大了多训练
        if buf_size < self.batch_size:
            steps = 1
        else:
            steps = min(5, buf_size // min_samples)

        for _ in range(steps):
            if not self.running:
                break
            loss_info = self._train_step()
            if loss_info:
                self.loss_history.append({**loss_info, 'step': self.global_step})
                self._last_loss_info = loss_info

        # 训练后清理 GPU 缓存，防止显存溢出
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    def _evaluate_models(self, num_games: int = 50) -> Dict[str, float]:
        """评估当前模型 vs 最佳模型（交替执黑/执白，关闭探索噪声，确定性选点）。"""
        wins = 0
        losses = 0
        draws = 0
        wins_as_black = 0
        wins_as_white = 0
        games_as_black = 0
        games_as_white = 0

        for i in range(num_games):
            game = GomokuGame()
            mcts_current = MCTS(model=self.model, num_simulations=200, device=self.device)
            mcts_best = MCTS(model=self.best_model, num_simulations=200, device=self.device)
            current_as_black = (i % 2 == 0)
            if current_as_black:
                games_as_black += 1
            else:
                games_as_white += 1

            move_count = 0
            while not game.game_over:
                if game.current_player == BLACK:
                    mcts = mcts_current if current_as_black else mcts_best
                else:
                    mcts = mcts_best if current_as_black else mcts_current
                action_probs, _ = mcts.search(
                    game, temperature=0.0, add_dirichlet_noise=False)
                move = get_best_move_from_probs(action_probs, game, deterministic=True)
                if move == (-1, -1):
                    break
                game.make_move(move[0], move[1])
                move_count += 1
                if move_count > 300:
                    break

            if game.winner == 0:
                draws += 1
            else:
                current_won = ((game.winner == BLACK) == current_as_black)
                if current_won:
                    wins += 1
                    if current_as_black:
                        wins_as_black += 1
                    else:
                        wins_as_white += 1
                else:
                    losses += 1

        win_rate = wins / max(1, num_games)
        return {
            'wins': wins, 'losses': losses, 'draws': draws,
            'win_rate': win_rate,
            'wins_as_black': wins_as_black, 'wins_as_white': wins_as_white,
            'games_as_black': games_as_black, 'games_as_white': games_as_white,
            'win_rate_black': wins_as_black / max(1, games_as_black),
            'win_rate_white': wins_as_white / max(1, games_as_white),
        }

    def _auto_evaluate_vs_traditional(self, num_games: int = 100) -> Dict[str, Any]:
        """
        自动评估神经网络 vs 传统AI（C++ 引擎，使用当前动态难度配置）。
        """
        engine_cfg = self.adjuster.get_engine_config()
        logger.info(f"开始自动评估: NN vs 传统AI "
                    f"({profile_summary(engine_cfg)}), 共{num_games}局")

        nn_wins = 0
        trad_wins = 0
        draws = 0
        total_time = 0.0

        eval_mcts = max(1, int(self.auto_params.get_params().mcts_simulations))
        worker = TraditionalOpponentWorker(
            model=self.model,
            trad_depth=engine_cfg['max_depth'],
            mcts_simulations=eval_mcts,
            device=self.device,
            engine_config=engine_cfg,
        )

        nn_wins_black = 0
        nn_wins_white = 0
        games_nn_black = 0
        games_nn_white = 0

        for i in range(num_games):
            # 先后手交替，抵消五子棋先手优势；评估时无噪声、确定性选点
            nn_as_black = (i % 2 == 0)
            if hasattr(worker.trad_ai, 'new_game'):
                worker.trad_ai.new_game()

            t0 = time.time()
            worker.play_game(nn_as_black=nn_as_black, eval_mode=True)
            elapsed = time.time() - t0
            total_time += elapsed

            winner = int(getattr(worker, 'last_winner', 0) or 0)
            nn_won = bool(getattr(worker, 'last_nn_won', False))
            if nn_as_black:
                games_nn_black += 1
                if nn_won:
                    nn_wins_black += 1
            else:
                games_nn_white += 1
                if nn_won:
                    nn_wins_white += 1

            if winner == 0:
                draws += 1
            elif nn_won:
                nn_wins += 1
            else:
                trad_wins += 1
            self._record_trad_result(nn_won, count_win=False)

            if (i + 1) % 10 == 0:
                wr = nn_wins / (i + 1) if (i + 1) > 0 else 0
                logger.info(f"  评估: {i + 1}/{num_games} | "
                            f"NN胜: {nn_wins} | 传统AI胜: {trad_wins} | "
                            f"胜率: {wr:.2%} | "
                            f"平均耗时: {total_time / (i + 1):.2f}s/局")

        nn_win_rate = nn_wins / num_games if num_games > 0 else 0
        avg_time = total_time / num_games if num_games > 0 else 0

        adjust_info = self.adjuster.adjust()
        new_profile = self.adjuster.get_engine_config()

        result = {
            'nn_wins': nn_wins,
            'trad_wins': trad_wins,
            'draws': draws,
            'nn_win_rate': nn_win_rate,
            'nn_win_rate_black': nn_wins_black / max(1, games_nn_black),
            'nn_win_rate_white': nn_wins_white / max(1, games_nn_white),
            'nn_wins_black': nn_wins_black, 'nn_wins_white': nn_wins_white,
            'games_nn_black': games_nn_black,
            'games_nn_white': games_nn_white,
            'total_games': num_games,
            'avg_time_per_game': round(avg_time, 3),
            'trad_depth_before': adjust_info.get('old_depth', self.adjuster.current_depth),
            'trad_depth_after': adjust_info.get('new_depth', self.adjuster.current_depth),
            'trad_level_before': adjust_info.get('old_level', self.adjuster.current_level),
            'trad_level_after': adjust_info.get('new_level', self.adjuster.current_level),
            'depth_adjusted': adjust_info.get('adjusted', False),
            'trad_profile': new_profile,
        }

        logger.info(f"自动评估完成: NN胜率={nn_win_rate:.2%} "
                    f"({nn_wins}W/{trad_wins}L/{draws}D) | "
                    f"执黑 {nn_wins_black}/{games_nn_black} "
                    f"执白 {nn_wins_white}/{games_nn_white} | "
                    f"传统AI: L{result['trad_level_before']}({result['trad_depth_before']}层)"
                    f"→L{result['trad_level_after']}({result['trad_depth_after']}层) "
                    f"| 平均耗时: {avg_time:.2f}s/局")

        return result

    def train_loop(self, total_steps: int = None, games_per_iteration: int = None):
        """
        主训练循环 v2.0（智能自动调参 + 硬件自适应）。

        Args:
            total_steps: 总训练步数
            games_per_iteration: 每轮生成的对局数（若为None，由智能控制器自动决定）
        """
        if total_steps is None:
            total_steps = self.config.get('training', {}).get('total_steps', 500000)

        self.running = True
        self.paused = False
        self.stop_reason = None
        self.last_error = None
        start_time = time.time()
        last_save_time = start_time
        last_eval_time = start_time
        last_params_log_time = start_time
        eval_interval_seconds = 600

        # 如果 GPU 显存 > 4GB，每 300 秒评估一次（更快反馈）
        if self.device.type == 'cuda':
            try:
                gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if gpu_mem >= 6:
                    eval_interval_seconds = 300  # 更快评估周期
            except Exception:
                pass

        logger.info(f"开始训练循环. 计划参考步数: {total_steps}（仅用于进度/学习率调度，"
                    f"不会自动停止；需手动停止）. 模式: {self.modes}")
        logger.info(f"设备: {self.device}, Batch: {self.batch_size}, "
                    f"有效Batch: {self.effective_batch_size}")
        logger.info(f"自动保存: 每{self.save_interval_minutes}分钟 | "
                    f"自动评估: 每{eval_interval_seconds}秒")
        logger.info(f"智能调参: 已启用 | 优先经验回放: 已启用 | "
                    f"数据增强: {'已启用' if self.augmentation_enabled else '已禁用'}")

        self._reached_planned_steps_notified = False
        try:
            # 训练只由用户手动停止（或发生不可恢复错误时终止）；
            # total_steps 只作为进度条与学习率调度的参考，不会自动结束训练。
            while self.running:
                if self.paused:
                    time.sleep(1)
                    continue

                oom_error = None
                try:
                        # ── 获取智能调控参数 ──
                        ap = self.auto_params.get_params()
                        # 每轮总对局数：保持用户设定值（仅 OOM 降级时才由自适应值接管）
                        if self._oom_count > 0:
                            auto_games = self._auto_games_current
                        elif games_per_iteration is not None:
                            auto_games = games_per_iteration
                        else:
                            auto_games = ap.games_per_iteration

                        # ── 生成训练数据 + 立即训练（边生成边训练，图表实时更新） ──
                        min_train = 64
                        self_n, trad_n = self._split_round_games(auto_games)

                        if 'self' in self.modes and self_n > 0:
                            self._generate_self_play_data(self_n)
                            self._train_immediately(min_train)

                        if 'trad' in self.modes and trad_n > 0:
                            self._generate_traditional_data(trad_n)
                            self._train_immediately(min_train)

                        # ── 智能参数更新 ──
                        self.auto_params.update(
                            global_step=self.global_step,
                            total_steps=total_steps,
                            loss_info=getattr(self, '_last_loss_info', {}),
                            win_rate=self.adjuster.get_win_rate(),
                            buffer_size=len(self.replay_buffer),
                        )

                        if (self.global_step >= total_steps
                                and not self._reached_planned_steps_notified):
                            self._reached_planned_steps_notified = True
                            logger.info(
                                f"已达到计划参考步数 {total_steps}（当前 {self.global_step}），"
                                f"训练不会自动停止，将继续运行直到手动停止")

                        # ── 进度日志 ──
                        if self.global_step % 100 == 0:
                            buf_stats = self.replay_buffer.get_stats()
                            ap_summary = self.auto_params.get_summary()
                            li = getattr(self, '_last_loss_info', {})
                            logger.info(
                                f"步 {self.global_step}/{total_steps} | "
                                f"Loss: {li.get('total_loss', 0):.4f} | "
                                f"Buffer: {buf_stats['total']} | "
                                f"LR: {li.get('learning_rate', 0):.6f}"
                            )
                            logger.info(
                                f"  自动: phase={ap_summary['phase']} | "
                                f"MCTS={ap_summary['mcts_simulations']} | "
                                f"温度={ap_summary['temperature']:.3f} | "
                                f"噪声={ap_summary['dirichlet_epsilon']:.3f} | "
                                f"PUCT={ap_summary['c_puct']:.2f} | "
                                f"局/轮={ap_summary['games_per_iteration']} | "
                                f"传统AI={profile_summary(self.adjuster.get_engine_config())}"
                            )

                        # ── 定期评估 ──
                        if self.global_step > 0 and self.global_step % self.eval_interval_steps == 0:
                            logger.info("评估模型中...")
                            eval_result = self._evaluate_models(num_games=50)
                            self.win_rate_history.append({
                                'step': self.global_step,
                                **eval_result,
                            })
                            self._save_checkpoint()
                            if eval_result['win_rate'] > 0.55:
                                self.elo_system.update('current', 'best', 50)
                                # 复制最佳模型
                                self.best_model.load_state_dict(self.model.state_dict())

                        # ── 定时自动保存 ──
                        elapsed = time.time() - last_save_time
                        if elapsed > self.save_interval_minutes * 60:
                            self._save_checkpoint()
                            last_save_time = time.time()

                        # ── 定时自动评估 NN vs 传统AI ──
                        eval_elapsed = time.time() - last_eval_time
                        if eval_elapsed > eval_interval_seconds and len(self.replay_buffer) >= self.batch_size * 2:
                            logger.info(f"自动评估: {self.auto_eval_games}局 NN vs 传统AI...")
                            eval_vs_trad = self._auto_evaluate_vs_traditional(num_games=self.auto_eval_games)
                            self.win_rate_history.append({
                                'step': self.global_step,
                                'type': 'auto_eval_vs_trad',
                                **eval_vs_trad,
                            })
                            last_eval_time = time.time()

                        # ── 自适应恢复：显存空闲时逐步恢复被OOM降低的参数 ──
                        if self.device.type == 'cuda' and self._oom_count > 0:
                            if self.global_step - self._last_restore_check >= self._restore_interval:
                                self._try_restore_params()
                                self._last_restore_check = self.global_step

                        # ── 参数日志（每 5 分钟） ──
                        params_elapsed = time.time() - last_params_log_time
                        if params_elapsed > 300:
                            ap_summary = self.auto_params.get_summary()
                            logger.info(f"[自动参数] {ap_summary}")
                            last_params_log_time = time.time()

                except KeyboardInterrupt:
                    logger.info("训练被用户中断")
                    self.stop_reason = 'stopped'
                    break
                except RuntimeError as exc:
                    msg = str(exc)
                    if 'out of memory' in msg.lower():
                        oom_error = msg
                    else:
                        logger.error(f"训练错误 (step={self.global_step}): {msg}",
                                     exc_info=True)
                        self.stop_reason = f'error: {msg}'
                        self.last_error = msg
                        raise
                except Exception as exc:
                    logger.error(f"训练错误 (step={self.global_step}): {exc}",
                                 exc_info=True)
                    self.stop_reason = f'error: {exc}'
                    self.last_error = str(exc)
                    raise

                if oom_error is not None:
                    # 注意：此时 except 块已结束，异常 traceback 释放，
                    # _train_step 里的激活张量才会真正被回收。
                    gc.collect()
                    if self.device.type == 'cuda':
                        torch.cuda.empty_cache()
                    logger.warning(
                        f"⚠️ 训练显存不足 (step={self.global_step})，"
                        f"清理显存并降级后重试")
                    if not self._handle_oom(total_steps, games_per_iteration):
                        msg = f"OOM 恢复失败（已尝试 {self._oom_count} 次）"
                        logger.error(f"❌ {msg}，训练终止")
                        self.stop_reason = f'error: {msg}'
                        self.last_error = msg
                        raise RuntimeError(msg)
                    gc.collect()
                    if self.device.type == 'cuda':
                        torch.cuda.empty_cache()
                    time.sleep(0.2)
                    continue

        finally:
            if self.stop_reason is None:
                # 循环只会在 self.running 被置为 False（手动停止）时正常退出
                self.stop_reason = 'stopped'
            try:
                self._save_checkpoint()
            except Exception as save_err:
                logger.error(f"保存检查点失败: {save_err}", exc_info=True)
            logger.info(f"训练已停止 (step={self.global_step}, 原因={self.stop_reason})")

    def _try_restore_params(self):
        """
        显存空闲时逐步恢复被 OOM 降低的参数。

        每 500 步检查一次 GPU 显存使用率：
          - 使用率 < 60% → 尝试恢复一级参数
          - 被标记为 unsafe 的级别跳过
        """
        if not torch.cuda.is_available():
            return

        try:
            allocated = torch.cuda.memory_allocated(0)
            total = torch.cuda.get_device_properties(0).total_memory
            usage = allocated / total if total > 0 else 1.0
        except Exception:
            return

        if usage > 0.65:  # 显存占用仍高，不恢复
            return

        restored_anything = False

        # 恢复顺序：先恢复对显存影响最小的
        # 1. games_per_iteration
        if self._oom_count > 0 and self._auto_games_current < self._target_games:
            if 'games' not in self._oom_unsafe_levels:
                old = self._auto_games_current
                self._auto_games_current = min(
                    self._target_games, self._auto_games_current + 1)
                logger.info(f"   ✅ 恢复每轮对弈局数: {old} → {self._auto_games_current}")
                restored_anything = True

        # 2. batch_size
        if self._oom_count > 0 and self.batch_size < self._target_batch_size:
            if 'batch' not in self._oom_unsafe_levels:
                old = self.batch_size
                self.batch_size = min(
                    self._target_batch_size, self.batch_size * 2)
                logger.info(f"   ✅ 恢复 batch_size: {old} → {self.batch_size}")
                restored_anything = True

        # 3. 数据增强
        if not self.augmentation_enabled and self._target_augmentation:
            if 'aug' not in self._oom_unsafe_levels:
                self.augmentation_enabled = True
                logger.info(f"   ✅ 恢复数据增强")
                restored_anything = True

        if restored_anything:
            if self.augmentation_enabled:
                self.effective_batch_size = min(
                    self.batch_size, max(8, self.max_train_samples // 8)) * 8
            else:
                self.effective_batch_size = min(self.batch_size, self.max_train_samples)
            self.effective_batch_size *= self.gradient_accumulation_steps
            torch.cuda.empty_cache()
            logger.info(f"   当前显存使用率: {usage*100:.0f}%")

    def _handle_oom(self, total_steps, games_per_iteration) -> bool:
        """OOM 自动恢复：逐级降级。返回 True 表示可以继续训练。

        注意：本方法不再递归调用 train_loop。调用方（train_loop）在异常块
        结束后已经释放了失败的 _train_step 帧，这里的降级和重试才真正有效。
        """
        self._oom_count += 1
        oom_count = self._oom_count
        logger.warning(f"⚠️ OOM #{oom_count} at step={self.global_step}，正在保存数据并降级...")
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        # ── 先保存数据防止丢失（包含经验池） ──
        try:
            self._save_checkpoint()
            logger.info(f"   模型与经验池已安全保存 (step={self.global_step})")
        except Exception as save_err:
            logger.warning(f"   模型保存失败: {save_err}")

        # ── 同步降低每轮对弈局数（写回成员，重新进入循环后生效） ──
        old_games = self._auto_games_current
        if oom_count <= 2:
            self._auto_games_current = max(1, self._auto_games_current - 1)
        else:
            self._auto_games_current = 1
        if old_games != self._auto_games_current:
            logger.info(f"   每轮对弈局数: {old_games} → {self._auto_games_current}")

        # ── 逐级降级 ──
        if oom_count == 1:
            # 第一级：单步样本上限与 batch_size 砍半
            self._oom_unsafe_levels.add('batch')
            old_lim = self.max_train_samples
            self.max_train_samples = max(32, self.max_train_samples // 2)
            old_bs = self.batch_size
            self.batch_size = max(16, self.batch_size // 2)
            self.gradient_accumulation_steps = min(4, self.gradient_accumulation_steps * 2)
            logger.info(f"   单步样本上限: {old_lim} → {self.max_train_samples}")
            logger.info(f"   batch_size: {old_bs} → {self.batch_size}")
            logger.info(f"   梯度累积: → {self.gradient_accumulation_steps}")

        elif oom_count == 2:
            # 第二级：关闭数据增强
            self._oom_unsafe_levels.add('aug')
            self.augmentation_enabled = False
            logger.info(f"   数据增强: 已关闭")

        elif oom_count == 3:
            # 第三级：单步样本上限再砍半
            self._oom_unsafe_levels.add('samples_2')
            old_lim = self.max_train_samples
            self.max_train_samples = max(16, self.max_train_samples // 2)
            old_bs = self.batch_size
            self.batch_size = max(8, self.batch_size // 2)
            logger.info(f"   单步样本上限: {old_lim} → {self.max_train_samples}")
            logger.info(f"   batch_size: {old_bs} → {self.batch_size}")

        elif oom_count == 4:
            # 第四级：缩小网络（减少通道数与残差块，关闭 SE）
            self._oom_unsafe_levels.add('network')
            logger.info("   缩小网络以减少显存占用...")
            self._shrink_network()
            old_lim = self.max_train_samples
            self.max_train_samples = max(16, self.max_train_samples // 2)
            logger.info(f"   单步样本上限: {old_lim} → {self.max_train_samples}")

        elif oom_count == 5:
            # 第五级：关闭混合精度，继续减样本
            self._oom_unsafe_levels.add('amp')
            self.mixed_precision = False
            self.scaler = None
            old_lim = self.max_train_samples
            self.max_train_samples = max(16, self.max_train_samples // 2)
            logger.info("   混合精度: 已关闭")
            logger.info(f"   单步样本上限: {old_lim} → {self.max_train_samples}")

        else:
            return False

        # 重新计算有效批大小
        if self.augmentation_enabled:
            self.effective_batch_size = min(
                self.batch_size, max(8, self.max_train_samples // 8)) * 8
        else:
            self.effective_batch_size = min(self.batch_size, self.max_train_samples)
        self.effective_batch_size *= self.gradient_accumulation_steps
        logger.info(
            f"   降级完成: batch={self.batch_size}, 单步上限={self.max_train_samples}, "
            f"有效Batch={self.effective_batch_size}, "
            f"增强={'开' if self.augmentation_enabled else '关'}, "
            f"AMP={'开' if self.mixed_precision else '关'}")
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        return True

    def _shrink_network(self) -> bool:
        """缩小网络结构并重建优化器 / 最佳模型（保持权重形状兼容的部分）。"""
        try:
            from network import GomokuNet
            from torch import optim

            old_filters = self.model.num_filters
            old_blocks = self.model.num_res_blocks
            new_filters = max(16, old_filters // 2)
            new_blocks = max(2, old_blocks - 2)
            policy_ch = self.model.policy_conv.out_channels
            value_ch = self.model.value_conv.out_channels
            value_hidden = self.model.value_fc1.out_features

            new_model = GomokuNet(
                num_filters=new_filters,
                num_res_blocks=new_blocks,
                policy_channels=policy_ch,
                value_channels=value_ch,
                value_hidden=value_hidden,
                use_se=False,
            )
            old_sd = {k: v.detach().cpu().clone()
                      for k, v in self.model.state_dict().items()}
            new_sd = new_model.state_dict()
            for k in new_sd:
                if k in old_sd and old_sd[k].shape == new_sd[k].shape:
                    new_sd[k] = old_sd[k]
            new_model.load_state_dict(new_sd)
            new_model = new_model.to(self.device)
            self.model = new_model

            # best_model 同步结构，避免后续评估 state_dict 形状不匹配
            best = GomokuNet(
                num_filters=new_filters,
                num_res_blocks=new_blocks,
                policy_channels=policy_ch,
                value_channels=value_ch,
                value_hidden=value_hidden,
                use_se=False,
            ).to(self.device)
            best.load_state_dict(new_model.state_dict())
            self.best_model = best

            self._rebuild_optimizer_and_scheduler()

            logger.info(f"   网络: {old_filters}ch/{old_blocks}blocks → "
                        f"{new_filters}ch/{new_blocks}blocks, SE已关闭")
            return True
        except Exception as net_err:
            logger.warning(f"   网络缩小失败: {net_err}")
            return False

    def stop(self):
        self.running = False

    def pause(self):
        self.paused = True
        logger.info("训练已暂停")

    def resume(self):
        self.paused = False
        logger.info("训练已恢复")

    def get_status(self) -> Dict[str, Any]:
        """获取训练状态"""
        total_games = self.total_games_self + self.total_games_trad + self.total_games_human
        recent_results = self.adjuster.recent_results
        recent_wins = sum(1 for r in recent_results if r)
        recent_total = len(recent_results)
        recent_win_rate = recent_wins / recent_total if recent_total > 0 else 0

        return {
            'global_step': self.global_step,
            'running': self.running,
            'paused': self.paused,
            'stop_reason': self.stop_reason,
            'last_error': self.last_error,
            'buffer_size': len(self.replay_buffer),
            'buffer_stats': self.replay_buffer.get_stats(),
            'total_games_self': self.total_games_self,
            'total_games_trad': self.total_games_trad,
            'total_games_human': self.total_games_human,
            'total_games': total_games,
            'total_wins': self.total_nn_wins,
            'recent_wins': recent_wins,
            'recent_win_rate': recent_win_rate,
            'trad_depth': self.adjuster.current_depth,
            'trad_level': self.adjuster.current_level,
            'trad_profile': self.adjuster.get_engine_config(),
            'trad_target_win_rate': self.adjuster.target_win_rate,
            'trad_win_rate': recent_win_rate if recent_total > 0 else 0.0,
            'trad_recent_wins': recent_wins,
            'trad_recent_total': recent_total,
            'trad_win_rate_history': (self.trad_win_rate_history[-300:]
                                      if self.trad_win_rate_history else []),
            'elo_current': self.elo_system.get_elo('current'),
            'elo_best': self.elo_system.get_elo('best'),
            'auto_params': self.auto_params.get_summary(),
            'loss_history': self.loss_history[-100:] if self.loss_history else [],
            'win_rate_history': self.win_rate_history[-20:] if self.win_rate_history else [],
        }
