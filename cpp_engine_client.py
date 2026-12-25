"""
C++ 五子棋搜索引擎客户端
==========================

把 GomokuAI（https://github.com/iamlinxuhan/GomokuAI）中的 C++ 计算核心（``cpp/src``，编译为 15×15 的
``gomoku_engine_15``）接入本项目。

协议与该项目的 C++ 引擎一致：本地 TCP 长连接、一行一条 JSON。
- ``{"type":"hello"}`` 握手并校验棋盘尺寸；
- ``{"type":"compute", ...}`` 下发一次搜索请求，难度参数全部由 Python 侧
  随请求下发（C++ 侧不写死难度表），所以可以在不重启进程的情况下动态
  切换搜索深度 / 时间 / VCF 预算 / 静止搜索层数；
- ``{"type":"reset"}`` 清空置换表等跨局面状态；
- ``{"type":"shutdown"}`` 让服务端退出。

本模块不依赖 torch / numpy，可在任意 Python 环境下单独测试。
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import threading
import time

__all__ = [
    "CxxEngineError",
    "CxxGomokuEngine",
    "find_engine_binary",
    "get_shared_engine",
    "shutdown_shared_engine",
]


class CxxEngineError(RuntimeError):
    """C++ 引擎不可用 / 通信失败。调用方应当捕获并降级。"""


def _project_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def find_engine_binary() -> str | None:
    """按优先级查找 15×15 的 C++ 引擎可执行文件。

    候选顺序：
      1. 环境变量 ``GOMOKU_CPP_ENGINE``（显式指定优先）
      2. ``cpp/build/gomoku_engine_15[.exe]``（本项目的默认构建位置）
      3. ``cpp/build/Release/gomoku_engine_15[.exe]``（MSVC 多配置生成器）
      4. ``cpp/gomoku_engine_15[.exe]``（手工放置）
      5. 旧环境变量 ``GOMOKU_ENGINE``（兼容）
    """
    exe = ".exe" if os.name == "nt" else ""
    roots = [_project_root()]
    candidates = []

    for var in ("GOMOKU_CPP_ENGINE", "GOMOKU_ENGINE"):
        env_path = os.environ.get(var)
        if env_path:
            candidates.append(env_path)

    for root in roots:
        cpp = os.path.join(root, "cpp")
        candidates.extend([
            os.path.join(cpp, "build", f"gomoku_engine_15{exe}"),
            os.path.join(cpp, "build", "Release", f"gomoku_engine_15{exe}"),
            os.path.join(cpp, f"gomoku_engine_15{exe}"),
            os.path.join(cpp, "build", f"gomoku_engine_15{exe}.bin"),
        ])

    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _free_port(host: str = "127.0.0.1") -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, 0))
        return s.getsockname()[1]
    finally:
        s.close()


def _board_to_list(board) -> list:
    tolist = getattr(board, "tolist", None)
    if tolist is not None:
        return tolist()
    return [list(row) for row in board]


class CxxGomokuEngine:
    """到一个 ``gomoku_engine_15`` 服务端进程的持久连接。

    线程安全：所有请求在一把可重入锁下串行发出。协议是严格的一请求一应答
    配对，因此不能并发读写同一条连接。
    """

    def __init__(self, binary_path: str | None = None, host: str = "127.0.0.1"):
        self._binary = binary_path or find_engine_binary()
        if not self._binary or not os.path.isfile(self._binary):
            raise CxxEngineError(
                "找不到 C++ 引擎 gomoku_engine_15"
                "（请先执行 cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release "
                "&& cmake --build cpp/build --target gomoku_engine_15）")
        self._host = host
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._buf = b""
        self._lock = threading.RLock()
        self._closed = False

    # ---- 生命周期 ----

    @property
    def binary_path(self) -> str:
        return self._binary

    def close(self) -> None:
        """尽力关闭服务端（幂等，不抛异常）。"""
        with self._lock:
            self._closed = True
            sock, proc = self._sock, self._proc
            self._sock = None
            self._proc = None
            self._buf = b""
            if sock is not None:
                try:
                    payload = b'{"type":"shutdown"}\n'
                    sock.sendall(payload)
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
            if proc is not None:
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def _drop(self) -> None:
        """丢弃当前连接与进程，下一次请求时重连。"""
        sock, proc = self._sock, self._proc
        self._sock = None
        self._proc = None
        self._buf = b""
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=0.2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    # ---- 连接与握手 ----

    def _ensure(self) -> socket.socket:
        if self._closed:
            raise CxxEngineError("引擎连接已关闭")
        if self._sock is not None:
            return self._sock
        sock, proc = self._spawn_and_wait()
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._handshake(sock)
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
            raise
        self._sock = sock
        self._proc = proc
        self._buf = b""
        return sock

    def _spawn_and_wait(self):
        port = _free_port(self._host)
        try:
            proc = subprocess.Popen(
                [self._binary, "--host", self._host, "--port", str(port)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise CxxEngineError(f"拉起 C++ 引擎失败: {exc}")

        deadline = time.monotonic() + 10.0
        while True:
            if proc.poll() is not None:
                raise CxxEngineError(f"C++ 引擎启动即退出 (code={proc.returncode})")
            try:
                sock = socket.create_connection((self._host, port), timeout=0.5)
                return sock, proc
            except OSError:
                if time.monotonic() >= deadline:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    raise CxxEngineError("C++ 引擎启动超时")
                time.sleep(0.02)

    def _read_line(self, sock: socket.socket, timeout: float) -> dict:
        sock.settimeout(timeout)
        while True:
            pos = self._buf.find(b"\n")
            if pos >= 0:
                raw, self._buf = self._buf[:pos], self._buf[pos + 1:]
                try:
                    return json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    raise CxxEngineError(f"引擎应答不是合法 JSON: {exc}")
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                raise CxxEngineError(f"等待 C++ 引擎应答超时（{timeout:.1f}s）")
            except OSError as exc:
                raise CxxEngineError(f"读取引擎应答失败: {exc}")
            if not chunk:
                raise CxxEngineError("C++ 引擎关闭了连接")
            self._buf += chunk

    def _send(self, sock: socket.socket, obj: dict) -> None:
        line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            sock.sendall(line)
        except OSError as exc:
            raise CxxEngineError(f"发送请求失败: {exc}")

    def _exchange(self, sock: socket.socket, obj: dict, timeout: float) -> dict:
        self._buf = b""
        self._send(sock, obj)
        rep = self._read_line(sock, timeout)
        if rep.get("type") == "error":
            msg = rep.get("error", "未知错误")
            if "没有合法着法" in str(msg):
                return rep
            raise CxxEngineError(f"引擎拒绝请求: {msg}")
        return rep

    def _handshake(self, sock: socket.socket) -> None:
        rep = self._exchange(sock, {"type": "hello"}, 5.0)
        if rep.get("type") != "hello":
            raise CxxEngineError(f"hello 应答异常: {rep.get('type')!r}")
        if int(rep.get("board_size", 0)) != 15:
            raise CxxEngineError(
                f"棋盘尺寸不一致: 引擎是 {rep.get('board_size')}，需要 15")
        size = int(rep.get("board_size", 0))
        n_lines = rep.get("n_lines")
        if n_lines is not None and int(n_lines) != 6 * size - 2:
            raise CxxEngineError(f"线数不一致: {n_lines} != {6 * size - 2}")
        rules = rep.get("rules")
        if rules is not None and rules != "free":
            raise CxxEngineError(f"规则不一致: 引擎是 {rules!r}，需要 'free'")

    # ---- 请求 ----

    def _request(self, obj: dict, timeout: float) -> dict:
        last: Exception | None = None
        for attempt in (0, 1):
            try:
                sock = self._ensure()
                rep = self._exchange(sock, obj, timeout)
                if rep.get("type") == "error":
                    # 没有合法着法：原样返回给调用方处理
                    return rep
                return rep
            except CxxEngineError as exc:
                last = exc
                self._drop()
                if attempt == 1:
                    break
        raise last if last is not None else CxxEngineError("请求失败")

    def reset(self) -> None:
        """清空引擎的置换表 / 历史表等跨局面状态。"""
        with self._lock:
            try:
                rep = self._request({"type": "reset"}, 5.0)
                if rep.get("type") != "ok":
                    raise CxxEngineError(f"reset 应答异常: {rep.get('type')!r}")
            except CxxEngineError:
                # reset 失败不致命：下一次 compute 会自行重连
                pass

    @staticmethod
    def _build_search_request(board, player: int, config: dict) -> dict:
        cfg = config or {}
        req = {
            "type": "compute",
            "board": _board_to_list(board),
            "player": int(player),
            "time_limit": max(0.01, float(cfg.get("time_limit", 1.0))),
            "max_depth": max(1, min(64, int(cfg.get("max_depth", 1)))),
            "vcf_budget": max(0.0, float(cfg.get("vcf_budget", 0.0))),
            "qply": max(0, int(cfg.get("qply", 0))),
            "rules": "free",
        }
        if cfg.get("enhance"):
            req["enhanced"] = 1
            req["lmr"] = 1
            req["extend"] = 1
        bias = cfg.get("bias")
        if bias:
            req["bias_attack"] = float(bias.get("attack", 0.0))
            req["bias_defence"] = float(bias.get("defence", 0.0))
            req["bias_tolerance"] = float(bias.get("tolerance", 0.0))
        return req

    def compute(self, board, player: int, config: dict) -> dict:
        """执行一次搜索。

        Args:
            board: 15×15 的 0/1/2 棋盘（0 空、1 黑、2 白）
            player: 1 或 2
            config: 难度/搜索配置（max_depth / time_limit / vcf_budget / qply /
                    enhance / bias）
        Returns:
            dict：``move``=(row, col) 或 None、``score``、``depth``、``actual_depth``、
            ``nodes``、``nps``、``time_ms``、``reason`` 等。
        """
        req = self._build_search_request(board, player, config)
        timeout = req["time_limit"] + 5.0
        with self._lock:
            rep = self._request(req, timeout)
        if rep.get("type") == "error":
            return {"move": None, "error": rep.get("error", "未知错误")}
        idx = rep.get("idx")
        if idx is None:
            r, c = rep.get("x"), rep.get("y")
        else:
            idx = int(idx)
            r, c = idx // 15, idx % 15
        if r is None or c is None or not (0 <= r < 15 and 0 <= c < 15):
            return {"move": None, "error": "引擎返回了非法坐标"}
        return {
            "move": (int(r), int(c)),
            "score": int(rep.get("score", 0)),
            "depth": int(rep.get("depth", 0)),
            "actual_depth": int(rep.get("actual_depth", 0)),
            "nodes": int(rep.get("nodes", 0)),
            "nps": int(rep.get("nps", 0)),
            "time_ms": float(rep.get("time_ms", 0.0)),
            "reason": rep.get("reason", ""),
        }


# ---------------------------------------------------------------------------
# 进程级共享实例：避免每轮训练 / 每个 worker 重复拉起 C++ 进程
# ---------------------------------------------------------------------------
_SHARED_ENGINE: CxxGomokuEngine | None = None
_SHARED_LOCK = threading.Lock()


def get_shared_engine() -> CxxGomokuEngine:
    """返回进程级共享的 C++ 引擎客户端；首次调用时创建。"""
    global _SHARED_ENGINE
    with _SHARED_LOCK:
        if _SHARED_ENGINE is None:
            _SHARED_ENGINE = CxxGomokuEngine()
        return _SHARED_ENGINE


def shutdown_shared_engine() -> None:
    global _SHARED_ENGINE
    with _SHARED_LOCK:
        eng, _SHARED_ENGINE = _SHARED_ENGINE, None
    if eng is not None:
        try:
            eng.close()
        except Exception:
            pass


atexit.register(shutdown_shared_engine)
