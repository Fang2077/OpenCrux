"""
agent_logger.py — Agent 调试日志系统

所有 Agent 操作（LLM 调用、工具执行、任务调度、错误）统一记录到
DATA_DIR/logs/ 目录下的 JSONL 文件中。

格式: 每行一个 JSON 对象，字段:
  - ts: ISO 时间戳
  - type: 事件类型 (turn_start, llm_request, llm_response, tool_call, tool_result, task_executed, error, conv_save, agent_idle)
  - 各事件特定字段

日志轮转: 单文件最大 5MB，超过后自动 rotate（保留最近 3 个）。
"""

from __future__ import annotations

import json
import os
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from utils import DATA_DIR


# ══════════════════════════════════════════════════════════════════════════════
# AgentLogger — 线程安全的结构化日志器
# ══════════════════════════════════════════════════════════════════════════════

class AgentLogger:
    """
    Agent 操作日志记录器。

    用法:
        logger = AgentLogger("terminal-0")
        logger.turn_start(1, msg_count=5, est_tokens=3200)
        logger.tool_call("ssh_execute", {"command": "ls"}, call_id="call_01")
        logger.tool_result("ssh_execute", "file1\nfile2", elapsed=1.2)
        logger.dispatch_start(pool_size=3)
    """

    def __init__(self, terminal_id: str, base_dir: str | Path | None = None):
        self._tid = terminal_id
        if base_dir is None:
            base_dir = os.path.join(DATA_DIR, "logs")
        self._dir = Path(base_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._max_size = 5 * 1024 * 1024  # 5MB
        self._max_files = 3
        self._path = self._dir / f"agent_{terminal_id}.jsonl"

    # ── Public logging methods ──────────────────────────────────────────────

    def dispatch_start(self, pool_size: int, conv_id: str = "") -> None:
        self._write({
            "type": "dispatch_start",
            "pool_size": pool_size,
            "conv_id": conv_id,
        })

    def dispatch_end(self, pool_size: int, turns: int, reply_len: int,
                     tool_calls: list[str] | None = None) -> None:
        self._write({
            "type": "dispatch_end",
            "pool_size": pool_size,
            "turns": turns,
            "reply_len": reply_len,
            "tool_calls": tool_calls or [],
        })

    def turn_start(self, turn: int, msg_count: int, est_tokens: int) -> None:
        self._write({
            "type": "turn_start",
            "turn": turn,
            "msg_count": msg_count,
            "est_tokens": est_tokens,
        })

    def llm_request(self, turn: int, msg_count: int, est_tokens: int,
                    last_role: str = "") -> None:
        """LLM 请求概要（不含完整消息内容）。"""
        self._write({
            "type": "llm_request",
            "turn": turn,
            "msg_count": msg_count,
            "est_tokens": est_tokens,
            "last_role": last_role,
        })

    def llm_response(self, turn: int, text: str, tool_count: int = 0,
                     finish_reason: str | None = None) -> None:
        payload: dict = {
            "type": "llm_response",
            "turn": turn,
            "text": text[:2000] if text else "",
            "text_len": len(text) if text else 0,
            "tool_calls_count": tool_count,
        }
        if finish_reason:
            payload["finish_reason"] = finish_reason
        self._write(payload)

    def tool_call(self, name: str, args: dict, call_id: str = "", turn: int = 0) -> None:
        # 压缩 args 中过长的值
        safe_args = {}
        for k, v in (args or {}).items():
            s = str(v)
            safe_args[k] = s[:200] + "..." if len(s) > 200 else s
        self._write({
            "type": "tool_call",
            "turn": turn,
            "tool": name,
            "args": safe_args,
            "call_id": call_id,
        })

    def tool_result(self, name: str, result: str, call_id: str = "",
                    elapsed: float = 0, exit_code: int | None = None) -> None:
        # 截取结果前 500 字符 + 后 200 字符（中间可能有大量输出）
        summary = result
        if len(result) > 800:
            summary = result[:500] + f"\n... [{len(result) - 700} chars omitted] ...\n" + result[-200:]
        self._write({
            "type": "tool_result",
            "tool": name,
            "call_id": call_id,
            "result_len": len(result),
            "result_summary": summary,
            "elapsed": round(elapsed, 3),
            "exit_code": exit_code,
        })

    def task_executed(self, task_id: str, priority: int, remaining: int) -> None:
        self._write({
            "type": "task_executed",
            "task_id": task_id,
            "priority": priority,
            "remaining": remaining,
        })

    def warn(self, message: str, detail: str = "") -> None:
        self._write({
            "type": "warn",
            "message": message[:1000],
            "detail": detail[:500] if detail else "",
        })

    def error(self, message: str, turn: int = 0, exc_type: str = "") -> None:
        self._write({
            "type": "error",
            "turn": turn,
            "message": message[:1000],
            "exc_type": exc_type,
        })

    def conv_save(self, conv_id: str, msg_count: int) -> None:
        self._write({
            "type": "conv_save",
            "conv_id": conv_id,
            "msg_count": msg_count,
        })

    def agent_idle(self, reason: str = "dispatch_done") -> None:
        self._write({
            "type": "agent_idle",
            "reason": reason,
        })

    # ── Internal ────────────────────────────────────────────────────────────

    def _write(self, data: dict) -> None:
        """线程安全写入一行 JSON。"""
        data["ts"] = datetime.now(timezone.utc).isoformat()
        data["tid"] = self._tid
        line = json.dumps(data, ensure_ascii=False) + "\n"

        with self._lock:
            try:
                self._rotate_if_needed()
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(line)
            except Exception:
                pass  # 日志失败不能影响 Agent 运行

    def _rotate_if_needed(self) -> None:
        """如果当前文件超过大小限制，执行轮转。"""
        try:
            if self._path.exists() and self._path.stat().st_size >= self._max_size:
                for i in range(self._max_files - 1, 0, -1):
                    old = self._dir / f"agent_{self._tid}.{i}.jsonl"
                    new = self._dir / f"agent_{self._tid}.{i + 1}.jsonl"
                    if old.exists():
                        if new.exists():
                            new.unlink()
                        old.rename(new)
                # Rotate current to .1
                rot = self._dir / f"agent_{self._tid}.1.jsonl"
                if rot.exists():
                    rot.unlink()
                self._path.rename(rot)
        except Exception:
            pass

    # ── Query helpers (for debugging) ──────────────────────────────────────

    def tail(self, n: int = 50) -> list[dict]:
        """读取最近 n 条日志。"""
        entries: list[dict] = []
        try:
            if self._path.exists():
                with open(self._path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                entries.append(json.loads(line))
                            except json.JSONDecodeError:
                                pass
        except Exception:
            pass
        return entries[-n:]

    def path(self) -> str:
        return str(self._path)


# ══════════════════════════════════════════════════════════════════════════════
# 模块级工厂
# ══════════════════════════════════════════════════════════════════════════════

_loggers: dict[str, AgentLogger] = {}

def get_agent_logger(terminal_id: str) -> AgentLogger:
    """获取或创建指定终端的 Agent 日志器。"""
    if terminal_id not in _loggers:
        _loggers[terminal_id] = AgentLogger(terminal_id)
    return _loggers[terminal_id]
