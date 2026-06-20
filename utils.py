"""
utils.py — 统一日志配置、信号处理、通用工具函数
"""

from __future__ import annotations

import os
import sys
import signal
import logging
import threading
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# 加载 .env，优先从项目根目录查找
_ENV_PATH = Path(__file__).parent / ".env"

# 数据存储根目录
_PROJECT_ROOT = str(Path(__file__).parent)
DATA_DIR = os.environ.get("OPENCRUX_DATA_DIR", os.path.join(_PROJECT_ROOT, ".data"))
load_dotenv(_ENV_PATH)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# 全局日志格式 — terminal_id 通过 LoggerAdapter 注入
LOG_FORMAT = "%(asctime)s | %(levelname)-5s | %(terminal_id)-20s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_log_initialized = False


class _TerminalIdFormatter(logging.Formatter):
    """自定义 Formatter：为缺失 terminal_id 的 LogRecord 提供默认值。"""
    def format(self, record):
        if not hasattr(record, "terminal_id"):
            record.terminal_id = "-"
        return super().format(record)


def setup_root_logger() -> None:
    """初始化根日志器（仅执行一次）。"""
    global _log_initialized
    if _log_initialized:
        return
    _log_initialized = True

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_TerminalIdFormatter(LOG_FORMAT, LOG_DATE_FORMAT))
    root = logging.getLogger()
    root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    # 避免重复添加 handler
    if not root.handlers:
        root.addHandler(handler)


def get_logger(terminal_id: str = "main") -> logging.LoggerAdapter:
    """
    获取带 terminal_id 标识的 LoggerAdapter。
    子进程调用时传入自己的 terminal_id，主进程使用 "main"。
    用法:
        logger = get_logger("agent-001")
        logger.info("SSH 连接成功")
    """
    setup_root_logger()
    logger = logging.getLogger(f"opencrux.{terminal_id}")
    return logging.LoggerAdapter(logger, {"terminal_id": terminal_id})


# =============================================================================
# 信号处理 — 优雅退出
# =============================================================================

# 退出回调注册表: (terminal_id, callback_fn)
_exit_callbacks: list[tuple[str, callable]] = []
_exit_event = threading.Event()


def register_exit_callback(terminal_id: str, callback: callable) -> None:
    """
    注册进程退出回调。子进程应在启动后立即调用此方法注册
    SSH 关闭、Redis 清理等清理逻辑。
    """
    _exit_callbacks.append((terminal_id, callback))


def _signal_handler(signum, frame) -> None:
    """实际信号处理：触发所有注册的回调。"""
    logger = get_logger("signal")
    logger.warning(f"收到信号 {signal.Signals(signum).name}，开始优雅退出...")
    _exit_event.set()

    for tid, cb in _exit_callbacks:
        try:
            cb()
            logger.info(f"[{tid}] 清理回调执行成功")
        except Exception as e:
            logger.error(f"[{tid}] 清理回调执行失败: {e}")

    sys.exit(0)


def setup_signal_handlers() -> None:
    """注册 SIGTERM / SIGINT 信号处理器。只需调用一次。"""
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)


def is_exit_signaled() -> bool:
    """检查是否已收到退出信号（用于轮询场景）。"""
    return _exit_event.is_set()


# =============================================================================
# 环境变量快捷读取
# =============================================================================

def get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    """读取环境变量，不存在时返回 default。"""
    return os.getenv(key, default)


def get_env_int(key: str, default: int = 0) -> int:
    """读取整型环境变量，解析失败返回 default。"""
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


# =============================================================================
# IP → MAC 解析（用于 Dashboard 操作员身份识别）
# =============================================================================

import subprocess
import re
import platform

_MAC_CACHE: dict[str, str] = {}


def resolve_identity(client_ip: str, user_agent: str = "") -> dict:
    """
    从客户端 IP 解析身份信息。

    策略：
      1. 通过 ARP 表反查 MAC 地址（仅局域网有效）
      2. 回退方案：IP 地址本身作为身份标识
      3. 返回统一结构：{ operator_id, display_name, method }

    局域网场景下，MAC 地址天然区分不同设备/操作员。
    """
    if client_ip in ("127.0.0.1", "::1", "localhost"):
        return {
            "operator_id": "local",
            "display_name": "本机操作员",
            "method": "loopback",
        }

    mac = _resolve_mac(client_ip)
    if mac:
        # MAC 格式化：统一小写，去掉分隔符作为简短 ID
        short_id = mac.replace(":", "").replace("-", "").lower()
        return {
            "operator_id": short_id,
            "display_name": f"{short_id[:8]} ({client_ip})",
            "method": "arp",
            "mac": mac,
        }

    # 回退：IP 作为身份
    return {
        "operator_id": client_ip.replace(".", "-"),
        "display_name": client_ip,
        "method": "ip_fallback",
    }


def _resolve_mac(ip: str) -> str | None:
    """通过 ARP 表反查 MAC 地址。失败返回 None。"""
    if ip in _MAC_CACHE:
        return _MAC_CACHE[ip]

    system = platform.system()
    try:
        if system == "Darwin":
            # macOS: arp -a 192.168.1.100
            # 输出: ? (192.168.1.100) at aa:bb:cc:dd:ee:ff on en0 ifscope [ethernet]
            result = subprocess.run(
                ["arp", "-a", ip],
                capture_output=True, text=True, timeout=3,
            )
            match = re.search(r"at\s+([0-9a-fA-F:]{17})", result.stdout)
            if match:
                mac = match.group(1)
                _MAC_CACHE[ip] = mac
                return mac

        elif system == "Linux":
            # Linux: arp -n 192.168.1.100
            # 输出: 192.168.1.100 ether aa:bb:cc:dd:ee:ff C eth0
            result = subprocess.run(
                ["arp", "-n", ip],
                capture_output=True, text=True, timeout=3,
            )
            match = re.search(r"ether\s+([0-9a-fA-F:]{17})", result.stdout)
            if match:
                mac = match.group(1)
                _MAC_CACHE[ip] = mac
                return mac

    except Exception:
        pass

    return None
