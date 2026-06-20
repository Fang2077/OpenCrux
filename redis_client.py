"""
redis_client.py — Redis 工具封装

提供:
  - 连接初始化 & 健康检查
  - 终端状态上报（心跳 + 全量状态）
  - 单个 / 全部终端状态查询
  - 终端状态删除（下线清理）

数据键格式: agent:{terminal_id}
值格式: JSON 序列化的状态字典
"""

import json
import threading
import time
from typing import Optional, Dict, Any

import redis

from utils import get_logger, get_env, get_env_int

# 模块级 logger（调用方可替换 terminal_id）
_logger = get_logger("redis")


# =============================================================================
# Redis 连接管理
# =============================================================================

class RedisClient:
    """Redis 工具类 — 封装终端状态 CRUD 与心跳机制。"""

    def __init__(self):
        self._host = get_env("REDIS_HOST", "127.0.0.1")
        self._port = get_env_int("REDIS_PORT", 6379)
        self._db = get_env_int("REDIS_DB", 0)
        self._password = get_env("REDIS_PASSWORD") or None
        self._client: Optional[redis.Redis] = None

    # ---- 连接管理 ----

    def connect(self) -> bool:
        """建立 Redis 连接。成功返回 True，失败返回 False。"""
        try:
            self._client = redis.Redis(
                host=self._host,
                port=self._port,
                db=self._db,
                password=self._password,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_keepalive=True,
            )
            self._client.ping()
            _logger.info(f"Redis 连接成功: {self._host}:{self._port}")
            return True
        except (redis.ConnectionError, redis.TimeoutError) as e:
            _logger.error(f"Redis 连接失败: {e}")
            self._client = None
            return False

    def close(self) -> None:
        """关闭 Redis 连接。"""
        if self._client:
            try:
                self._client.close()
            except Exception as e:
                _logger.warning(f"Redis 关闭异常: {e}")
            finally:
                self._client = None

    def is_connected(self) -> bool:
        """检查连接是否存活。"""
        if not self._client:
            return False
        try:
            self._client.ping()
            return True
        except Exception:
            return False

    # ---- 键生成 ----

    @staticmethod
    def _key(terminal_id: str) -> str:
        return f"agent:{terminal_id}"

    # ---- 终端状态上报 ----

    def report_heartbeat(self, terminal_id: str, extra: Optional[Dict[str, Any]] = None) -> bool:
        """
        上报心跳，同时更新终端全量状态。
        子进程每 HEARTBEAT_INTERVAL 秒调用一次。

        Args:
            terminal_id: 终端唯一标识
            extra: 额外状态字段（如 cpu_load, task_status 等）

        Returns:
            True 表示上报成功
        """
        if not self._client:
            return False

        state = {
            "terminal_id": terminal_id,
            "online": True,
            "last_heartbeat": time.time(),
            "last_heartbeat_str": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if extra:
            state.update(extra)

        try:
            key = self._key(terminal_id)
            self._client.setex(
                key,
                get_env_int("TERMINAL_OFFLINE_TIMEOUT", 10) + 5,  # TTL 略长于离线超时
                json.dumps(state, ensure_ascii=False),
            )
            return True
        except Exception as e:
            _logger.error(f"[{terminal_id}] 心跳上报失败: {e}")
            return False

    def update_status(self, terminal_id: str, updates: Dict[str, Any]) -> bool:
        """
        更新终端部分状态字段（增量更新）。
        先读取现有状态，合并后写回。
        """
        if not self._client:
            return False

        try:
            key = self._key(terminal_id)
            existing_raw = self._client.get(key)
            existing = json.loads(existing_raw) if existing_raw else {}
            existing.update(updates)
            existing["terminal_id"] = terminal_id
            existing["last_heartbeat"] = time.time()
            existing["last_heartbeat_str"] = time.strftime("%Y-%m-%d %H:%M:%S")

            self._client.setex(
                key,
                get_env_int("TERMINAL_OFFLINE_TIMEOUT", 10) + 5,
                json.dumps(existing, ensure_ascii=False),
            )
            return True
        except Exception as e:
            _logger.error(f"[{terminal_id}] 状态更新失败: {e}")
            return False

    # ---- 状态查询 ----

    def get_terminal(self, terminal_id: str) -> Optional[Dict[str, Any]]:
        """查询单个终端全量状态。不存在时返回 None。"""
        if not self._client:
            return None
        try:
            raw = self._client.get(self._key(terminal_id))
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as e:
            _logger.error(f"[{terminal_id}] 状态查询失败: {e}")
            return None

    def get_all_terminals(self) -> Dict[str, Dict[str, Any]]:
        """查询所有已注册终端的状态。返回 {terminal_id: state_dict}。"""
        if not self._client:
            return {}
        try:
            result = {}
            for key in self._client.scan_iter("agent:*"):
                raw = self._client.get(key)
                if raw:
                    state = json.loads(raw)
                    tid = state.get("terminal_id", key.decode() if isinstance(key, bytes) else key)
                    result[tid] = state
            return result
        except Exception as e:
            _logger.error(f"全量状态查询失败: {e}")
            return {}

    def get_online_terminals(self) -> Dict[str, Dict[str, Any]]:
        """查询在线终端列表（心跳未超时）。"""
        all_terminals = self.get_all_terminals()
        now = time.time()
        timeout = get_env_int("TERMINAL_OFFLINE_TIMEOUT", 10)
        return {
            tid: st
            for tid, st in all_terminals.items()
            if st.get("online") and (now - st.get("last_heartbeat", 0)) <= timeout
        }

    # ---- 终端删除 ----

    def delete_terminal(self, terminal_id: str) -> bool:
        """删除终端在 Redis 中的所有状态记录（下线时调用）。"""
        if not self._client:
            return False
        try:
            self._client.delete(self._key(terminal_id))
            _logger.info(f"[{terminal_id}] Redis 状态已清除")
            return True
        except Exception as e:
            _logger.error(f"[{terminal_id}] Redis 状态清除失败: {e}")
            return False

    def delete_all_terminals(self) -> int:
        """删除所有 agent:* 记录（服务启动时清除残留数据）。返回删除数。"""
        if not self._client:
            return 0
        try:
            keys = list(self._client.scan_iter("agent:*"))
            if keys:
                return self._client.delete(*keys)
            return 0
        except Exception as e:
            _logger.error(f"批量清除失败: {e}")
            return 0

    # ---- 跨终端通信 (Inter-Terminal Messaging) ----

    def set_ack(self, correlation_id: str, status: str, message: str = "") -> bool:
        """写入跨终端通信确认状态。TTL=120s，超时自动清理。"""
        if not self._client:
            return False
        try:
            key = f"it:{correlation_id}"
            payload = {"status": status, "message": message, "timestamp": time.time()}
            self._client.setex(key, 120, json.dumps(payload, ensure_ascii=False))
            return True
        except Exception:
            return False

    def get_ack(self, correlation_id: str) -> dict:
        """读取跨终端通信确认状态。不存在时返回 pending。"""
        if not self._client:
            return {"status": "error", "message": "Redis 不可用"}
        try:
            raw = self._client.get(f"it:{correlation_id}")
            if raw is None:
                return {"status": "pending", "message": ""}
            return json.loads(raw)
        except Exception:
            return {"status": "pending", "message": ""}

    # ---- 流式事件 (SSE) ----

    @staticmethod
    def _stream_key(terminal_id: str) -> str:
        return f"stream:{terminal_id}"

    def stream_append(self, terminal_id: str, event_json: str) -> None:
        """追加一条流式事件到终端的事件列表。"""
        if not self._client:
            return
        try:
            key = self._stream_key(terminal_id)
            self._client.rpush(key, event_json)
            self._client.expire(key, 120)  # 2 min TTL
        except Exception:
            pass

    def stream_read_since(self, terminal_id: str, start: int) -> list[str]:
        """读取从 start 索引开始的所有事件。返回事件列表。"""
        if not self._client:
            return []
        try:
            key = self._stream_key(terminal_id)
            raw = self._client.lrange(key, start, -1)
            return list(raw) if raw else []
        except Exception:
            return []

    def stream_done(self, terminal_id: str) -> None:
        """标记流结束并设置过期。"""
        if not self._client:
            return
        try:
            key = self._stream_key(terminal_id)
            self._client.setex(f"{key}:done", 120, "1")
        except Exception:
            pass

    def stream_is_done(self, terminal_id: str) -> bool:
        """检查流是否已结束。"""
        if not self._client:
            return True
        try:
            key = self._stream_key(terminal_id)
            return self._client.exists(f"{key}:done") > 0
        except Exception:
            return True

    def stream_clear(self, terminal_id: str) -> None:
        """清除终端的所有流式数据（仅在新终端连接时使用）。"""
        if not self._client:
            return
        try:
            key = self._stream_key(terminal_id)
            self._client.delete(key, f"{key}:done")
        except Exception:
            pass

    def stream_reset(self, terminal_id: str) -> None:
        """重置 done 标记，开始新一轮调度。不删除事件列表。"""
        if not self._client:
            return
        try:
            self._client.delete(f"{self._stream_key(terminal_id)}:done")
        except Exception:
            pass

    def stream_length(self, terminal_id: str) -> int:
        """返回当前事件列表长度，前端用于跳过已消费的旧事件。"""
        if not self._client:
            return 0
        try:
            return self._client.llen(self._stream_key(terminal_id))
        except Exception:
            return 0


# =============================================================================
# 便捷工厂函数
# =============================================================================

# 主进程共享的单例
_global_client: Optional[RedisClient] = None
_global_lock = threading.Lock()


def get_redis_client() -> RedisClient:
    """获取全局 RedisClient 单例（主进程 / 子进程均可使用）。"""
    global _global_client
    if _global_client is None or not _global_client.is_connected():
        with _global_lock:
            if _global_client is None or not _global_client.is_connected():
                _global_client = RedisClient()
                _global_client.connect()
    return _global_client


def reset_redis_client() -> None:
    """重置全局 RedisClient（测试 / 重连场景）。"""
    global _global_client
    if _global_client:
        _global_client.close()
    _global_client = None
