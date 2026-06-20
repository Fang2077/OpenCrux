"""
task_queue_plugin.py — 插件式多任务队列智能调度

独立于 Agent 核心逻辑的可插拔模块，提供：
  - TaskPool: 线程安全共享任务池
  - TaskListener: 后台 daemon 线程，异步监听 cmd_queue
  - TaskQueuePlugin: 对外统一接口，支持启停/查询/调度

架构：
  cmd_queue (外部) → TaskListener (daemon 线程) → TaskPool + Event 信号
                                                  ↓
  Agent ReAct Loop (每轮入口检测) ← has_new_task() / get_all_pending_tasks()
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional
from multiprocessing import Queue

from utils import get_logger


# ══════════════════════════════════════════════════════════════════════════════
# TaskData — 统一任务数据结构 (PRD §5)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TaskData:
    task_id: str
    content: str
    priority: int = 0
    create_time: float = field(default_factory=time.time)
    session_id: str = ""
    operator_id: str = "local"
    conversation_id: str = "default"
    thinking: bool = False       # 深度思考模式
    correlation_id: str = ""     # 跨终端通信追踪 ID
    reply_to: str = ""           # 跨终端通信回复目标 terminal_id


# ══════════════════════════════════════════════════════════════════════════════
# TaskPool — 线程安全任务池
# ══════════════════════════════════════════════════════════════════════════════

class TaskPool:
    """线程安全的任务池，基于 dict + Lock。"""

    def __init__(self, max_size: int = 100):
        self._tasks: dict[str, TaskData] = {}
        self._active_tasks: dict[str, TaskData] = {}
        self._lock = threading.Lock()
        self._max_size = max_size

    def add(self, task: TaskData) -> bool:
        """添加任务。池满时返回 False。"""
        with self._lock:
            if len(self._tasks) >= self._max_size:
                return False
            self._tasks[task.task_id] = task
            return True

    def get(self, task_id: str) -> Optional[TaskData]:
        with self._lock:
            return self._tasks.get(task_id) or self._active_tasks.get(task_id)

    def get_all(self) -> list[TaskData]:
        with self._lock:
            return list(self._tasks.values())

    def remove(self, task_id: str) -> Optional[TaskData]:
        with self._lock:
            return self._tasks.pop(task_id, None)

    def clear(self) -> None:
        with self._lock:
            self._tasks.clear()
            self._active_tasks.clear()

    def activate(self, task_id: str) -> Optional[TaskData]:
        """将任务从 pending 移入 active（Agent 已认领但尚未完成）。"""
        with self._lock:
            task = self._tasks.pop(task_id, None)
            if task is not None:
                self._active_tasks[task_id] = task
            return task

    def complete_active(self) -> list[TaskData]:
        """标记所有 active 任务为已完成，从池中移除并返回。"""
        with self._lock:
            completed = list(self._active_tasks.values())
            self._active_tasks.clear()
            return completed

    def revert_active(self) -> int:
        """将所有 active 任务退回 pending（执行失败时调用）。返回退回数量。"""
        with self._lock:
            count = len(self._active_tasks)
            for task_id, task in self._active_tasks.items():
                self._tasks[task_id] = task
            self._active_tasks.clear()
            return count

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._tasks)

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return len(self._tasks) == 0

    @property
    def active_size(self) -> int:
        with self._lock:
            return len(self._active_tasks)


# ══════════════════════════════════════════════════════════════════════════════
# TaskListener — 后台监听线程
# ══════════════════════════════════════════════════════════════════════════════

class TaskListener:
    """
    Daemon 线程，持续轮询 cmd_queue，将新任务存入 TaskPool。

    cmd_queue 消息协议 (来自 main.py):
      {"cmd": "execute", "task_id": ..., "user_input": ..., ...}  → 入池
      {"cmd": "reconnect"}                                         → 放入控制队列
      None                                                         → 退出哨兵，放入控制队列
    """

    def __init__(
        self,
        cmd_queue: Queue,
        task_pool: TaskPool,
        new_task_event: threading.Event,
        control_queue: Queue,
        logger,
        redis_client=None,
    ):
        self._cmd_queue = cmd_queue
        self._task_pool = task_pool
        self._new_task_event = new_task_event
        self._control_queue = control_queue
        self._logger = logger
        self._redis = redis_client
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="task-listener")
        self._thread.start()
        self._logger.info("TaskListener 线程已启动")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)
        self._logger.info("TaskListener 线程已停止")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._cmd_queue.get(timeout=0.15)
            except Exception:
                continue

            if task is None:
                self._logger.info("TaskListener 收到退出哨兵")
                self._control_queue.put(None)
                break

            cmd = task.get("cmd", "execute")

            if cmd == "execute":
                correlation_id = task.get("correlation_id", "")
                task_data = TaskData(
                    task_id=task.get("task_id", ""),
                    content=task.get("user_input", task.get("command", "")),
                    priority=task.get("priority", 0),
                    create_time=task.get("timestamp", time.time()),
                    session_id=task.get("session_id", ""),
                    operator_id=task.get("operator_id", "local"),
                    conversation_id=task.get("conversation_id", "default"),
                    thinking=task.get("thinking", False),
                    correlation_id=correlation_id,
                    reply_to=task.get("reply_to", ""),
                )
                ok = self._task_pool.add(task_data)
                if ok:
                    self._new_task_event.set()
                    # 跨终端通信：任务入池即视为已接收，回复 ack 给发送方
                    if correlation_id and self._redis:
                        try:
                            self._redis.set_ack(correlation_id, "received",
                                                f"任务 {task_data.task_id} 已被终端接收")
                        except Exception:
                            pass
                    self._logger.info(
                        f"新任务入池: task_id={task_data.task_id}, "
                        f"priority={task_data.priority}, pool_size={self._task_pool.size}"
                    )
                else:
                    self._logger.warning(
                        f"任务池已满 ({self._task_pool.size}/{self._task_pool._max_size})，"
                        f"丢弃任务: {task_data.task_id}"
                    )
            elif cmd == "reconnect":
                self._control_queue.put(task)
                self._logger.info("TaskListener 转发 reconnect 至控制队列")
            else:
                self._logger.warning(f"TaskListener 忽略未知指令: cmd={cmd}")


# ══════════════════════════════════════════════════════════════════════════════
# TaskQueuePlugin — 对外统一接口 (PRD §6)
# ══════════════════════════════════════════════════════════════════════════════

class TaskQueuePlugin:
    """
    插件式多任务队列调度器。

    用法:
        plugin = TaskQueuePlugin(cmd_queue)
        plugin.start()
        # ... Agent 运行中，每次 React 轮次入口检查 plugin.has_new_task() ...
        plugin.stop()
    """

    def __init__(self, cmd_queue: Queue, max_pending: int = 100, redis_client=None):
        self._cmd_queue = cmd_queue
        self._redis = redis_client
        self._pool = TaskPool(max_size=max_pending)
        self._new_task_event = threading.Event()
        self._control_queue = Queue()
        self._logger = get_logger("task-queue")
        self._listener = TaskListener(
            cmd_queue=cmd_queue,
            task_pool=self._pool,
            new_task_event=self._new_task_event,
            control_queue=self._control_queue,
            logger=self._logger,
            redis_client=redis_client,
        )
        self._running = False

    # ── 生命周期 ────────────────────────────────────────────────────────

    def start(self) -> None:
        """启动插件：初始化队列、任务池、信号标记，拉起监听线程。"""
        if self._running:
            return
        self._running = True
        self._new_task_event.clear()
        self._pool.clear()
        self._listener.start()
        self._logger.info("TaskQueuePlugin 已启动")

    def stop(self) -> None:
        """停止插件：终止监听线程、清空任务池、重置标记、释放资源。"""
        if not self._running:
            return
        self._listener.stop()
        self._pool.clear()
        self._new_task_event.clear()
        self._running = False
        self._logger.info("TaskQueuePlugin 已停止")

    # ── 任务接入 ──────────────────────────────────────────────────────────

    def add_external_task(self, task: TaskData) -> bool:
        """外部直接下发任务（非 cmd_queue 路径）。"""
        ok = self._pool.add(task)
        if ok:
            self._new_task_event.set()
        return ok

    # ── 状态查询 ──────────────────────────────────────────────────────────

    def has_new_task(self) -> bool:
        """查询是否存在未处理的新任务标记。"""
        return self._new_task_event.is_set()

    def clear_flag(self) -> None:
        """清空新任务标记。"""
        self._new_task_event.clear()

    def get_all_pending_tasks(self) -> list[TaskData]:
        """获取全部待办任务。"""
        return self._pool.get_all()

    def remove_task(self, task_id: str) -> Optional[TaskData]:
        """移除已完成任务。若池空则自动清标记，否则保持标记（仍有待处理任务）。"""
        removed = self._pool.remove(task_id)
        if self._pool.is_empty:
            self._new_task_event.clear()
        else:
            self._new_task_event.set()
        return removed

    def activate_task(self, task_id: str) -> Optional[TaskData]:
        """Agent 认领任务：从 pending 移入 active，不删除。"""
        task = self._pool.activate(task_id)
        if task is not None:
            if self._pool.is_empty:
                self._new_task_event.clear()
        return task

    def complete_active_tasks(self) -> int:
        """Agent 完成所有 active 任务，永久移除。返回完成数量。"""
        completed = self._pool.complete_active()
        if self._pool.is_empty and self._pool.active_size == 0:
            self._new_task_event.clear()
        return len(completed)

    def revert_active_tasks(self) -> int:
        """执行失败：将 active 任务退回 pending。返回退回数量。"""
        count = self._pool.revert_active()
        if count > 0 and not self._pool.is_empty:
            self._new_task_event.set()
        return count

    # ── 控制队列 ──────────────────────────────────────────────────────────

    @property
    def control_queue(self) -> Queue:
        """控制指令队列（reconnect / 退出哨兵）。"""
        return self._control_queue

    @property
    def pool(self) -> TaskPool:
        return self._pool
