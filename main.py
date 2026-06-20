"""
main.py — FastAPI 主服务、进程管理、全局巡检、API 接口入口

启动方式:
    python main.py

接口:
    POST /register            — 注册新终端，创建独立子进程
    POST /execute             — 向指定终端下发指令执行
    GET  /status              — 查询所有终端全局状态
    POST /unregister          — 注销终端，销毁子进程并清除记录
    POST /terminals/{tid}/reconnect — 重新连接 SSH 失败的终端
    GET  /conversations       — 列出对话
    POST /conversations       — 创建新对话
    DELETE /conversations/{cid} — 删除对话
    GET  /conversations/{cid}/messages — 获取对话历史消息
    POST /upload/{terminal_id}   — 上传文件至终端临时目录
    GET  /stream/{terminal_id} — SSE 实时流式输出
    GET  /stream/{terminal_id}/head — 断线重连后获取历史流
    GET  /conversations/{cid}/token-usage — 获取 token 用量
    POST /terminal/{terminal_id}/replace — 替换终端 SSH 配置
    GET  /terminals/{terminal_id}/tasks — 获取终端的待执行任务
    GET  /whoami              — 返回操作员身份信息
    PUT  /config/thinking     — 切换深度思考模式
    GET  /config/thinking     — 查询深度思考模式状态
    POST /inter_terminal/send — 终端间消息转发
    GET  /inter_terminal/response/{correlation_id} — 获取转发响应
"""

import os
import sys
import time
import json
import signal
import asyncio
import threading
import uuid
import shutil
from typing import Dict, Optional

# 添加项目根目录到 sys.path，确保子进程能 import 项目模块
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from multiprocessing import Process, Queue, get_context
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status, Request, Query, UploadFile, File as FileParam
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from utils import (
    get_logger, get_env, get_env_int,
    setup_signal_handlers, register_exit_callback, is_exit_signaled,
    resolve_identity, DATA_DIR,
)
from redis_client import RedisClient, get_redis_client
from ssh_client import SSHClient
from graph.agent_graph import AgentGraph
from config import get_ai_config, set_thinking
from graph.react_memory import Memory, MemoryConfig, JsonlBackend, ContextConfig
from graph.task_queue_plugin import TaskQueuePlugin

_logger = get_logger("main")

# =============================================================================
# 持久化目录
# =============================================================================

STATE_DIR = os.path.join(DATA_DIR, "state")
TERMINALS_FILE = os.path.join(STATE_DIR, "terminals.json")

def _ensure_state_dir() -> None:
    os.makedirs(STATE_DIR, exist_ok=True)


# =============================================================================
# 终端记录持久化 (terminals.json)
# =============================================================================

def _load_terminal_records() -> Dict[str, dict]:
    """加载持久化的终端记录。返回 {terminal_id: record}。"""
    _ensure_state_dir()
    if not os.path.isfile(TERMINALS_FILE):
        return {}
    try:
        with open(TERMINALS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("terminals", {})
    except Exception as e:
        _logger.error(f"加载终端记录失败: {e}")
        return {}


def _save_terminal_records(records: Dict[str, dict]) -> None:
    """保存终端记录到磁盘。"""
    _ensure_state_dir()
    try:
        # 写入临时文件再原子重命名
        tmp = TERMINALS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"terminals": records, "updated_at": time.time()}, f, ensure_ascii=False, indent=2)
        os.replace(tmp, TERMINALS_FILE)
        _logger.info(f"终端记录已保存: {len(records)} 个终端")
    except Exception as e:
        _logger.error(f"保存终端记录失败: {e}")


def _add_terminal_record(terminal_info: dict) -> None:
    """添加或更新一条终端记录。"""
    records = _load_terminal_records()
    tid = terminal_info["terminal_id"]
    records[tid] = {
        "terminal_id": tid,
        "host": terminal_info.get("host", ""),
        "port": terminal_info.get("port", 22),
        "username": terminal_info.get("username", "root"),
        "password": terminal_info.get("password"),
        "private_key_path": terminal_info.get("private_key_path"),
        "label": terminal_info.get("label", tid),
        "registered_at": terminal_info.get("registered_at", time.time()),
    }
    _save_terminal_records(records)


def _remove_terminal_record(terminal_id: str) -> None:
    """删除一条终端记录。"""
    records = _load_terminal_records()
    if terminal_id in records:
        del records[terminal_id]
        _save_terminal_records(records)


def _cleanup_terminal_files(terminal_id: str) -> None:
    """
    清理指定终端产生的所有文件：
    - 对话历史 (.data/conversations/*::{tid}::*.jsonl)
    - Agent 日志 (.data/logs/agent_{tid}*.jsonl)
    - 上传文件 (.data/uploads/{tid}/)
    """
    import glob
    conv_dir = os.path.join(DATA_DIR, "conversations")
    log_dir = os.path.join(DATA_DIR, "logs")
    upload_dir = os.path.join(DATA_DIR, "uploads", terminal_id)

    # 清理对话历史文件
    conv_pattern = os.path.join(conv_dir, f"*::{terminal_id}::*.jsonl")
    for f in glob.glob(conv_pattern):
        try:
            os.remove(f)
            _logger.info(f"已删除对话文件: {os.path.basename(f)}")
        except OSError:
            pass

    # 清理 Agent 日志
    log_pattern = os.path.join(log_dir, f"agent_{terminal_id}*.jsonl")
    for f in glob.glob(log_pattern):
        try:
            os.remove(f)
            _logger.info(f"已删除日志文件: {os.path.basename(f)}")
        except OSError:
            pass

    # 清理上传目录
    if os.path.isdir(upload_dir):
        try:
            shutil.rmtree(upload_dir)
            _logger.info(f"已删除上传目录: {upload_dir}")
        except OSError:
            pass



# =============================================================================
# Pydantic 请求 / 响应模型
# =============================================================================

def _generate_terminal_id() -> str:
    """自动生成终端内部 ID。8 位十六进制，基于 uuid4。"""
    return uuid.uuid4().hex[:8]


class RegisterRequest(BaseModel):
    host: str = Field(..., min_length=1, description="目标主机 IP 地址")
    port: int = Field(default=22, ge=1, le=65535, description="SSH 端口")
    username: str = Field(default="root", description="SSH 登录用户名")
    password: Optional[str] = Field(default=None, description="SSH 密码（与 private_key_path 二选一）")
    private_key_path: Optional[str] = Field(default=None, description="SSH 私钥路径")
    label: Optional[str] = Field(default=None, min_length=1, max_length=64, description="终端显示名称/昵称，留空则使用自动生成的 ID")


class ExecuteRequest(BaseModel):
    terminal_id: Optional[str] = Field(default=None, description="目标终端 ID，留空则自动选择第一个在线终端")
    user_input: str = Field(..., min_length=1, description="自然语言指令或 Shell 命令")
    operator_id: str = Field(default="local", description="操作员身份标识")
    conversation_id: Optional[str] = Field(default=None, description="对话 ID，留空则不持久化本次对话")
    priority: int = Field(default=0, ge=0, le=100, description="任务优先级，数值越大越优先执行")
    thinking: bool = Field(default=False, description="是否启用深度思考模式（模型先推理再回答）")


class CreateConversationRequest(BaseModel):
    operator_id: str = Field(default="local", description="操作员身份标识")
    terminal_id: str = Field(..., description="关联的终端 ID")
    name: Optional[str] = Field(default=None, description="对话名称")


class UnregisterRequest(BaseModel):
    terminal_id: str = Field(..., description="待注销的终端 ID")
    force: bool = Field(default=False, description="强制删除（同时清除持久化记录）")


class ReconnectRequest(BaseModel):
    terminal_id: str = Field(..., description="待重连的终端 ID")


class ApiResponse(BaseModel):
    success: bool
    message: str
    data: Optional[dict] = None


# =============================================================================
# 进程管理数据结构
# =============================================================================

class TerminalProcess:
    """终端子进程句柄。"""
    def __init__(self, terminal_id: str, process: Process, cmd_queue: Queue):
        self.terminal_id = terminal_id
        self.process = process
        self.cmd_queue = cmd_queue
        self.started_at = time.time()


# 全局进程注册表: {terminal_id: TerminalProcess}
_processes: Dict[str, TerminalProcess] = {}
_processes_lock = threading.Lock()

# 全局 Redis 客户端（主进程使用）
_redis: Optional[RedisClient] = None

# 巡检线程控制
_patrol_stop_event = threading.Event()
_patrol_thread: Optional[threading.Thread] = None


# =============================================================================
# 子进程入口函数
# =============================================================================

def _run_terminal_worker(
    terminal_info: dict,
    cmd_queue: Queue,
) -> None:
    """
    终端子进程主函数。

    状态机:
      - connecting: 初始态，正在尝试 SSH
      - online:     SSH 已连接，可接受 execute 指令
      - error:      SSH 失败，等待 reconnect / shutdown 指令

    cmd_queue 消息协议:
      - {"cmd": "execute", "task_id": ..., "user_input": ..., ...}  正常执行
      - {"cmd": "reconnect"}                                         重试 SSH
      - None                                                         退出哨兵
    """
    terminal_id = terminal_info["terminal_id"]
    logger = get_logger(terminal_id)

    logger.info(f"子进程启动 (PID={os.getpid()})")

    # 绕过 macOS 系统代理 — urllib/requests/httpx 在 macOS 上会读取
    # System Preferences 代理设置（WPAD/PAC），将 localhost 及外部流量
    # 路由到不存在的代理导致 Connection refused。
    os.environ.setdefault("no_proxy", "*")
    os.environ.setdefault("NO_PROXY", "*")

    # ---- 资源 ----
    ssh: Optional[SSHClient] = None
    redis_client: Optional[RedisClient] = None
    agent: Optional[AgentGraph] = None
    task_plugin: Optional[TaskQueuePlugin] = None
    heartbeat_stop = threading.Event()
    state = "connecting"  # connecting | online | error

    def _report_state(status: str, **extra):
        """向 Redis 上报当前状态。"""
        if redis_client:
            base = {
                "host": terminal_info["host"],
                "port": terminal_info.get("port", 22),
                "username": terminal_info.get("username", "root"),
                "label": terminal_info.get("label", terminal_id),
                "status": status,
                "ssh_alive": ssh.is_connected() if ssh else False,
                "state": state,
            }
            base.update(extra)
            redis_client.report_heartbeat(terminal_id, extra=base)

    def cleanup():
        logger.info("执行子进程清理...")
        heartbeat_stop.set()
        if task_plugin:
            task_plugin.stop()
        if ssh:
            ssh.close()
        if redis_client:
            redis_client.delete_terminal(terminal_id)
            redis_client.close()
        # 清理该终端产生的所有文件（对话历史 + 日志）
        _cleanup_terminal_files(terminal_id)
        logger.info("子进程清理完成")

    # 注册信号处理
    setup_signal_handlers()
    register_exit_callback(terminal_id, cleanup)

    try:
        # --- Redis 连接 ---
        redis_client = RedisClient()
        if not redis_client.connect():
            logger.error("Redis 连接失败，子进程退出")
            return

        # 对话持久化目录，具体 conversation_id 在 dispatch 时按任务动态确定
        _conv_dir = os.path.join(DATA_DIR, "conversations")

        # --- 上报初始状态 ---
        _report_state("connecting")

        # --- 尝试 SSH 连接 ---
        ssh = SSHClient(terminal_id)
        ssh_ok = ssh.connect(
            host=terminal_info["host"],
            port=terminal_info.get("port", 22),
            username=terminal_info.get("username", "root"),
            password=terminal_info.get("password"),
            private_key_path=terminal_info.get("private_key_path"),
        )

        if ssh_ok:
            state = "online"
            # 持久化 event loop — AsyncOpenAI 客户端必须绑定到同一个 loop
            # asyncio.run() 每次创建新 loop 会导致 httpx 客户端绑定失效，流式输出中断
            event_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(event_loop)
            task_plugin = TaskQueuePlugin(cmd_queue, max_pending=50, redis_client=redis_client)
            task_plugin.start()
            agent = AgentGraph(ssh, redis_client, task_plugin=task_plugin,
                               exit_check=is_exit_signaled)
            # 绑定持久化文件后端，具体对话在 dispatch 时按任务 conversation_id 加载
            if agent._react and agent._react.memory:
                agent._react.memory._cfg.backend = JsonlBackend(_conv_dir)
            _report_state("idle")
            logger.info("终端初始化完成 (SSH online)，任务队列插件已启动")
        else:
            state = "error"
            _report_state("error", error="SSH 连接失败")
            logger.warning("SSH 连接失败，进入错误状态等待重连")

        # --- 心跳线程 ---
        heartbeat_interval = get_env_int("HEARTBEAT_INTERVAL", 3)

        def heartbeat_loop():
            while not heartbeat_stop.is_set():
                heartbeat_stop.wait(timeout=heartbeat_interval)
                if not heartbeat_stop.is_set() and redis_client:
                    ssh_alive = ssh.is_connected() if ssh else False
                    redis_client.update_status(terminal_id, updates={
                        "online": True,
                        "ssh_alive": ssh_alive,
                        "state": state,
                        "host": terminal_info["host"],
                        "port": terminal_info.get("port", 22),
                        "username": terminal_info.get("username", "root"),
                        "label": terminal_info.get("label", terminal_id),
                    })

        heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        heartbeat_thread.start()

        # --- 任务池状态上报线程 ---
        def task_pool_reporter_loop():
            while not heartbeat_stop.is_set():
                heartbeat_stop.wait(timeout=2.0)
                if not heartbeat_stop.is_set() and redis_client and task_plugin:
                    try:
                        pending = task_plugin.get_all_pending_tasks()
                        redis_client.update_status(terminal_id, updates={
                            "task_pool_size": len(pending) + task_plugin.pool.active_size,
                            "task_pool": [
                                {
                                    "task_id": t.task_id,
                                    "content": t.content[:100],
                                    "priority": t.priority,
                                    "create_time": t.create_time,
                                }
                                for t in sorted(pending, key=lambda x: x.priority, reverse=True)
                            ],
                        })
                    except Exception:
                        pass

        task_reporter_thread = threading.Thread(target=task_pool_reporter_loop, daemon=True)
        task_reporter_thread.start()

        # --- 主指令循环 ---
        #
        # 插件模式 (task_plugin 存在):
        #   Listener 线程从 cmd_queue 消费 execute 任务并放入共享池。
        #   主循环检查控制队列 (reconnect/退出) 和新任务标记 (has_new_task)。
        #   检测到新任务时，调度 Agent 进入 ReAct 循环自主处理。
        #
        # 错误模式 (task_plugin=None，SSH 未连接):
        #   直接轮询 cmd_queue，仅响应 reconnect / 退出哨兵。
        #
        # ── 程序化 Dispatch Loop ──
        #
        # 替代旧的「LLM 自主调用 claim_task/task_done」模式。
        # 上下文隔离由 dispatch loop 程序化处理，每个任务获得独立的 ReAct 调用。
        # claim_task/task_done 不再操作 memory，仅做 pool 状态变更。
        #
        async def _run_dispatch_loop(
            agent: AgentGraph,
            task_plugin: TaskQueuePlugin,
            redis_client: RedisClient,
            terminal_id: str,
            logger,
        ) -> tuple[str, list[str]]:
            """
            逐个处理待处理任务。每个任务获得独立的 ReAct 调用 + 隔离上下文。
            返回 (final_reply, all_tool_calls_made)。
            """
            all_tool_calls: list[str] = []
            final_reply = ""

            # Snapshot the system prompt for use in isolated task contexts.
            # Strip the multi-task dispatch section — dispatch loop handles
            # orchestration, the LLM just needs to execute the task at hand.
            sys_prompt = agent._react._cfg.system_prompt
            dispatch_marker = "\n\n## 多任务调度能力"
            if dispatch_marker in sys_prompt:
                sys_prompt = sys_prompt[:sys_prompt.index(dispatch_marker)]

            while True:
                pending = task_plugin.get_all_pending_tasks()
                if not pending:
                    break

                # Pick highest priority task
                sorted_tasks = sorted(pending, key=lambda t: t.priority, reverse=True)
                task = sorted_tasks[0]

                # Remove from pending pool — dispatch loop owns its lifecycle
                task_plugin.remove_task(task.task_id)
                task_plugin.clear_flag()  # reset event; listener will re-set if more arrive

                logger.info(
                    f"Dispatch: 开始执行任务 {task.task_id} "
                    f"(priority={task.priority}, remaining={len(pending) - 1})"
                )

                # Push task boundary event to SSE clients
                task_start_evt = {
                    "type": "task_start",
                    "content": f"开始执行任务 [{task.task_id}]: {task.content[:100]}",
                }
                is_inter_terminal = bool(task.correlation_id)
                if is_inter_terminal:
                    task_start_evt["it_message"] = True
                redis_client.stream_append(terminal_id, json.dumps(
                    task_start_evt, ensure_ascii=False))
                has_conv = (
                    (task.conversation_id
                     and task.conversation_id != "default")
                    or is_inter_terminal
                )
                # For inter-terminal tasks, use "it" as stable conversation_id
                # so history persists and can be loaded by the frontend.
                effective_cid = (
                    task.conversation_id
                    if (task.conversation_id and task.conversation_id != "default")
                    else ("it" if is_inter_terminal else "default")
                )
                conv_id = (
                    f"{task.operator_id}/{terminal_id}/{effective_cid}"
                    if has_conv else None
                )

                if has_conv:
                    # astream will load conversation history via memory.load().
                    # Don't pre-set memory — let _build_messages handle it.
                    pass
                else:
                    # Stateless task: build isolated context from scratch.
                    agent._react.memory.clear()
                    agent._react.memory.messages = [
                        {"role": "system", "content": sys_prompt},
                    ]

                # ── Execute task in clean ReAct loop ──
                task_reply = ""
                try:
                    async for event in agent._react.astream(
                        user_input=task.content,
                        conversation_id=conv_id,
                        clear_memory=not has_conv,
                        thinking=task.thinking,
                    ):
                        # Suppress the per-task "done" event — we emit a single
                        # dispatch-level done after ALL tasks are processed.
                        # Otherwise the SSE client sees multiple "done" events
                        # and each one logs "调度完成", confusing the user into
                        # thinking the entire dispatch has finished.
                        if event.type == "done":
                            task_reply = event.content or task_reply
                            continue

                        evt = {"type": event.type}
                        if event.content:
                            evt["content"] = event.content
                        if event.tool_name:
                            evt["tool_name"] = event.tool_name
                        if event.tool_args:
                            evt["tool_args"] = event.tool_args
                        if event.tool_call_id:
                            evt["tool_call_id"] = event.tool_call_id
                        if is_inter_terminal:
                            evt["it_message"] = True

                        redis_client.stream_append(
                            terminal_id, json.dumps(evt, ensure_ascii=False)
                        )

                        if event.type == "text_delta":
                            task_reply += event.content or ""
                        elif event.type == "text_done":
                            task_reply = event.content or task_reply
                        elif event.type == "tool_call" and event.tool_name:
                            all_tool_calls.append(event.tool_name)

                except Exception as e:
                    logger.error(f"任务 {task.task_id} 执行失败: {e}")
                    task_reply = f"[错误] {e}"
                    # Push error to SSE so frontend knows the task failed
                    error_evt = {
                        "type": "error",
                        "content": f"任务执行失败: {e}",
                    }
                    if is_inter_terminal:
                        error_evt["it_message"] = True
                    redis_client.stream_append(terminal_id, json.dumps(
                        error_evt, ensure_ascii=False))
                    # Re-add to pool so it can be retried
                    task_plugin.add_external_task(task)

                # ── Restore dispatch context ──
                summary_text = task_reply[:300] if task_reply else "(无回复)"
                agent._react.memory.restore_checkpoint(
                    append_summaries=[f"[{task.task_id}] {summary_text}"]
                )

                # Push task boundary event
                task_done_evt = {
                    "type": "task_done",
                    "content": f"完成任务 [{task.task_id}]",
                }
                if is_inter_terminal:
                    task_done_evt["it_message"] = True
                redis_client.stream_append(terminal_id, json.dumps(
                    task_done_evt, ensure_ascii=False))

                final_reply = task_reply
                logger.info(
                    f"Dispatch: 完成任务 {task.task_id}, "
                    f"reply_len={len(task_reply)}, remaining={task_plugin.pool.size}"
                )

            return final_reply, all_tool_calls

        # 控制队列超时标记，区分「无消息」和「None 退出哨兵」
        _CTRL_TIMEOUT = object()
        _dispatching = False  # 防重入：一次只允许一个 dispatch 在进行

        while not is_exit_signaled():
            # ── 获取下一个指令 ──
            ctrl = _CTRL_TIMEOUT
            if task_plugin is not None:
                # 插件模式：从控制队列取指令（非阻塞）
                try:
                    ctrl = task_plugin.control_queue.get(timeout=0.1)
                except Exception:
                    pass
            else:
                # 错误模式：直接轮询 cmd_queue
                try:
                    ctrl = cmd_queue.get(timeout=1.0)
                except Exception:
                    pass

            # ── 超时 → 检查新任务 ──
            if ctrl is _CTRL_TIMEOUT:
                pass  # fall through to new-task check below

            # ── 退出哨兵 ──
            elif ctrl is None:
                logger.info("收到退出哨兵")
                break

            # ── reconnect ──
            elif isinstance(ctrl, dict) and ctrl.get("cmd") == "reconnect":
                logger.info("收到重连指令，尝试重新建立 SSH 连接...")
                # 停止旧插件
                if task_plugin:
                    task_plugin.stop()
                    task_plugin = None
                if ssh:
                    try:
                        ssh.close()
                    except Exception:
                        pass
                    ssh = None
                agent = None

                ssh = SSHClient(terminal_id)
                ssh_ok = ssh.connect(
                    host=terminal_info["host"],
                    port=terminal_info.get("port", 22),
                    username=terminal_info.get("username", "root"),
                    password=terminal_info.get("password"),
                    private_key_path=terminal_info.get("private_key_path"),
                )

                if ssh_ok:
                    state = "online"
                    task_plugin = TaskQueuePlugin(cmd_queue, max_pending=50, redis_client=redis_client)
                    task_plugin.start()
                    agent = AgentGraph(ssh, redis_client, task_plugin=task_plugin,
                                       exit_check=is_exit_signaled)
                    if agent._react and agent._react.memory:
                        agent._react.memory._cfg.backend = JsonlBackend(_conv_dir)
                    _report_state("idle", error="")
                    logger.info("SSH 重连成功，任务队列插件已重启")
                else:
                    state = "error"
                    _report_state("error", error="SSH 重连失败")
                    logger.warning("SSH 重连失败")
                continue

            # ── 不可识别的控制指令 ──
            if isinstance(ctrl, dict):
                logger.warning(f"主循环忽略未知控制指令: {ctrl.get('cmd', '?')}")
                continue

            # ── 检查新任务 ──
            # 触发条件: 事件标记置位 OR 池中仍有未处理任务（安全兜底）
            # _dispatching 防重入：一次只允许一个 dispatch 在进行
            has_work = (
                task_plugin is not None
                and not _dispatching
                and (task_plugin.has_new_task() or not task_plugin.pool.is_empty)
            )
            if not has_work:
                # No work — brief sleep to avoid busy-wait
                time.sleep(0.08)
                continue

            if state == "error" or agent is None or agent._react is None:
                logger.warning("终端处于错误状态或未配置 LLM，无法处理任务")
                task_plugin.clear_flag()
                continue

            # ── 调度 Agent 处理待处理任务（流式） ──
            _dispatching = True
            logger.info(
                f"检测到新任务，触发 Agent 调度 (pool_size={task_plugin.pool.size})"
            )

            # 重置 done 标记，准备新的流式推送
            redis_client.stream_reset(terminal_id)
            redis_client.report_heartbeat(terminal_id, extra={
                "task_id": "dispatch",
                "status": "running",
                "last_command": "dispatch",
                "state": state,
                "ssh_alive": True,
            })

            if agent._agent_logger:
                agent._agent_logger.dispatch_start(task_plugin.pool.size, "")

            try:
                reply, tool_calls_made = event_loop.run_until_complete(
                    _run_dispatch_loop(
                        agent=agent,
                        task_plugin=task_plugin,
                        redis_client=redis_client,
                        terminal_id=terminal_id,
                        logger=logger,
                    )
                )

                logger.info(
                    f"调度轮次完成: tool_calls={tool_calls_made}, "
                    f"reply_len={len(reply)}, remaining_tasks={task_plugin.pool.size}"
                )

                # Push a single dispatch-level done event (per-task done
                # events are suppressed — see _run_dispatch_loop above).
                redis_client.stream_append(
                    terminal_id,
                    json.dumps({"type": "done", "content": reply[:2000] if reply else ""}, ensure_ascii=False),
                )
                redis_client.stream_done(terminal_id)
                redis_client.report_heartbeat(terminal_id, extra={
                    "task_id": "dispatch",
                    "status": "done" if task_plugin.pool.is_empty else "pending",
                    "last_command": json.dumps(tool_calls_made, ensure_ascii=False) if tool_calls_made else "dispatch",
                    "last_result": "",
                    "last_error": "",
                    "exit_code": 0,
                    "llm_response": reply[:2000] if reply else "(无回复)",
                    "state": state,
                    "ssh_alive": True,
                })
                if agent._agent_logger:
                    agent._agent_logger.dispatch_end(
                        task_plugin.pool.size, len(tool_calls_made), len(reply),
                        tool_calls=[tc for tc in tool_calls_made],
                    )
            except Exception as e:
                logger.error(f"Agent 调度执行异常: {e}")

                if agent._agent_logger:
                    agent._agent_logger.error(f"dispatch_error: {e}", 0, type(e).__name__)
                redis_client.stream_append(
                    terminal_id,
                    json.dumps({"type": "error", "content": str(e)}, ensure_ascii=False),
                )
                redis_client.stream_done(terminal_id)
                redis_client.report_heartbeat(terminal_id, extra={
                    "task_id": "dispatch",
                    "status": "failed",
                    "last_command": "dispatch",
                    "last_error": str(e),
                    "state": state,
                    "ssh_alive": True,
                })
            finally:
                _dispatching = False

    except Exception as e:
        logger.error(f"子进程运行异常: {type(e).__name__}: {e}")
    finally:
        cleanup()
        logger.info(f"子进程退出 (PID={os.getpid()})")


# =============================================================================
# 全局巡检
# =============================================================================

def _patrol_loop():
    """
    主进程巡检线程：
    定期扫描 Redis 中所有终端的心跳时间，
    超时终端标记为离线并销毁对应子进程。
    """
    patrol_interval = get_env_int("HEARTBEAT_INTERVAL", 3)
    offline_timeout = get_env_int("TERMINAL_OFFLINE_TIMEOUT", 10)

    _logger.info(f"巡检线程启动: 间隔={patrol_interval}s, 超时={offline_timeout}s")

    while not _patrol_stop_event.is_set():
        _patrol_stop_event.wait(timeout=patrol_interval)

        if _patrol_stop_event.is_set():
            break

        try:
            if not _redis or not _redis.is_connected():
                continue

            all_terminals = _redis.get_all_terminals()
            now = time.time()

            for tid, tstate in all_terminals.items():
                last_hb = tstate.get("last_heartbeat", 0)
                elapsed = now - last_hb

                if elapsed > offline_timeout:
                    _logger.warning(
                        f"[{tid}] 心跳超时 (elapsed={elapsed:.1f}s > timeout={offline_timeout}s)，"
                        f"标记为离线"
                    )
                    _redis.update_status(tid, {"online": False})

                    with _processes_lock:
                        tp = _processes.get(tid)
                        if tp:
                            _logger.info(f"[{tid}] 正在终止离线终端的子进程...")
                            try:
                                tp.cmd_queue.put(None)
                                tp.process.join(timeout=5)
                                if tp.process.is_alive():
                                    tp.process.terminate()
                                    tp.process.join(timeout=3)
                            except Exception as e:
                                _logger.error(f"[{tid}] 终止子进程异常: {e}")
                            finally:
                                del _processes[tid]

                    _redis.delete_terminal(tid)

        except Exception as e:
            _logger.error(f"巡检异常: {type(e).__name__}: {e}")


# =============================================================================
# 启动时清理孤儿进程
# =============================================================================

def _kill_orphaned_workers() -> int:
    """
    杀死上次会话残留的 multiprocessing 子进程。

    当主进程被 SIGKILL 强制终止时，子进程会变成孤儿继续运行，
    向 Redis 发送心跳导致已删除终端反复出现。
    通过匹配命令行中的 multiprocessing.spawn 特征识别并清理它们。
    返回杀死的进程数。
    """
    import subprocess
    killed = 0
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid,args"],
            capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.splitlines():
            if "multiprocessing.spawn" in line or "spawn_main" in line:
                # 跳过 resource_tracker（它不发送心跳，但会在父进程死后自行退出）
                if "resource_tracker" in line:
                    continue
                parts = line.strip().split(None, 1)
                if not parts:
                    continue
                try:
                    pid = int(parts[0])
                    # 不杀自己
                    if pid == os.getpid():
                        continue
                    os.kill(pid, 9)
                    killed += 1
                    _logger.info(f"已清理孤儿子进程: PID={pid}")
                except (ValueError, ProcessLookupError, PermissionError):
                    pass
    except Exception as e:
        _logger.warning(f"清理孤儿进程时出错: {e}")

    if killed > 0:
        _logger.info(f"共清理 {killed} 个孤儿子进程")
    return killed


# =============================================================================
# 启动时恢复终端
# =============================================================================

def _respawn_saved_terminals() -> int:
    """
    从 terminals.json 加载记录并重新创建子进程。
    返回恢复的终端数。
    """
    records = _load_terminal_records()
    if not records:
        _logger.info("无持久化终端记录，全新启动")
        return 0

    _logger.info(f"正在恢复 {len(records)} 个已保存终端...")
    ctx = get_context("spawn")
    count = 0

    for tid, rec in records.items():
        with _processes_lock:
            if tid in _processes:
                continue

        terminal_info = {
            "terminal_id": tid,
            "host": rec.get("host", ""),
            "port": rec.get("port", 22),
            "username": rec.get("username", "root"),
            "password": rec.get("password"),
            "private_key_path": rec.get("private_key_path"),
            "registered_at": rec.get("registered_at", time.time()),
        }

        cmd_queue = ctx.Queue()
        process = ctx.Process(
            target=_run_terminal_worker,
            args=(terminal_info, cmd_queue),
            name=f"agent-{tid}",
            daemon=True,
        )
        process.start()

        tp = TerminalProcess(
            terminal_id=tid,
            process=process,
            cmd_queue=cmd_queue,
        )

        with _processes_lock:
            _processes[tid] = tp

        _logger.info(f"[{tid}] 已恢复 (PID={process.pid}), host={rec.get('host')}")
        count += 1

    return count


# =============================================================================
# FastAPI 应用生命周期
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 生命周期管理：启动时恢复终端 + 巡检，关闭时持久化 + 清理。"""
    global _redis, _patrol_thread

    _logger.info("═══ OpenCrux 启动 ═══")

    # --- 启动阶段 ---
    from config.wizard import ensure_configured
    ensure_configured()

    _redis = RedisClient()
    if not _redis.connect():
        _logger.error("Redis 连接失败，服务不可用")
        raise RuntimeError("Redis connection failed")

    # 清除上次会话残留的 Redis 数据（子进程心跳 TTL 过期后自动消失，
    # 但主动清理更干净——不清除持久化的终端记录，只清 Redis）
    stale_count = _redis.delete_all_terminals()
    if stale_count > 0:
        _logger.info(f"已清除 {stale_count} 个残留 Redis 记录")

    # 杀死上次会话残留的孤儿 multiprocessing 子进程
    # 当主进程被 SIGKILL 杀掉时，子进程会变成孤儿并继续向 Redis 发送心跳，
    # 导致已删除的终端再次出现
    _kill_orphaned_workers()

    # 恢复已保存的终端
    restored = _respawn_saved_terminals()
    _logger.info(f"已恢复 {restored} 个终端子进程")

    # 启动巡检线程
    _patrol_stop_event.clear()
    _patrol_thread = threading.Thread(target=_patrol_loop, daemon=True, name="patrol")
    _patrol_thread.start()

    _logger.info(f"API 网关就绪: http://{get_env('API_HOST', '0.0.0.0')}:{get_env_int('API_PORT', 8000)}")
    yield

    # --- 关闭阶段 ---
    _logger.info("═══ OpenCrux 正在关闭... ═══")

    # 1. 停止巡检
    _patrol_stop_event.set()

    # 2. 持久化当前终端记录（已在 register 时实时写入，此处做最终确认保存）
    current_records = _load_terminal_records()
    if current_records:
        _save_terminal_records(current_records)
        _logger.info(f"已保存 {len(current_records)} 个终端记录")

    # 3. 通知所有子进程退出
    with _processes_lock:
        for tid, tp in list(_processes.items()):
            _logger.info(f"[{tid}] 发送退出信号...")
            try:
                tp.cmd_queue.put(None)
            except Exception:
                pass

    # 4. 等待子进程退出
    with _processes_lock:
        for tid, tp in list(_processes.items()):
            _logger.info(f"[{tid}] 等待子进程退出...")
            tp.process.join(timeout=10)
            if tp.process.is_alive():
                _logger.warning(f"[{tid}] 超时未退出，强制终止")
                tp.process.terminate()
                tp.process.join(timeout=3)

    _processes.clear()

    # 5. 最后一次保存（确保并发安全）
    if current_records:
        _save_terminal_records(current_records)

    # 6. 关闭 Redis
    if _redis:
        _redis.close()
        _redis = None

    _logger.info("═══ OpenCrux 已关闭 ═══")


# =============================================================================
# FastAPI 应用 & 接口
# =============================================================================

app = FastAPI(
    title="OpenCrux — LAN AI Hub Agent System",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prevent browser caching of static files during development
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

class _NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response: Response = await call_next(request)
        if request.url.path.startswith("/dashboard"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

app.add_middleware(_NoCacheStaticMiddleware)
app.mount("/dashboard", StaticFiles(directory=os.path.join(PROJECT_ROOT, "static"), html=True), name="static")


# ---- POST /register ----

@app.post("/register", response_model=ApiResponse)
def register_terminal(req: RegisterRequest):
    """
    注册新终端（terminal_id 由系统自动生成）：
    1. 自动生成唯一 terminal_id
    2. 持久化终端记录到 terminals.json
    3. 创建子进程（SSH 失败也不会退出，而进入 error 状态）
    """
    terminal_id = _generate_terminal_id()

    with _processes_lock:
        if terminal_id in _processes and _processes[terminal_id].process.is_alive():
            # 极低概率碰撞，重新生成
            terminal_id = _generate_terminal_id()

    # 持久化终端记录
    terminal_info = {
        "terminal_id": terminal_id,
        "host": req.host,
        "port": req.port,
        "username": req.username,
        "password": req.password,
        "private_key_path": req.private_key_path,
        "label": req.label or terminal_id,
        "registered_at": time.time(),
    }
    _add_terminal_record(terminal_info)

    # 创建子进程
    ctx = get_context("spawn")
    cmd_queue = ctx.Queue()

    process = ctx.Process(
        target=_run_terminal_worker,
        args=(terminal_info, cmd_queue),
        name=f"agent-{terminal_id}",
        daemon=True,
    )
    process.start()

    tp = TerminalProcess(
        terminal_id=terminal_id,
        process=process,
        cmd_queue=cmd_queue,
    )

    with _processes_lock:
        _processes[terminal_id] = tp

    _logger.info(f"[{terminal_id}] 子进程已创建 (PID={process.pid})")

    return ApiResponse(
        success=True,
        message=f"终端 '{terminal_id}' 注册成功",
        data={
            "terminal_id": terminal_id,
            "pid": process.pid,
        },
    )


# ---- POST /terminal/{terminal_id}/replace ----

class ReplaceTerminalRequest(BaseModel):
    """替换终端：注册新终端（ID 自动生成）+ 迁移对话 + 注销旧终端"""
    host: str = Field(..., min_length=1, description="目标主机 IP 地址")
    port: int = Field(default=22, ge=1, le=65535, description="SSH 端口")
    username: str = Field(default="root", description="SSH 登录用户名")
    password: Optional[str] = Field(default=None, description="SSH 密码")
    private_key_path: Optional[str] = Field(default=None, description="SSH 私钥路径")
    label: Optional[str] = Field(default=None, min_length=1, max_length=64, description="终端显示名称/昵称")


def _migrate_conversations(old_tid: str, new_tid: str) -> int:
    """将 old_tid 的对话文件重命名为 new_tid。返回迁移数量。"""
    import glob
    conv_dir = os.path.join(DATA_DIR, "conversations")
    pattern = os.path.join(conv_dir, f"*::{old_tid}::*.jsonl")
    count = 0
    for f in glob.glob(pattern):
        basename = os.path.basename(f)
        new_name = basename.replace(f"::{old_tid}::", f"::{new_tid}::")
        new_path = os.path.join(conv_dir, new_name)
        os.replace(f, new_path)
        _logger.info(f"对话迁移: {basename} → {new_name}")
        count += 1
    return count


@app.post("/terminal/{terminal_id}/replace", response_model=ApiResponse)
def replace_terminal(terminal_id: str, req: ReplaceTerminalRequest):
    """
    替换终端（原子操作，新终端 ID 由系统自动生成）：
    1. 注册新终端
    2. 迁移旧终端的对话历史到新终端 ID
    3. 注销旧终端
    """
    new_tid = _generate_terminal_id()

    # 检查旧终端是否存在
    with _processes_lock:
        old_tp = _processes.get(terminal_id)

    if old_tp is None or not old_tp.process.is_alive():
        records = _load_terminal_records()
        if terminal_id not in records:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"终端 '{terminal_id}' 不存在",
            )

    # 1. 注册新终端
    terminal_info = {
        "terminal_id": new_tid,
        "host": req.host,
        "port": req.port,
        "username": req.username,
        "password": req.password,
        "private_key_path": req.private_key_path,
        "label": req.label or new_tid,
        "registered_at": time.time(),
    }

    with _processes_lock:
        if new_tid in _processes and _processes[new_tid].process.is_alive():
            new_tid = _generate_terminal_id()

    ctx = get_context("spawn")
    cmd_queue = ctx.Queue()
    process = ctx.Process(
        target=_run_terminal_worker,
        args=(terminal_info, cmd_queue),
        name=f"agent-{new_tid}",
        daemon=True,
    )
    process.start()

    new_tp = TerminalProcess(
        terminal_id=new_tid,
        process=process,
        cmd_queue=cmd_queue,
    )
    with _processes_lock:
        _processes[new_tid] = new_tp

    _logger.info(f"[{new_tid}] 新终端已创建 (PID={process.pid})")

    # 2. 迁移对话历史
    migrated = _migrate_conversations(terminal_id, new_tid)
    _logger.info(f"[{terminal_id}→{new_tid}] 已迁移 {migrated} 个对话文件")

    # 3. 注销旧终端（对话已迁移，worker cleanup 不会找到旧文件）
    try:
        with _processes_lock:
            tp = _processes.pop(terminal_id, None)
        if tp is not None:
            try:
                tp.cmd_queue.put(None, timeout=2)
            except Exception:
                pass
            tp.process.join(timeout=8)
            if tp.process.is_alive():
                tp.process.terminate()
                tp.process.join(timeout=3)
                if tp.process.is_alive():
                    tp.process.kill()
                    tp.process.join(timeout=2)
            _logger.info(f"[{terminal_id}] 旧终端已停止")
        if _redis:
            _redis.delete_terminal(terminal_id)
            _redis.stream_clear(terminal_id)
        _remove_terminal_record(terminal_id)
    except Exception as e:
        _logger.error(f"[{terminal_id}] 注销旧终端时出错: {e}")

    return ApiResponse(
        success=True,
        message=f"终端 '{terminal_id}' 已替换为 '{new_tid}'（迁移 {migrated} 个对话）",
        data={
            "old_terminal_id": terminal_id,
            "new_terminal_id": new_tid,
            "pid": process.pid,
            "migrated_conversations": migrated,
        },
    )


# ---- POST /execute ----

@app.post("/execute", response_model=ApiResponse)
def execute_command(req: ExecuteRequest):
    """
    向终端下发指令。
    terminal_id 留空时自动选择第一个在线且 SSH 已连接的终端。
    """
    tid = req.terminal_id
    if not tid:
        online = _redis.get_online_terminals() if _redis else {}
        for _tid, tstate in online.items():
            if tstate.get("ssh_alive"):
                with _processes_lock:
                    tp = _processes.get(_tid)
                if tp and tp.process.is_alive():
                    tid = _tid
                    break
        if not tid:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="没有可用的终端。请先通过 POST /register 注册一台机器。"
            )

    with _processes_lock:
        tp = _processes.get(tid)

    if tp is None or not tp.process.is_alive():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"终端 '{tid}' 未注册或已离线",
        )

    task_id = str(uuid.uuid4())[:8]

    task = {
        "cmd": "execute",
        "task_id": task_id,
        "user_input": req.user_input,
        "operator_id": req.operator_id,
        "conversation_id": req.conversation_id,
        "priority": req.priority,
        "thinking": req.thinking,
        "timestamp": time.time(),
    }

    try:
        tp.cmd_queue.put(task, timeout=2)
        _logger.info(f"[{tid}] 指令已入队: task_id={task_id}")
        return ApiResponse(
            success=True,
            message=f"指令已下发至终端 '{tid}'",
            data={"task_id": task_id, "user_input": req.user_input, "terminal_id": tid},
        )
    except Exception as e:
        _logger.error(f"[{tid}] 指令入队失败: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"指令下发失败: {e}",
        )


# ---- GET /status ----

@app.get("/status", response_model=ApiResponse)
def query_status(terminal_id: Optional[str] = None):
    """
    查询终端状态。
    - 不传 terminal_id: 返回所有终端全量状态（包括持久化记录中但进程已死的终端）
    - 传入 terminal_id: 返回指定终端状态
    """
    if not _redis or not _redis.is_connected():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis 不可用",
        )

    if terminal_id:
        tstate = _redis.get_terminal(terminal_id)
        if tstate is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"终端 '{terminal_id}' 无状态记录",
            )
        # 补充持久化记录中的静态字段（Redis 重启后心跳重建可能丢失 host 等）
        records = _load_terminal_records()
        rec = records.get(terminal_id)
        if rec:
            for field in ("host", "port", "username", "label"):
                if not tstate.get(field) and rec.get(field):
                    tstate[field] = rec[field]
        return ApiResponse(
            success=True,
            message=f"终端 '{terminal_id}' 状态",
            data=tstate,
        )

    all_terminals = _redis.get_all_terminals()
    online = _redis.get_online_terminals()

    # 用持久化记录补充缺失的静态字段（host/port/username）
    # Redis 重启后 update_status 重建的 key 没有这些字段
    records = _load_terminal_records()
    for tid, rec in records.items():
        if tid in all_terminals:
            for field in ("host", "port", "username", "label"):
                if not all_terminals[tid].get(field) and rec.get(field):
                    all_terminals[tid][field] = rec[field]
        else:
            all_terminals[tid] = {
                "terminal_id": tid,
                "host": rec.get("host", ""),
                "port": rec.get("port", 22),
                "username": rec.get("username", "root"),
                "label": rec.get("label", tid),
                "online": False,
                "ssh_alive": False,
                "status": "offline",
                "state": "offline",
            }

    return ApiResponse(
        success=True,
        message=f"共 {len(all_terminals)} 个终端记录，{len(online)} 个在线",
        data={
            "total": len(all_terminals),
            "online_count": len(online),
            "terminals": all_terminals,
        },
    )


# ---- GET /stream/{terminal_id} — SSE 流式推送 ----

@app.get("/stream/{terminal_id}")
async def stream_events(terminal_id: str, request: Request, cursor: int = 0):
    """
    SSE 端点：实时推送 Agent 的思考过程和工具调用结果。

    事件类型:
      - thinking_delta: 模型内部推理过程（深度思考模式）
      - task_start: 任务开始执行
      - text_delta: LLM 逐 token 输出
      - text_done: LLM 一段文本完成
      - tool_call: 即将调用工具
      - tool_result: 工具返回结果
      - ssh_output: SSH 命令实时输出
      - error: 执行出错
      - task_done: 任务执行完成
      - done: 整个任务完成

    查询参数:
      - cursor: 断线重连时的起始位置，避免重放旧事件

    前端用 EventSource 连接此端点获取实时更新。
    """
    if not _redis or not _redis.is_connected():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis 不可用",
        )

    # Respect browser's Last-Event-ID header (sent on auto-reconnect).
    # Falls back to the cursor query parameter if header is absent.
    last_event_id = request.headers.get("Last-Event-ID", "")
    if last_event_id and last_event_id.isdigit():
        cursor = max(cursor, int(last_event_id))

    async def event_generator():
        nonlocal cursor
        empty_polls = 0
        max_empty = 180  # heartbeat every ~14s (180 × 0.08s)
        max_idle = 600   # ~48s total idle before closing

        # Tell browser: reconnect after 1h (effectively disable auto-reconnect).
        # Reconnection is handled by frontend's startSSE() which checks /head.
        yield "retry: 3600000\n\n"

        while True:
            if await request.is_disconnected():
                break

            events = _redis.stream_read_since(terminal_id, cursor)
            if events:
                empty_polls = 0
                for evt_json in events:
                    cursor += 1
                    evt = json.loads(evt_json)
                    evt_type = evt.get("type", "")
                    line = ""
                    line += f"id: {cursor}\n"
                    line += f"event: {evt_type}\n"
                    line += f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    yield line
            else:
                empty_polls += 1
                if empty_polls >= max_idle:
                    break
                if empty_polls >= max_empty:
                    yield ": heartbeat\n\n"
                    empty_polls = 0

            # Adaptive poll: short delay when events are flowing, longer when idle
            poll_ms = 30 if empty_polls < 10 else 80
            await asyncio.sleep(poll_ms / 1000)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 nginx 缓冲
        },
    )


# ---- GET /stream/{terminal_id}/head — 获取事件流长度 ----

@app.get("/stream/{terminal_id}/head", response_model=ApiResponse)
def stream_head(terminal_id: str):
    """
    返回当前事件流的长度（已追加的事件数量）。
    前端刷新时使用此值作为 cursor，跳过已消费的旧事件，避免重复渲染。
    """
    if not _redis or not _redis.is_connected():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis 不可用",
        )
    length = _redis.stream_length(terminal_id)
    is_done = _redis.stream_is_done(terminal_id)
    return ApiResponse(
        success=True,
        message=f"终端 '{terminal_id}' 流式事件共 {length} 条",
        data={"terminal_id": terminal_id, "cursor": length, "is_done": is_done},
    )


# ---- POST /terminals/{terminal_id}/reconnect ----

@app.post("/terminals/{terminal_id}/reconnect", response_model=ApiResponse)
def reconnect_terminal(terminal_id: str):
    """
    向处于 error 状态的终端发送重连指令。
    子进程收到后将尝试重新建立 SSH 连接。
    """
    with _processes_lock:
        tp = _processes.get(terminal_id)

    if tp is None or not tp.process.is_alive():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"终端 '{terminal_id}' 未注册或进程已退出。请重新注册。",
        )

    try:
        tp.cmd_queue.put({"cmd": "reconnect"}, timeout=2)
        _logger.info(f"[{terminal_id}] 重连指令已发送")
        return ApiResponse(
            success=True,
            message=f"重连指令已发送至 '{terminal_id}'，请稍后查看状态",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"发送重连指令失败: {e}",
        )


# ---- POST /unregister ----

@app.post("/unregister", response_model=ApiResponse)
def unregister_terminal(req: UnregisterRequest):
    """
    注销终端：
    1. 发送退出哨兵至子进程 → 子进程自动清理自身文件
    2. 杀死子进程
    3. 清理 Redis 状态 + SSE 流
    4. 移除进程记录
    5. 清理所有关联文件（对话历史 + 日志）
    6. force=true 时同时删除持久化记录
    """
    with _processes_lock:
        tp = _processes.pop(req.terminal_id, None)

    if tp is None:
        # 进程不存在但可能有残留文件和持久化记录，按 force 处理
        if req.force:
            _remove_terminal_record(req.terminal_id)
            if _redis:
                _redis.delete_terminal(req.terminal_id)
                _redis.stream_clear(req.terminal_id)
            _cleanup_terminal_files(req.terminal_id)
            return ApiResponse(
                success=True,
                message=f"终端 '{req.terminal_id}' 持久化记录及文件已清除",
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"终端 '{req.terminal_id}' 未注册",
        )

    _logger.info(f"[{req.terminal_id}] 正在注销...")

    try:
        tp.cmd_queue.put(None, timeout=2)
    except Exception:
        pass

    tp.process.join(timeout=8)
    if tp.process.is_alive():
        _logger.warning(f"[{req.terminal_id}] 优雅退出超时，发送 SIGTERM")
        tp.process.terminate()
        tp.process.join(timeout=3)
        if tp.process.is_alive():
            _logger.warning(f"[{req.terminal_id}] SIGTERM 无效，发送 SIGKILL")
            tp.process.kill()
            tp.process.join(timeout=2)

    if _redis:
        _redis.delete_terminal(req.terminal_id)
        _redis.stream_clear(req.terminal_id)

    # 兜底清理：子进程正常退出时已在 cleanup() 中清理过，
    # 但被强杀时可能没执行 cleanup，这里确保文件不被残留
    _cleanup_terminal_files(req.terminal_id)

    if req.force:
        _remove_terminal_record(req.terminal_id)

    _logger.info(f"[{req.terminal_id}] 注销完成（子进程已终止，文件已清理）")
    return ApiResponse(
        success=True,
        message=f"终端 '{req.terminal_id}' 已注销，所有关联文件已清理",
    )


# ---- GET /terminals/{terminal_id}/tasks — 任务池状态 ----

@app.get("/terminals/{terminal_id}/tasks", response_model=ApiResponse)
def get_terminal_tasks(terminal_id: str):
    """查询指定终端的任务池状态（待处理任务列表）。"""
    if not _redis or not _redis.is_connected():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis 不可用",
        )

    tstate = _redis.get_terminal(terminal_id)
    if tstate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"终端 '{terminal_id}' 无状态记录",
        )

    return ApiResponse(
        success=True,
        message=f"终端 '{terminal_id}' 任务池状态",
        data={
            "terminal_id": terminal_id,
            "task_pool_size": tstate.get("task_pool_size", 0),
            "task_pool": tstate.get("task_pool", []),
            "state": tstate.get("state", "unknown"),
            "status": tstate.get("status", "unknown"),
        },
    )


# ---- GET / — 健康检查 ----

@app.get("/")
def health_check():
    return RedirectResponse(url="/dashboard/")


# ---- GET /whoami — 身份识别 ----

@app.get("/whoami")
def whoami(request: Request):
    """
    返回当前操作员的身份信息。
    """
    client_ip = request.client.host if request.client else "unknown"
    identity = resolve_identity(client_ip)
    return ApiResponse(
        success=True,
        message=f"身份识别: {identity['display_name']}",
        data=identity,
    )


# ---- PUT /config/thinking — 深度思考开关 ----

class ThinkingToggleRequest(BaseModel):
    enabled: bool = Field(..., description="是否启用深度思考模式")


@app.put("/config/thinking", response_model=ApiResponse)
def toggle_thinking(req: ThinkingToggleRequest):
    """
    持久化深度思考开关到 user_config.yaml。
    Agent 核心在每次 LLM 调用前会读取该配置并同步上报给云端服务商。
    """
    set_thinking(req.enabled)
    status_text = "已启用" if req.enabled else "已关闭"
    _logger.info(f"思考模式: {status_text}")
    return ApiResponse(
        success=True,
        message=f"深度思考模式{status_text}",
        data={"thinking": req.enabled},
    )


@app.get("/config/thinking", response_model=ApiResponse)
def get_thinking_status():
    """查询当前思考模式状态。"""
    current = get_ai_config()
    return ApiResponse(
        success=True,
        message=f"思考模式: {'启用' if current.thinking else '关闭'}",
        data={"thinking": current.thinking, "model": current.model, "provider": current.provider},
    )


# ---- 对话持久化辅助 ----

def _get_memory(operator_id: str) -> Memory:
    """创建文件后端 Memory 实例，指向 DATA_DIR/conversations/"""
    root = os.path.join(DATA_DIR, "conversations")
    # Context window 优先级：
    # 1. 环境变量 AGENT_MAX_CONTEXT_TOKENS
    # 2. 自动检测模型的实际 context window（缓存到 .data/model_context_window.json）
    # 3. 默认值 8000
    from config import get_ai_config, has_ai_key, get_model_context_window_sync
    
    if os.getenv("AGENT_MAX_CONTEXT_TOKENS"):
        max_tokens = get_env_int("AGENT_MAX_CONTEXT_TOKENS", 8000)
    elif has_ai_key():
        # 自动检测模型的实际 context window（结果缓存到文件）
        ai = get_ai_config()
        # 确保 base_url 以 /v1 结尾（OpenAI 兼容 API）
        base_url = ai.base_url
        if not base_url:
            if "deepseek" in ai.model:
                base_url = "https://api.deepseek.com/v1"
            else:
                base_url = "https://api.openai.com/v1"
        elif not base_url.endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"
        
        max_tokens = get_model_context_window_sync(
            model=ai.model,
            api_key=ai.api_key,
            base_url=base_url,
            fallback=8000,
        )
    else:
        max_tokens = 8000
    
    keep_recent = get_env_int("AGENT_KEEP_RECENT_MESSAGES", 20)
    return Memory(MemoryConfig(
        backend=JsonlBackend(root),
        context=ContextConfig(max_tokens=max_tokens, keep_recent=keep_recent),
    ))


# ---- 跨终端通信 ----

class InterTerminalSendRequest(BaseModel):
    from_tid: str = Field(..., description="发送方终端 ID")
    to_tid: str = Field(..., description="接收方终端 ID")
    message: str = Field(..., min_length=1, description="发送的消息内容")


@app.post("/inter_terminal/send", response_model=ApiResponse)
def inter_terminal_send(req: InterTerminalSendRequest):
    """
    跨终端通信：向指定终端发送消息。
    接收方 Agent 将在下一个 ReAct 轮次收到此消息并处理。
    返回 correlation_id，发送方可轮询 /inter_terminal/response/{correlation_id} 获取结果。
    """
    if not _redis or not _redis.is_connected():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Redis 不可用")

    # 检查接收方在线
    target = _redis.get_terminal(req.to_tid)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                           detail=f"终端 '{req.to_tid}' 未注册")
    if not target.get("online"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                           detail=f"终端 '{req.to_tid}' 当前离线")
    if not target.get("ssh_alive"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                           detail=f"终端 '{req.to_tid}' SSH 未连接")

    # 检查接收方 cmd_queue
    with _processes_lock:
        tp = _processes.get(req.to_tid)
    if tp is None or not tp.process.is_alive():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                           detail=f"终端 '{req.to_tid}' 进程不可用")

    correlation_id = str(uuid.uuid4())[:12]
    task_id = f"it-{correlation_id}"

    task = {
        "cmd": "execute",
        "task_id": task_id,
        "user_input": f"[Message from terminal {req.from_tid}] If the sender asked for data or a reply, use send_to_terminal to respond back to terminal {req.from_tid}:\n{req.message}",
        "operator_id": "web-terminal",
        "conversation_id": f"it:{req.from_tid}",
        "priority": 80,  # 跨终端消息高优先级
        "correlation_id": correlation_id,
        "reply_to": req.from_tid,
        "timestamp": time.time(),
    }

    # 预写入 pending 状态（120s TTL），接收方 listener 收到后更新为 received
    _redis.set_ack(correlation_id, "pending", "等待接收方确认...")

    try:
        tp.cmd_queue.put(task, timeout=2)
    except Exception as e:
        _redis.set_ack(correlation_id, "failed", f"消息发送失败: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                           detail=f"消息发送失败: {e}")

    _logger.info(f"[{req.from_tid}] → [{req.to_tid}] 跨终端消息已发送, cid={correlation_id}")
    return ApiResponse(
        success=True,
        message=f"消息已发送至 '{req.to_tid}'",
        data={"correlation_id": correlation_id, "task_id": task_id},
    )


@app.get("/inter_terminal/response/{correlation_id}", response_model=ApiResponse)
def inter_terminal_response(correlation_id: str):
    """查询跨终端通信的确认状态。"""
    if not _redis or not _redis.is_connected():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Redis 不可用")

    ack = _redis.get_ack(correlation_id)
    return ApiResponse(
        success=(ack.get("status") == "received"),
        message=ack.get("message", ""),
        data={"correlation_id": correlation_id, "status": ack.get("status", "unknown")},
    )


# ---- GET /conversations — 列出对话 ----

@app.get("/conversations")
def get_conversations(
    request: Request,
    operator_id: Optional[str] = None,
    terminal_id: Optional[str] = None,
):
    """
    列出某操作员的所有对话。
    - 不传 operator_id: 自动从请求 IP 识别操作员
    - 传入 terminal_id: 只列出该终端的对话
    """
    if not operator_id:
        client_ip = request.client.host if request.client else "unknown"
        identity = resolve_identity(client_ip)
        operator_id = identity["operator_id"]

    mem = _get_memory(operator_id)
    prefix = f"{operator_id}/{terminal_id}/" if terminal_id else f"{operator_id}/"
    keys = mem.list_conversations(prefix)

    conversations = []
    for key in keys:
        parts = key.split("/", 2)
        conv_tid = parts[1] if len(parts) > 1 else ""
        conv_cid = parts[2] if len(parts) > 2 else key
        mem2 = _get_memory(operator_id)
        mem2.load(key)
        msg_count = len(mem2.messages)
        conversations.append({
            "conversation_id": conv_cid,
            "name": conv_cid,
            "terminal_id": conv_tid,
            "message_count": msg_count,
            "key": key,
        })

    return ApiResponse(
        success=True,
        message=f"共 {len(conversations)} 个对话",
        data={
            "operator_id": operator_id,
            "conversations": conversations,
        },
    )


# ---- GET /conversations/{conversation_id}/messages — 获取对话消息 ----

@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: str,
    request: Request,
    operator_id: Optional[str] = None,
    terminal_id: Optional[str] = None,
):
    """
    获取指定对话的全部历史消息。
    需提供 operator_id 和 terminal_id 定位文件。
    """
    if not operator_id:
        client_ip = request.client.host if request.client else "unknown"
        identity = resolve_identity(client_ip)
        operator_id = identity["operator_id"]

    if not terminal_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="缺少 terminal_id 参数",
        )

    mem = _get_memory(operator_id)
    key = f"{operator_id}/{terminal_id}/{conversation_id}"
    found = mem.load(key)

    # 转换消息格式（适配前端展示）
    messages = []
    for msg in mem.messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role in ("user", "assistant", "system", "tool"):
            entry = {
                "role": role,
                "content": content,
                "timestamp": msg.get("timestamp", 0),
            }
            # 附带元数据字段（thinking、tool_call_id 等）
            if role == "user" and "thinking" in msg:
                entry["thinking"] = msg["thinking"]
            if role == "assistant" and "thinking_content" in msg:
                entry["thinking_content"] = msg["thinking_content"]
            if role == "tool":
                if "tool_call_id" in msg:
                    entry["tool_call_id"] = msg["tool_call_id"]
                if "name" in msg:
                    entry["tool_name"] = msg["name"]
            messages.append(entry)

    return ApiResponse(
        success=True,
        message=f"对话 '{conversation_id}' 共 {len(messages)} 条消息",
        data={
            "conversation_id": conversation_id,
            "terminal_id": terminal_id,
            "operator_id": operator_id,
            "messages": messages,
            "found": found,
        },
    )


# ---- GET /conversations/{conversation_id}/token-usage — 获取 token 使用统计 ----

@app.get("/conversations/{conversation_id}/token-usage")
def get_conversation_token_usage(
    conversation_id: str,
    request: Request,
    operator_id: Optional[str] = None,
    terminal_id: Optional[str] = None,
):
    """
    获取指定对话的 token 使用统计。
    返回：
      - current_tokens: 当前消息占用的 tokens
      - max_tokens: 最大 context window
      - remaining_tokens: 剩余 tokens
      - usage_percentage: 使用百分比
    """
    if not operator_id:
        client_ip = request.client.host if request.client else "unknown"
        identity = resolve_identity(client_ip)
        operator_id = identity["operator_id"]

    if not terminal_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="缺少 terminal_id 参数",
        )

    mem = _get_memory(operator_id)
    key = f"{operator_id}/{terminal_id}/{conversation_id}"
    found = mem.load(key)

    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"对话不存在: {conversation_id}",
        )

    # 获取 token 使用统计
    token_usage = mem.get_token_usage()

    return ApiResponse(
        success=True,
        message="token 使用统计",
        data={
            "conversation_id": conversation_id,
            "terminal_id": terminal_id,
            "operator_id": operator_id,
            **token_usage,
        },
    )


# ---- POST /conversations — 创建新对话 ----

@app.post("/conversations", response_model=ApiResponse)
def create_conversation(req: CreateConversationRequest):
    """创建新对话，或返回该终端已有的活跃对话（确保同终端多浏览器共享对话）。"""
    mem = _get_memory(req.operator_id)
    prefix = f"{req.operator_id}/{req.terminal_id}/"
    existing = mem.list_conversations(prefix)

    # Filter out inter-terminal conversations (it: prefix)
    own = [k for k in existing if not k.split("/", 2)[-1].startswith("it:")]
    if own:
        # Return the existing conversation — all browsers share the same one
        cid = own[0].split("/", 2)[-1]
        mem2 = _get_memory(req.operator_id)
        mem2.load(own[0])
        return ApiResponse(
            success=True,
            message=f"复用已有对话 '{cid}'",
            data={
                "conversation_id": cid,
                "operator_id": req.operator_id,
                "terminal_id": req.terminal_id,
                "name": cid,
                "message_count": len(mem2.messages),
            },
        )

    cid = req.name or str(int(time.time()))
    key = f"{req.operator_id}/{req.terminal_id}/{cid}"
    mem.save(key)
    return ApiResponse(
        success=True,
        message=f"对话 '{cid}' 已创建",
        data={
            "conversation_id": cid,
            "operator_id": req.operator_id,
            "terminal_id": req.terminal_id,
            "name": cid,
        },
    )


# ---- DELETE /conversations/{conversation_id} — 删除对话 ----

@app.delete("/conversations/{conversation_id}")
def remove_conversation(
    conversation_id: str,
    request: Request,
    operator_id: Optional[str] = None,
    terminal_id: Optional[str] = None,
):
    """
    删除指定对话。需提供 operator_id 和 terminal_id 定位文件。
    """
    if not operator_id:
        client_ip = request.client.host if request.client else "unknown"
        identity = resolve_identity(client_ip)
        operator_id = identity["operator_id"]

    if not terminal_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="缺少 terminal_id 参数",
        )

    mem = _get_memory(operator_id)
    key = f"{operator_id}/{terminal_id}/{conversation_id}"
    ok = mem.delete(key)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"对话 '{conversation_id}' 不存在",
        )

    return ApiResponse(
        success=True,
        message=f"对话 '{conversation_id}' 已删除",
    )


# ---- POST /upload/{terminal_id} ----

@app.post("/upload/{terminal_id}", response_model=ApiResponse)
async def upload_files(
    terminal_id: str,
    files: list[UploadFile] = FileParam(..., description="上传的文件，支持多文件同时上传"),
):
    """
    上传文件至指定终端的临时目录。

    - 文件存储路径：DATA_DIR/uploads/{terminal_id}/
    - 同名文件直接覆盖（只保留最新）
    - 终端注销时目录自动清理
    """
    # Validate terminal exists
    with _processes_lock:
        tp = _processes.get(terminal_id)
    if tp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"终端 '{terminal_id}' 未注册或不在线",
        )

    upload_dir = os.path.join(DATA_DIR, "uploads", terminal_id)
    os.makedirs(upload_dir, exist_ok=True)

    saved = []
    for f in files:
        # Secure filename: strip path components
        safe_name = os.path.basename(f.filename or "unnamed")
        if not safe_name:
            safe_name = "unnamed"

        dest = os.path.join(upload_dir, safe_name)
        try:
            content = await f.read()
            with open(dest, "wb") as fh:
                fh.write(content)
            saved.append(safe_name)
            _logger.info(f"[{terminal_id}] 文件已上传: {safe_name} ({len(content)} bytes)")
        except Exception as e:
            _logger.error(f"[{terminal_id}] 上传文件失败 {safe_name}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"保存文件 '{safe_name}' 失败: {e}",
            )

    return ApiResponse(
        success=True,
        message=f"已保存 {len(saved)} 个文件: {', '.join(saved)}",
        data={"saved": saved, "directory": upload_dir},
    )


# =============================================================================
# 主入口
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    host = get_env("API_HOST", "0.0.0.0")
    port = get_env_int("API_PORT", 8000)

    _logger.info(f"启动 OpenCrux 服务: {host}:{port}")
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        log_level=get_env("LOG_LEVEL", "info").lower(),
        reload=False,
    )
