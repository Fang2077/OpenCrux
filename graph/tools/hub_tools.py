"""
hub_tools.py — 中枢侧只读工具

在中枢机上运行，只读 Redis，不触碰任何终端机。
用于提供跨终端感知能力。
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from redis_client import RedisClient


# ══════════════════════════════════════════════════════════════════════════════
# Pydantic args schemas
# ══════════════════════════════════════════════════════════════════════════════

class GetTerminalInfoArgs(BaseModel):
    terminal_id: str = Field(
        ...,
        description="终端 ID，例如 'server-db'、'local-pw'",
    )


# ══════════════════════════════════════════════════════════════════════════════
# 工具工厂
# ══════════════════════════════════════════════════════════════════════════════

def create_list_terminals_tool(redis_client: RedisClient) -> StructuredTool:
    """列出所有已注册终端及其在线状态。"""

    def _list() -> str:
        if not redis_client.is_connected():
            return "[ERROR] Redis 不可用，无法获取终端列表。"

        all_terms = redis_client.get_all_terminals()
        if not all_terms:
            return "当前没有已注册的终端。"

        lines = []
        for tid, tstate in all_terms.items():
            online = "在线" if tstate.get("online") else "离线"
            ssh = tstate.get("ssh_alive", False)
            ssh_str = "SSH正常" if ssh else "SSH断开"
            host = tstate.get("host", "?")
            user = tstate.get("username", "?")
            status = tstate.get("status", "?")
            lines.append(
                f"- {tid}: {online} | {ssh_str} | {user}@{host} | 状态: {status}"
            )
        return "\n".join(lines)

    return StructuredTool(
        name="list_terminals",
        description=(
            "列出所有已注册的终端及其在线状态、SSH 连接状态。"
            "当你需要了解当前有多少可用的终端机、哪些在线、哪些离线时使用此工具。"
            "此工具在中枢机上运行，只读 Redis 数据，不会操作任何终端机。"
        ),
        args_schema=None,
        func=_list,
    )


def create_get_terminal_info_tool(redis_client: RedisClient) -> StructuredTool:
    """获取指定终端的详细信息，包括最近任务结果。"""

    def _get_info(terminal_id: str) -> str:
        if not redis_client.is_connected():
            return "[ERROR] Redis 不可用。"

        t = redis_client.get_terminal(terminal_id)
        if t is None:
            return f"终端 '{terminal_id}' 没有状态记录（可能未注册或已被清理）。"

        online = "在线" if t.get("online") else "离线"
        ssh = "正常" if t.get("ssh_alive") else "断开"
        status = t.get("status", "?")
        last_cmd = t.get("last_command", "")
        last_result = t.get("last_result", "")
        llm_response = t.get("llm_response", "")
        last_error = t.get("last_error", "")

        lines = [
            f"终端: {terminal_id}",
            f"在线: {online} | SSH: {ssh}",
            f"最近任务状态: {status}",
        ]
        if last_cmd:
            lines.append(f"最近命令: {last_cmd[:200]}")
        if last_result:
            lines.append(f"最近结果: {last_result[:300]}")
        if llm_response:
            lines.append(f"最近 AI 回复: {llm_response[:300]}")
        if last_error:
            lines.append(f"最近错误: {last_error[:200]}")
        return "\n".join(lines)

    return StructuredTool(
        name="get_terminal_info",
        description=(
            "获取指定终端的详细信息，包括在线状态、SSH连接状态、最近执行的任务和结果。"
            "当你需要查看某台终端机的详细情况、或参考之前在该终端上的执行结果时使用。"
            "此工具在中枢机上运行，只读 Redis 数据。"
        ),
        args_schema=GetTerminalInfoArgs,
        func=_get_info,
    )
