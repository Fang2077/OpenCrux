"""
ssh_tools.py — SSH 桥接工具

所有可能改变终端环境、或需要在终端上执行的命令，统一通过这里的工具路由。
中枢机环境不会被任何工具修改。
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from ssh_client import SSHClient


# ══════════════════════════════════════════════════════════════════════════════
# Pydantic args schemas — LLM 的 function calling 参数定义
# ══════════════════════════════════════════════════════════════════════════════

class SSHExecuteArgs(BaseModel):
    command: str = Field(
        ...,
        description="要在终端机上执行的 Shell 命令。支持管道、重定向、变量替换等标准 Shell 语法。",
    )
    timeout: int = Field(
        default=120,
        description="命令执行超时时间（秒），默认120秒。安装软件、下载文件等耗时操作请设置≥300。",
    )


class SSHInteractiveArgs(BaseModel):
    """ssh_interactive 工具的参数 schema — 支持交互式命令执行。"""

    command: str = Field(
        ...,
        description="要在终端机上执行的命令。支持任何需要交互式输入的命令（sudo、passwd、apt install 等）。",
    )
    stdin: str = Field(
        default="",
        description=(
            "发送给命令标准输入的文本。用于自动回复交互提示。"
            "多行输入用 \\n 分隔，例如：'old_password\\nnew_password\\nnew_password'。"
            "常见用法：sudo -S 命令需要密码时，stdin='密码'；"
            "确认提示 [Y/n] 时，stdin='y'。"
        ),
    )
    timeout: int = Field(
        default=120,
        description="命令执行超时时间（秒），默认120秒。sudo安装等交互操作可能需更长时间。",
    )


# ══════════════════════════════════════════════════════════════════════════════
# 工具工厂 — 捕获 SSH client 但不放入 LangGraph State
# ══════════════════════════════════════════════════════════════════════════════

def create_ssh_execute_tool(ssh_client: SSHClient, redis_client=None, terminal_id: str = "") -> StructuredTool:
    """
    创建 ssh_execute 桥接工具。

    这是中枢机和终端机之间的核心桥梁。
    LLM 通过调用此工具来在远程终端上执行任何 Shell 命令。
    所有可能改变终端环境、安装软件、修改文件的操作都通过此工具完成。
    中枢机自身的环境始终不受影响。
    """

    # Wire streaming progress callback — pushes real-time SSH output to SSE
    if redis_client and terminal_id:
        def _stream_progress(chunk: str) -> None:
            import json as _json
            redis_client.stream_append(
                terminal_id,
                _json.dumps({"type": "ssh_output", "content": chunk}, ensure_ascii=False),
            )
        ssh_client.set_stream_callback(_stream_progress)

    def _execute(command: str, timeout: int = 120) -> str:
        if not ssh_client.is_connected():
            return "[ERROR] SSH 连接已断开，无法执行命令。请等待终端恢复在线。"

        exit_code, stdout, stderr = ssh_client.execute(command, timeout=timeout)

        parts: list[str] = []
        if stdout:
            parts.append(stdout.rstrip())
        if stderr:
            parts.append(f"[stderr] {stderr.rstrip()}")
        if exit_code != 0:
            parts.append(f"[exit_code: {exit_code}]")

        return "\n".join(parts) if parts else "(无输出)"

    return StructuredTool(
        name="ssh_execute",
        description=(
            "在远程终端机上执行 Shell 命令。这是连接中枢和终端机的唯一桥梁。"
            "所有需要在终端上执行的操作——系统检查、文件操作、软件安装、"
            "进程管理、日志查看——都通过此工具完成。"
            "支持管道、重定向等标准 Shell 语法。"
            "注意：每次调用在独立 Shell 会话中执行，如需保持上下文请将多步命令用 && 串联。"
            "不要执行危险命令（rm -rf /、mkfs、dd 等）。"
            "执行结果会返回给中枢 Agent 作为后续决策的参考。"
        ),
        args_schema=SSHExecuteArgs,
        func=_execute,
    )


def create_ssh_interactive_tool(ssh_client: SSHClient, redis_client=None, terminal_id: str = "") -> StructuredTool:
    """
    创建 ssh_interactive 交互式工具。

    与 ssh_execute（一次性执行）不同，ssh_interactive 支持通过 stdin 参数
    向命令发送输入——用于自动回复密码提示、确认提示等交互式场景。

    典型场景：
      - sudo 需要密码 → stdin 提供密码
      - passwd 修改密码 → stdin 提供旧密码+新密码
      - apt/yum 确认安装 → stdin 提供 y
      - 任何需要根据提示输入的程序

    安全约束与 ssh_execute 一致——禁止危险命令。
    """

    def _interactive(command: str, stdin: str = "", timeout: int = 120) -> str:
        if not ssh_client.is_connected():
            return "[ERROR] SSH 连接已断开，无法执行命令。请等待终端恢复在线。"

        # 将 \\n 转义还原为真实换行符
        stdin_input = stdin.replace("\\n", "\n") if stdin else ""

        exit_code, stdout, stderr = ssh_client.execute_interactive(
            command, stdin_input=stdin_input, timeout=timeout,
        )

        parts: list[str] = []
        if stdout:
            parts.append(stdout.rstrip())
        if stderr:
            parts.append(f"[stderr] {stderr.rstrip()}")
        if exit_code != 0:
            parts.append(f"[exit_code: {exit_code}]")

        return "\n".join(parts) if parts else "(无输出)"

    return StructuredTool(
        name="ssh_interactive",
        description=(
            "在远程终端机上以交互模式执行命令。与 ssh_execute 不同，"
            "此工具支持向命令发送 stdin 输入，用于自动回复交互提示。"
            "适用场景：需要密码的 sudo 操作（如 sudo -S cmd）、需要确认的安装命令、"
            "passwd 修改密码、任何会提示用户输入的程序。"
            "用法：command 指定要执行的命令，stdin 指定要发送的输入"
            "（多行用 \\n 分隔，如 'password\\ny\\ny'）。"
            "注意：stdin 发送后会自动关闭输入流（EOF），命令收到 EOF 后应自行退出。"
            "如果命令不需要交互输入，请优先使用 ssh_execute（更轻量）。"
            "执行结果会返回给中枢 Agent 作为后续决策的参考。"
        ),
        args_schema=SSHInteractiveArgs,
        func=_interactive,
    )
