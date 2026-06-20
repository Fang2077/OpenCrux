"""
inter_terminal_tools.py — Cross-terminal messaging tool.

Provides one LLM-visible tool:
  - send_to_terminal: Send a message to another terminal and wait for acknowledgement.
"""

from __future__ import annotations

import time
import json
import http.client
from urllib.parse import urlparse
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from utils import get_logger

_logger = get_logger("inter-terminal-tools")


class SendToTerminalArgs(BaseModel):
    target_tid: str = Field(
        ...,
        description="Target terminal ID (recipient). Use list_terminals to see all registered terminals.",
    )
    message: str = Field(
        ...,
        description="Message content to send. The target terminal's agent receives this as a new task.",
    )


def _http_request(method: str, url: str, body: dict | None = None, timeout: int = 15) -> dict:
    """HTTP request via http.client — bypasses urllib's system proxy resolution.

    urllib on macOS reads System Preferences proxy settings (WPAD/PAC/etc.)
    and may route localhost traffic through a proxy that drops the connection.
    http.client connects directly, avoiding this entirely.
    """
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path + ("?" + parsed.query if parsed.query else "")

    data_bytes: bytes | None = None
    if body is not None:
        data_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Connection": "close",
    }

    last_error = None
    for attempt in range(2):
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request(method, path, body=data_bytes, headers=headers)
            resp = conn.getresponse()
            resp_data = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                # Try to extract FastAPI's detail field
                try:
                    detail = json.loads(resp_data).get("detail", resp_data[:200])
                except Exception:
                    detail = resp_data[:200]
                raise RuntimeError(detail)
            return json.loads(resp_data)
        except RuntimeError:
            raise  # re-raise our own errors (HTTP 4xx/5xx)
        except (OSError, http.client.HTTPException, ValueError, TimeoutError) as e:
            last_error = RuntimeError(f"Connection error: {e}")
        finally:
            conn.close()
        if attempt == 0:
            time.sleep(0.5)
    raise last_error  # type: ignore[misc]


def create_send_to_terminal_tool(
    terminal_id: str,
    api_base: str = "http://localhost:8000",
) -> StructuredTool:
    """
    Create a cross-terminal messaging tool.

    Tool flow:
    1. POST /inter_terminal/send to deliver the message
    2. Poll GET /inter_terminal/response/{cid} every 2 s for delivery status
    3. Return success if acknowledged within 60 s; fail on timeout or offline
    """

    def _send(target_tid: str, message: str) -> str:
        # Prevent self-messaging
        if target_tid == terminal_id:
            return "[跨终端消息] 错误: 不能给自己发消息，请选择其他终端。"

        # 1. Send the message
        try:
            resp = _http_request("POST", f"{api_base}/inter_terminal/send", body={
                "from_tid": terminal_id,
                "to_tid": target_tid,
                "message": message,
            })
        except RuntimeError as e:
            return f"[跨终端消息] 发送失败: {e}"
        except Exception as e:
            return f"[跨终端消息] 异常: {type(e).__name__}: {e}"

        cid = resp.get("data", {}).get("correlation_id", "")
        if not cid:
            return f"[跨终端消息] 发送失败: 未获取到追踪ID ({resp})"

        # 2. Poll for acknowledgement (up to 60 s)
        deadline = time.time() + 60
        while time.time() < deadline:
            time.sleep(2)
            try:
                poll = _http_request("GET", f"{api_base}/inter_terminal/response/{cid}")
            except RuntimeError as e:
                return f"[跨终端消息] 状态查询失败: {e}"

            status = poll.get("data", {}).get("status", "pending")
            msg = poll.get("message", "")

            if status == "received":
                return (
                    f"[跨终端消息] 已送达终端 '{target_tid}'\n"
                    f"对方 Agent 已确认收到\n"
                    f"追踪ID: {cid}"
                )
            elif status == "failed":
                return f"[跨终端消息] 发送失败: {msg or '接收方处理异常'}"

        return (
            f"[跨终端消息] 发送超时: 终端 '{target_tid}' 60秒内未确认\n"
            f"可能原因: 目标终端忙碌、离线、或 Agent 无响应\n"
            f"追踪ID: {cid}"
        )

    return StructuredTool(
        name="send_to_terminal",
        description=(
            "Send a message to another registered terminal. The target terminal's agent "
            "receives and processes the message as a new task. "
            "Parameter target_tid: recipient terminal ID (use list_terminals to see all terminals). "
            "Parameter message: the content to send. "
            "Returns success once the recipient acknowledges receipt; fails if the target is "
            "offline or does not acknowledge within 60 s. "
            "Do not send messages to yourself."
        ),
        args_schema=SendToTerminalArgs,
        func=_send,
    )
