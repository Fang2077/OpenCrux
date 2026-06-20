"""
graph/tools — 工具抽象层

架构原则：
  hub    — 中枢侧只读工具（查 Redis、列出终端），不触碰任何终端机
  bridge — SSH 桥接工具，所有终端操作通过此路由，不修改中枢机环境
  search — 中枢侧搜索工具（Tavily 网页搜索）

每类工具返回 react_schema.Tool — 纯 dataclass，无 LangChain 依赖。
"""

from graph.tools.ssh_tools import create_ssh_execute_tool, create_ssh_interactive_tool
from graph.tools.hub_tools import (
    create_list_terminals_tool,
    create_get_terminal_info_tool,
)
from graph.tools.tavily_tools import create_tavily_tool
from graph.tools.file_read_tools import create_read_file_tool, create_read_uploaded_files_tool
from graph.react_schema import Tool, tool_from_langchain

from ssh_client import SSHClient
from redis_client import RedisClient


def build_tools(
    ssh_client: SSHClient,
    redis_client: RedisClient,
) -> list[Tool]:
    """
    构建原生 Tool 列表。

    注入 SSH/Redis 客户端，创建所有工具并转换为原生 Tool。
    中枢机环境不受任何工具修改——所有变更操作只能通过 ssh_execute 桥接到终端。
    """
    tools: list[Tool] = []

    # Bridge — 终端桥接工具（注入 Redis 用于流式进度推送）
    tid = ssh_client._terminal_id if hasattr(ssh_client, '_terminal_id') else ""
    lc_ssh = create_ssh_execute_tool(ssh_client, redis_client, tid)
    native_ssh = tool_from_langchain(lc_ssh)
    native_ssh.category = "bridge"
    tools.append(native_ssh)

    lc_interactive = create_ssh_interactive_tool(ssh_client, redis_client, tid)
    native_interactive = tool_from_langchain(lc_interactive)
    native_interactive.category = "bridge"
    tools.append(native_interactive)

    # Hub — 中枢侧只读工具
    lc_list = create_list_terminals_tool(redis_client)
    native_list = tool_from_langchain(lc_list)
    native_list.category = "hub"
    tools.append(native_list)

    lc_info = create_get_terminal_info_tool(redis_client)
    native_info = tool_from_langchain(lc_info)
    native_info.category = "hub"
    tools.append(native_info)

    # Search — 网页搜索工具
    lc_search = create_tavily_tool()
    native_search = tool_from_langchain(lc_search)
    native_search.category = "search"
    tools.append(native_search)

    # File — 文件阅读工具（终端侧）
    lc_read = create_read_file_tool(ssh_client)
    native_read = tool_from_langchain(lc_read)
    native_read.category = "bridge"
    tools.append(native_read)

    # Uploads — 上传文件读取工具（中枢侧，无参数开关式）
    from utils import DATA_DIR
    lc_uploads = create_read_uploaded_files_tool(tid, DATA_DIR)
    native_uploads = tool_from_langchain(lc_uploads)
    native_uploads.category = "hub"
    tools.append(native_uploads)

    return tools
