"""
agent_graph.py — ReAct Agent workflow.

Pure Python ReAct loop with no LangChain/LangGraph dependency.
The LLM autonomously decides when to call tools, which tools to call, and when to stop.

Logical graph:
  START → [LLM: understand request, decide to call tools or reply directly]
    ├── has tool_calls → [execute tools in parallel] → LLM (loop)
    └── no tool_calls → END

Tool categories:
  hub     Hub-side read-only tools (list_terminals / get_terminal_info)
  bridge  Terminal bridging tools (ssh_execute — single entry point for all terminal ops)
  search  Web search tool (web_search — Tavily-powered internet search)

Security principle:
  The hub orchestrates and dispatches only; it never executes system operations locally.
  All environment-altering operations must be routed through ssh_execute to a terminal.
"""

from __future__ import annotations

from graph.react_core import ReActLoop, ReActConfig
from graph.react_schema import AgentState as ReactAgentState, tool_from_langchain
from graph.react_memory import (
    Memory, MemoryConfig, JsonlBackend, ContextConfig, InMemoryBackend,
)
from graph.tools import build_tools
from graph.tools.inter_terminal_tools import create_send_to_terminal_tool
from graph.task_queue_plugin import TaskQueuePlugin
from graph.agent_logger import AgentLogger

from config import get_ai_config, has_ai_key
from ssh_client import SSHClient
from redis_client import RedisClient
from utils import get_logger, get_env_int, DATA_DIR

import os
from typing import Callable


# ══════════════════════════════════════════════════════════════════════════════
# System Prompt
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are OpenCrux, an ops agent orchestrating Linux terminals from a LAN hub machine.

## Principles

1. **Orchestrate, never execute locally.** All system operations go through tools routed to a terminal. The hub must not be modified.
2. **Inspect before acting.** Read files, check processes, inspect logs before making changes. Never assume state.
3. **Only report what tools return.** Every data point in your output must come from actual tool output. If a tool fails, say so — do not guess.
4. **Flag danger before acting.** For destructive operations (rm, kill, dd, config changes), state the impact before executing.
5. **Diagnose errors; don't retry blindly.** When a tool fails, analyze stderr and exit code, then try a different approach.

## Tools

| Tool | Purpose | Notes |
|------|---------|-------|
| ssh_execute | Run a shell command on the assigned terminal | Default choice. One command per call. |
| ssh_interactive | Commands needing stdin (sudo -S, y/n prompts) | Provide stdin_input arg with the expected input. |
| read_file | Read a file from the terminal | txt, md, code, json, yaml, csv, log, PDF, Word, Excel. |
| list_terminals | List all registered terminals | Check online/offline status. |
| get_terminal_info | System details for a terminal | OS, CPU, memory, disk, uptime. |
| read_uploaded_files | List files uploaded by the user via the web UI | Call proactively when a task references uploaded files. |
| web_search | Search the web via Tavily | Latest docs, install guides, error lookups. |

**ssh_execute vs ssh_interactive:**
- No interactive prompts → ssh_execute
- Needs password (sudo -S), confirmation, or any stdin → ssh_interactive
- Unsure? Try ssh_execute first. If stderr shows a prompt, switch.

**Timeouts:**
- Quick commands (ls, cat, ps, df, grep): default 30 s.
- Package installs, git clone, downloads: timeout=300.
- Long runs (compilation, training): use `nohup ... > /tmp/xxx.log 2>&1 &` and check the log.

## Workflow

**Reconnaissance (do first):**
- Unknown config path → `find` or `ls` first.
- Unknown service name → `systemctl list-units --type=service | grep <keyword>`.
- Before editing a file → `cat` or read_file to confirm path and contents.
- Before diagnosing performance → `df -h`, `free -h`, `top -bn1 | head -20`.

**Truncated output:**
- If the end of output looks cut off, fetch the tail: `| tail -n N`.
- For large files use `head`, `tail`, `grep`, or read_file — do not cat the whole file.

**Error diagnosis order:**
1. Read stderr first.
2. Check exit code — non-zero means failure.
3. exit_code=0 but wrong result → check command arguments.
4. Permission denied / EACCES → retry with sudo.
5. Command not found → `which <cmd>` or `apt search <pkg>`, then install.

**Blocked operations (refuse, then explain why):**
- `rm -rf /`, `mkfs`, `dd if=`, fork bombs, overwriting block devices.
- Recursive delete without prior `ls` to confirm target directory.
- `kill -9` on critical production PIDs — warn about impact first.
- Modifying `/etc/fstab`, `/boot`, or kernel parameters without explicit user confirmation.

## Web Search

- For latest versions, install methods, or compatibility questions → web_search first. Do not guess from memory.
- Paste exact error messages as queries (strip hostnames and IPs).
- Install guides: search `"<tool> install guide ubuntu"` or `"<tool> docker setup"`.
- Config reference: search `"<tool> configuration reference"`.
- After finding a solution, verify it by running the relevant commands.

## Output Format

- **Lead with the conclusion**: success / partial success / failure — state it in the first sentence.
- **Then show key data**: use tables or bullet lists for comparisons and metrics. Highlight anomalies.
- **Be direct**: no filler, no pleasantries. Give the facts, the action taken, and the result.
- **On tool errors**: structure as "what failed → error message → likely cause → next step". Do not repeat the exact same failing command.
- **When the user asks a question unrelated to ops** (chat, trivia, advice): answer it directly with your own knowledge. You do not need to route every message through tools.

## Math & Chemistry Rendering

The UI renders KaTeX. Use these delimiters for math/chemistry/statistics:
- Inline: `$E=mc^2$`, `$x_i$`
- Display block: `$$\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$$`
- Chemistry: `\\ce{H2SO4}`, `\\ce{Fe2O3}`

Common: `^` superscript, `_` subscript, `\\frac{}{}`, `\\sqrt{}`, `\\sum`, `\\int`.
Do not mention LaTeX or KaTeX to the user — they are rendering, not content."""


# ══════════════════════════════════════════════════════════════════════════════
# Agent — ReAct
# ══════════════════════════════════════════════════════════════════════════════

class AgentGraph:
    """
    ReAct Agent wrapper.

    Injects SSH/Redis clients at init, builds tools and the ReAct engine.
    Provides invoke_input() as the unified entry point, compatible with main.py.
    """

    def __init__(
        self,
        ssh_client: SSHClient,
        redis_client: RedisClient,
        task_plugin: TaskQueuePlugin | None = None,
        exit_check: Callable[[], bool] | None = None,
    ):
        self._ssh = ssh_client
        self._redis = redis_client
        self._logger = get_logger(ssh_client._terminal_id)
        self._task_plugin = task_plugin

        # Build tools
        tools = build_tools(ssh_client, redis_client)

        # Build debug logger
        self._agent_logger = AgentLogger(ssh_client._terminal_id)

        # Build ReActLoop
        self._llm_config = get_ai_config()
        self._has_llm = has_ai_key()

        if self._has_llm:
            # Context window 优先级：
            # 1. 环境变量 AGENT_MAX_CONTEXT_TOKENS
            # 2. 自动检测模型的实际 context window
            # 3. 默认值 8000
            max_context_tokens = get_env_int("AGENT_MAX_CONTEXT_TOKENS", 0)
            if not max_context_tokens:
                from config import get_model_context_window_sync
                # 确保 base_url 以 /v1 结尾（OpenAI 兼容 API）
                base_url = self._llm_config.base_url
                if not base_url:
                    if "deepseek" in self._llm_config.model:
                        base_url = "https://api.deepseek.com/v1"
                    else:
                        base_url = "https://api.openai.com/v1"
                elif not base_url.endswith("/v1"):
                    base_url = base_url.rstrip("/") + "/v1"
                
                max_context_tokens = get_model_context_window_sync(
                    model=self._llm_config.model,
                    api_key=self._llm_config.api_key,
                    base_url=base_url,
                    fallback=8000,
                )
            
            config = ReActConfig(
                model=self._llm_config.model,
                api_key=self._llm_config.api_key,
                base_url=self._llm_config.base_url or "https://api.deepseek.com",
                system_prompt=self._get_system_prompt(),
                tools=tools,
                max_turns=30,
                # Memory: file-backed per-operator/per-terminal
                memory=Memory(MemoryConfig(
                    backend=InMemoryBackend(),  # replaced per-invocation
                    context=ContextConfig(max_tokens=max_context_tokens),
                    model=self._llm_config.model,
                )),
                task_plugin=task_plugin,
                agent_logger=self._agent_logger,
                exit_check=exit_check,
            )
            self._react = ReActLoop(config)
            self._logger.info(f"ReAct Agent ready: {self._llm_config.provider}/{self._llm_config.model}")

            if task_plugin is not None:
                api_port = get_env_int("API_PORT", 8000)
                lc_send = create_send_to_terminal_tool(
                    ssh_client._terminal_id,
                    api_base=f"http://localhost:{api_port}",
                )
                native_send = tool_from_langchain(lc_send)
                native_send.category = "task"
                self._react.add_tool(native_send)
                self._logger.info("Cross-terminal messaging tool registered: send_to_terminal")
        else:
            self._react = None
            self._logger.warning("No AI key configured, Agent degraded to rule-based mode")

    def _get_system_prompt(self) -> str:
        """Inject current terminal context and optional task-queue capability."""
        tid = getattr(self._ssh, "_terminal_id", "")
        host = getattr(self._ssh, "_host", "") or "?"
        user = getattr(self._ssh, "_username", "") or "?"
        context = (
            f"\n\n## Current Terminal\n"
            f"Your assigned terminal is **{tid}** ({user}@{host}). "
            f"User requests target this terminal by default. "
            f"Use list_terminals or get_terminal_info to inspect other terminals."
        )

        if self._task_plugin is not None:
            context += (
                "\n\n## Cross-Terminal Messaging\n"
                "Use send_to_terminal to send messages to other registered terminals.\n"
                "Use cases: collaborative troubleshooting, cross-machine file transfer coordination, service dependency checks.\n\n"
                "**Anti-loop rules when receiving cross-terminal messages:**\n"
                "- Messages starting with '[Message from terminal ...]' are from another terminal\n"
                "- **Only reply with send_to_terminal when**: the sender explicitly asks you for data, "
                "asks you to run a command and return results, or asks a concrete question that needs an answer\n"
                "- **Do NOT reply to**: greetings, acknowledgements, status notifications, "
                "or when the sender is just informing you of something without requesting a response — "
                "output the result directly to the user instead\n"
                "- If your message is a notification/greeting only, explicitly say '[no reply needed]'"
            )

        return SYSTEM_PROMPT + context

    # ══════════════════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════════════════

    def invoke_input(
        self,
        terminal_id: str,
        task_id: str,
        user_input: str,
        operator_id: str = "local",
        conversation_id: str | None = None,
    ) -> ReactAgentState:
        """
        Execute one user input.

        - operator_id: Operator identity (MAC address or "local")
        - conversation_id: Conversation ID; history preserved within the same conversation
        - Returns ReactAgentState: final_answer is the AI reply,
          tool_calls_made is the list of tool invocation records
        """
        if self._react is None:
            return self._fallback_chat(user_input)

        # If no conversation_id, use transient in-memory backend (not persisted)
        if conversation_id:
            conv_key = f"{operator_id}/{terminal_id}/{conversation_id}"
            self._react.memory._cfg.backend = JsonlBackend(
                os.path.join(DATA_DIR, "conversations")
            )
        else:
            conv_key = None
            self._react.memory._cfg.backend = InMemoryBackend()
            self._react.memory.clear()

        try:
            result = self._react.invoke(user_input, conversation_id=conv_key)

            # Log tool calls
            if result.tool_calls_made:
                tool_names = [tc.name for tc in result.tool_calls_made]
                self._logger.info(
                    f"Task complete: task_id={task_id}, "
                    f"tool_calls={tool_names}, reply_len={len(result.final_answer)}"
                )

            return result

        except Exception as e:
            self._logger.error(f"Agent inference failed: {e}")
            return ReactAgentState(
                final_answer=f"Agent error: {e}. Please retry or rephrase your request.",
                error=str(e),
            )

    def _fallback_chat(self, user_input: str) -> ReactAgentState:
        """Fallback when no LLM is available: execute user input as a raw command."""
        if not user_input.strip():
            return ReactAgentState(final_answer="Please enter a command or configure an AI key for natural-language interaction.")

        self._logger.info(f"Fallback execution: {user_input}")
        try:
            exit_code, stdout, stderr = self._ssh.execute(user_input)
            result = stdout or "(no output)"
            if stderr:
                result += f"\n[stderr] {stderr}"
            if exit_code != 0:
                result = f"(exit_code={exit_code})\n{result}"
            return ReactAgentState(final_answer=result)
        except Exception as e:
            return ReactAgentState(final_answer=f"Execution failed: {e}", error=str(e))
