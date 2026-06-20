"""
react_agent — Standalone ReAct Agent Engine

Zero-dependency core (beyond openai + pydantic). No LangChain, no LangGraph.
Modeled after OpenClaw's ReAct loop: while True → LLM decides → tools or respond.

Architecture:
  User Input → [System Prompt + History + Tools] → LLM
    ├─ text → stream to user, done
    └─ tool_calls → execute (parallel) → append results → loop back to LLM

Key design:
  - Streaming-first: async generator yields StreamEvent
  - Tool calls execute in parallel (like OpenClaw)
  - Max turns guard prevents infinite loops
  - Tool errors are fed back to LLM for self-correction
  - Provider-agnostic: any OpenAI-compatible API (DeepSeek, Groq, vLLM, etc.)
"""

from __future__ import annotations

import asyncio
import json
import time
import httpx
from dataclasses import dataclass, field
from typing import Callable, AsyncGenerator, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from graph.task_queue_plugin import TaskQueuePlugin
    from graph.agent_logger import AgentLogger

from openai import AsyncOpenAI

from graph.react_schema import Tool, ToolCall, StreamEvent, AgentState
from graph.react_memory import Memory

# ══════════════════════════════════════════════════════════════════════════════
# ReActLoop — the core engine
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ReActConfig:
    """Configuration for a ReActLoop instance."""
    model: str = "deepseek-chat"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com/v1"
    system_prompt: str = "You are a helpful AI assistant."
    tools: list[Tool] = field(default_factory=list)
    max_turns: int = 30
    temperature: float = 0.0
    max_tokens: int = 16384
    extra_headers: dict = field(default_factory=dict)
    # Optional memory for conversation persistence + context window management
    memory: Optional[Memory] = None
    # Optional task queue plugin for multi-task scheduling
    task_plugin: Optional["TaskQueuePlugin"] = None
    # Optional agent logger for debug tracing
    agent_logger: Optional["AgentLogger"] = None
    # Optional callable: if returns True, astream() breaks out at next turn boundary.
    # Used by the worker process to detect exit signals during long dispatch runs.
    exit_check: Optional[Callable[[], bool]] = None


class ReActLoop:
    """
    A standalone ReAct (Reasoning + Acting) agent loop.

    Usage — sync:
        agent = ReActLoop(config)
        state = agent.invoke("What's the weather?")
        print(state.final_answer)

    Usage — streaming:
        agent = ReActLoop(config)
        async for event in agent.astream("What's the weather?"):
            if event.type == "text_delta":
                print(event.content, end="")
            elif event.type == "tool_call":
                print(f"\\n🔧 {event.tool_name}({event.tool_args})")
            elif event.type == "tool_result":
                print(f"  → {event.content[:120]}")
    """

    def __init__(self, config: ReActConfig):
        self._cfg = config
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            default_headers=config.extra_headers or None,
            timeout=httpx.Timeout(600.0, connect=10.0),
        )
        self._tool_map: dict[str, Tool] = {}
        for t in config.tools:
            self._tool_map[t.name] = t
        self.memory = config.memory or Memory()

    # ── Tool Management ────────────────────────────────────────────────────

    def add_tool(self, tool: Tool) -> None:
        """Dynamically register a tool. Safe to call anytime (before or during run)."""
        self._tool_map[tool.name] = tool

    def remove_tool(self, name: str) -> bool:
        """Remove a tool by name. Returns True if it existed."""
        if name in self._tool_map:
            del self._tool_map[name]
            return True
        return False

    def list_tools(self) -> list[str]:
        """Return names of all registered tools."""
        return list(self._tool_map.keys())

    @property
    def tools(self) -> list[Tool]:
        """Return all registered Tool objects."""
        return list(self._tool_map.values())

    # ── Public API ──────────────────────────────────────────────────────────

    def invoke(
        self,
        user_input: str,
        history: list[dict] | None = None,
        conversation_id: str | None = None,
    ) -> AgentState:
        """
        Synchronous invocation. Blocks until the agent finishes.

        Args:
            user_input: The user's message.
            history: Optional extra messages to prepend (used alongside memory).
            conversation_id: If set, auto-loads past messages from memory and
                             auto-saves after completion.

        Safe to call from both sync and async contexts.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self._invoke_async(user_input, history, conversation_id)
            )
        else:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run,
                    self._invoke_async(user_input, history, conversation_id),
                ).result()

    async def ainvoke(
        self,
        user_input: str,
        history: list[dict] | None = None,
        conversation_id: str | None = None,
    ) -> AgentState:
        """Async version of invoke()."""
        return await self._invoke_async(user_input, history, conversation_id)

    async def astream(
        self,
        user_input: str,
        history: list[dict] | None = None,
        conversation_id: str | None = None,
        clear_memory: bool = True,
        thinking: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        """
        Async streaming invocation. Yields StreamEvent as the agent thinks,
        calls tools, and responds.

        Args:
            user_input: The user's message.
            history: Optional extra messages to use alongside memory.
            conversation_id: If set, auto-loads/saves to memory backend.
            clear_memory: If False, skip clearing memory on stateless invocation.
                          Used by dispatch loop to pre-load isolated context.

        Event types: thinking_delta, text_delta, text_done, tool_call, tool_result, error, done.
        """
        # ── Auto-load from memory ──
        if conversation_id and self.memory:
            self.memory.load(conversation_id)
        elif self.memory and not conversation_id and clear_memory:
            # Stateless invocation (e.g. internal dispatch): start fresh
            self.memory.clear()

        messages = self._build_messages(user_input, history, thinking=thinking)

        # Thinking mode: inject reasoning instruction before the user message
        if thinking:
            messages.insert(
                -1,
                {"role": "system", "content": "[思考模式] 在回答前先分析问题、列出已知信息、推理步骤，再执行操作。"}
            )

        tool_calls_made: list[ToolCall] = []
        turn_count = 0
        final_text = ""

        try:
            while turn_count < self._cfg.max_turns:
                turn_count += 1
                log = self._cfg.agent_logger

                # ── Check exit signal (worker process shutting down) ──
                if self._cfg.exit_check and self._cfg.exit_check():
                    final_text = "[系统] 终端正在注销，当前任务已中断。"
                    yield StreamEvent(type="text_delta", content=final_text)
                    yield StreamEvent(type="text_done", content=final_text)
                    messages.append({"role": "assistant", "content": final_text})
                    self.memory.write_through({"role": "assistant", "content": final_text})
                    self._auto_save(conversation_id)
                    if log:
                        log.agent_idle("exit_signaled")
                    yield StreamEvent(
                        type="done",
                        content=final_text,
                        turn_count=turn_count,
                        tool_calls_made=tool_calls_made,
                    )
                    return

                # ── Step 1: Build context & stream LLM (with retry) ──
                if self.memory and len(self.memory.messages) > 0:
                    llm_messages = self.memory.get_context(self._cfg.max_tokens)
                    has_sys = llm_messages and llm_messages[0].get("role") == "system"
                    if not has_sys and self._cfg.system_prompt:
                        llm_messages.insert(0, {"role": "system", "content": self._cfg.system_prompt})
                else:
                    llm_messages = list(messages)

                tools_param = (
                    [t.to_openai_schema() for t in self._tool_map.values()]
                    if self._tool_map else None
                )

                # Retry once if stream terminates without finish_reason + no tool calls
                text_content = ""
                raw_tool_calls: list[dict] = []
                finish_reason = ""
                for _retry in range(2):
                    if log and _retry > 0:
                        log.warn(f"turn_{turn_count}_retry",
                                 f"stream_interrupted finish_reason={finish_reason or 'none'}")
                        # Append partial text so LLM knows where it left off
                        if text_content:
                            llm_messages.append({"role": "assistant", "content": text_content})
                            llm_messages.append({
                                "role": "system",
                                "content": "[SYSTEM] Your previous response was truncated due to a network interruption. Continue from where you left off."
                            })

                    if log:
                        last_role = llm_messages[-1]["role"] if llm_messages else ""
                        log.llm_request(turn_count, len(llm_messages),
                                        sum(len(json.dumps(m, ensure_ascii=False)) // 3 for m in llm_messages),
                                        last_role)

                    # 检验 user_config.yaml 思考参数，同步上报云端服务商
                    try:
                        from config import get_thinking
                        yaml_thinking = get_thinking()
                    except Exception:
                        yaml_thinking = False
                    effective_thinking = thinking or yaml_thinking

                    extra = {
                        "thinking": {"type": "enabled" if effective_thinking else "disabled"}
                    }

                    stream = await self._client.chat.completions.create(
                        model=self._cfg.model,
                        messages=llm_messages,
                        temperature=self._cfg.temperature,
                        max_tokens=self._cfg.max_tokens,
                        tools=tools_param,
                        stream=True,
                        extra_body=extra,
                    )

                    text_parts: list[str] = []
                    thinking_parts: list[str] = []
                    tool_call_accum: dict[int, dict] = {}
                    finish_reason = ""

                    async for chunk in stream:
                        delta = chunk.choices[0].delta if chunk.choices else None
                        if chunk.choices and chunk.choices[0].finish_reason:
                            finish_reason = chunk.choices[0].finish_reason
                        if delta is None:
                            continue

                        # Model internal reasoning (DeepSeek R1, OpenAI o-series, etc.)
                        # The OpenAI SDK may store provider-specific fields in model_extra
                        # or make them accessible via getattr depending on the version.
                        reasoning = None
                        if getattr(delta, "reasoning_content", None):
                            reasoning = delta.reasoning_content
                        else:
                            me = getattr(delta, "model_extra", None)
                            if me and isinstance(me, dict) and me.get("reasoning_content"):
                                reasoning = me["reasoning_content"]
                        if reasoning:
                            thinking_parts.append(reasoning)
                            yield StreamEvent(
                                type="thinking_delta", content=reasoning
                            )

                        if delta.content:
                            text_parts.append(delta.content)
                            yield StreamEvent(
                                type="text_delta", content=delta.content
                            )

                        if delta.tool_calls:
                            for tc_delta in delta.tool_calls:
                                idx = tc_delta.index
                                if idx not in tool_call_accum:
                                    tool_call_accum[idx] = {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    }
                                acc = tool_call_accum[idx]
                                if tc_delta.id:
                                    acc["id"] = tc_delta.id
                                if tc_delta.function:
                                    if tc_delta.function.name:
                                        acc["function"]["name"] = tc_delta.function.name
                                    if tc_delta.function.arguments:
                                        acc["function"]["arguments"] += tc_delta.function.arguments

                    text_content = "".join(text_parts) if text_parts else ""
                    raw_tool_calls = (
                        list(tool_call_accum.values()) if tool_call_accum else []
                    )

                    # Success: got proper finish or tool calls
                    if finish_reason or raw_tool_calls:
                        break
                    # If no text either, that's an empty response — break and let
                    # the handler below surface an error (don't retry empty).
                    if not text_content:
                        break
                    # text_content non-empty but no finish_reason + no tools:
                    # stream likely interrupted → retry

                if log:
                    log.llm_response(turn_count, text_content, len(raw_tool_calls),
                                     finish_reason or None)

                if text_content:
                    final_text = text_content
                    yield StreamEvent(type="text_done", content=text_content)

                # ── Step 2: If no tool calls, we're done ──
                if not raw_tool_calls:
                    # Handle empty response (provider returned no content + no tools)
                    if not final_text:
                        if log:
                            log.warn(f"turn_{turn_count}_empty_response",
                                     f"finish_reason={finish_reason or 'none'}")
                        if finish_reason == "length":
                            final_text = (
                                "[系统] 模型因长度限制截断回复，请简化问题或开启新会话。"
                            )
                        else:
                            final_text = (
                                "[系统] 模型返回空响应，请重试。"
                            )
                        yield StreamEvent(type="text_delta", content=final_text)
                        yield StreamEvent(type="text_done", content=final_text)
                    # Record assistant's final response
                    assistant_final = {"role": "assistant", "content": final_text}
                    if thinking_parts:
                        assistant_final["thinking_content"] = "".join(thinking_parts)
                    messages.append(assistant_final)
                    self.memory.write_through(assistant_final)
                    self._auto_save(conversation_id)
                    if log:
                        log.agent_idle("text_response")
                    yield StreamEvent(
                        type="done",
                        content=final_text,
                        turn_count=turn_count,
                        tool_calls_made=tool_calls_made,
                    )
                    return

                # ── Step 3: Parse, announce, and execute tools ──
                tool_calls = self._parse_tool_calls(raw_tool_calls)

                for tc in tool_calls:
                    yield StreamEvent(
                        type="tool_call",
                        tool_name=tc.name,
                        tool_args=tc.args,
                        tool_call_id=tc.id,
                    )
                    if log:
                        log.tool_call(tc.name, tc.args, tc.id, turn_count)

                # Append assistant message with tool_calls
                assistant_msg = {
                    "role": "assistant",
                    "content": text_content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(
                                    tc.args, ensure_ascii=False
                                ),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                if thinking_parts:
                    assistant_msg["thinking_content"] = "".join(thinking_parts)
                messages.append(assistant_msg)
                self.memory.write_through(assistant_msg)

                # Execute in parallel
                t0 = time.time()
                results = await self._execute_parallel(tool_calls)

                # Announce results and append tool messages
                for tc in tool_calls:
                    result_text = results[tc.id]
                    tool_calls_made.append(tc)
                    yield StreamEvent(
                        type="tool_result",
                        content=result_text,
                        tool_name=tc.name,
                        tool_call_id=tc.id,
                    )
                    if log:
                        log.tool_result(tc.name, result_text, tc.id,
                                        elapsed=time.time() - t0)
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_text,
                    }
                    messages.append(tool_msg)
                    self.memory.write_through(tool_msg)

                # Loop back to LLM with tool results

            # Max turns exceeded
            if log:
                log.error(f"max_turns ({self._cfg.max_turns}) exceeded", turn_count)
            if final_text:
                max_turns_msg = {"role": "assistant", "content": final_text}
                if thinking_parts:
                    max_turns_msg["thinking_content"] = "".join(thinking_parts)
                messages.append(max_turns_msg)
                self.memory.write_through(max_turns_msg)
            self._auto_save(conversation_id)
            yield StreamEvent(
                type="done",
                content=final_text,
                turn_count=turn_count,
                tool_calls_made=tool_calls_made,
            )

        except Exception as e:
            if log:
                log.error(str(e), turn_count, type(e).__name__)
            self._auto_save(conversation_id)
            yield StreamEvent(type="error", content=str(e))
            yield StreamEvent(
                type="done",
                content=final_text,
                turn_count=turn_count,
                tool_calls_made=tool_calls_made,
            )

    # ── Internal ────────────────────────────────────────────────────────────

    def _auto_save(self, conversation_id: str | None) -> None:
        """Persist memory if a conversation_id is set."""
        if conversation_id and self.memory:
            try:
                self.memory.save(conversation_id)
                if self._cfg.agent_logger:
                    self._cfg.agent_logger.conv_save(conversation_id, len(self.memory.messages))
            except Exception:
                pass  # persistence failure shouldn't break the agent

    async def _invoke_async(
        self,
        user_input: str,
        history: list[dict] | None = None,
        conversation_id: str | None = None,
    ) -> AgentState:
        """Internal async invoke: collects streaming events into a final state."""
        final_content = ""
        final_turns = 0
        final_tool_calls: list[ToolCall] = []
        error = ""

        async for event in self.astream(user_input, history, conversation_id):
            if event.type == "done":
                final_content = event.content
                final_turns = event.turn_count
                final_tool_calls = event.tool_calls_made or []
            elif event.type == "error":
                error = event.content

        return AgentState(
            messages=[],
            final_answer=final_content,
            tool_calls_made=final_tool_calls,
            turn_count=final_turns,
            error=error or ("No completion event" if not final_content else ""),
        )

    def _build_messages(
        self, user_input: str, history: list[dict] | None, thinking: bool = False
    ) -> list[dict]:
        """
        Build the initial message list for the ReAct loop.

        If memory is loaded, includes all memory messages so the working
        list and persistent store stay in sync. Otherwise builds from scratch.
        """
        user_msg = {"role": "user", "content": user_input, "thinking": thinking}

        if self.memory and self.memory.messages:
            # Include loaded memory messages so working list = persisted state
            messages = list(self.memory.messages)
            messages.append(user_msg)
            self.memory.write_through(user_msg)
            # Ensure system prompt is first
            if messages and messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": self._cfg.system_prompt})
        else:
            # Fresh start: build from scratch
            messages = [{"role": "system", "content": self._cfg.system_prompt}]
            if history:
                messages.extend(history)
                if self.memory:
                    for h in history:
                        self.memory.write_through(h)
            messages.append(user_msg)
            if self.memory:
                self.memory.write_through(user_msg)

        return messages

    def _parse_tool_calls(self, raw_tool_calls: list[dict]) -> list[ToolCall]:
        """
        Parse raw OpenAI-format tool calls into ToolCall objects.
        Validates JSON arguments and tool existence.
        """
        parsed: list[ToolCall] = []
        for raw in raw_tool_calls:
            name = raw.get("function", {}).get("name", "")
            args_str = raw.get("function", {}).get("arguments", "{}")
            call_id = raw.get("id", "")

            # Validate tool exists
            if name not in self._tool_map:
                parsed.append(ToolCall(
                    id=call_id, name=name,
                    args={}, result="",
                    error=f"Unknown tool: {name}",
                ))
                continue

            # Parse args JSON
            try:
                args = json.loads(args_str) if args_str else {}
            except json.JSONDecodeError as e:
                parsed.append(ToolCall(
                    id=call_id, name=name,
                    args={}, result="",
                    error=f"Invalid JSON args: {e}",
                ))
                continue

            parsed.append(ToolCall(id=call_id, name=name, args=args))

        return parsed

    async def _execute_parallel(self, tool_calls: list[ToolCall]) -> dict[str, str]:
        """
        Execute all tool calls in parallel (OpenClaw-style).
        Returns {tool_call_id: result_string}.
        """

        async def _execute_one(tc: ToolCall) -> tuple[str, str]:
            tool = self._tool_map.get(tc.name)
            if tool is None:
                return tc.id, f"[ERROR] Tool '{tc.name}' not found"

            try:
                if asyncio.iscoroutinefunction(tool.func):
                    result = await tool.func(**tc.args)
                else:
                    # Run sync functions in a thread to avoid blocking
                    result = await asyncio.to_thread(tool.func, **tc.args)
                return tc.id, str(result)
            except TypeError as e:
                return tc.id, f"[ERROR] Wrong arguments for tool '{tc.name}': {e}. Expected: {tool.parameters}"
            except Exception as e:
                return tc.id, f"[ERROR] Tool '{tc.name}' failed: {e}"

        tasks = [_execute_one(tc) for tc in tool_calls if not tc.error]
        results = dict(await asyncio.gather(*tasks))

        # Add error results for tools that failed at parse stage
        for tc in tool_calls:
            if tc.error:
                results[tc.id] = f"[ERROR] {tc.error}"
                tc.result = results[tc.id]
            else:
                tc.result = results.get(tc.id, "[ERROR] Execution skipped")

        return results
