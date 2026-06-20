"""
schema.py — Data types for the ReAct agent.

All types are plain dataclasses. No LangChain, no LangGraph dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


# ══════════════════════════════════════════════════════════════════════════════
# Tool — user-defined tool definition
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Tool:
    """
    Define a tool the agent can call.

    Args:
        name: Unique tool name (e.g. "get_weather", "ssh_execute").
        description: Natural language description — the LLM uses this to decide
                     when and how to call the tool. Be specific about what it does,
                     when to use it, and what each parameter means.
        parameters: JSON Schema dict for the tool's arguments.
                    Example:
                        {
                            "type": "object",
                            "properties": {
                                "city": {
                                    "type": "string",
                                    "description": "City name"
                                }
                            },
                            "required": ["city"]
                        }
        func: The actual callable. Can be sync or async. Receives keyword
              arguments matching the parameter names. Must return a string.
        category: Optional tag for grouping (e.g. "hub", "bridge").
    """
    name: str
    description: str
    parameters: dict
    func: Callable[..., str]
    category: str = "general"

    def to_openai_schema(self) -> dict:
        """Convert to OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

# ══════════════════════════════════════════════════════════════════════════════
# ToolCall — records a single tool invocation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ToolCall:
    """Represents one tool invocation (request + result)."""
    id: str
    name: str
    args: dict = field(default_factory=dict)
    result: str = ""
    error: str = ""


# ══════════════════════════════════════════════════════════════════════════════
# StreamEvent — emitted during astream()
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class StreamEvent:
    """
    Events emitted during streaming agent execution.

    Event types:
        thinking_delta — A piece of the model's internal reasoning (DeepSeek/OpenAI
                        o-series). Displayed in a collapsible panel.
        text_delta    — A piece of LLM-generated text (for real-time display).
                        Multiple text_delta events may precede text_done.
        text_done     — The full text content from the current LLM turn.
        tool_call     — The agent is about to execute a tool.
                        event.tool_name and event.tool_args are populated.
        tool_result   — A tool has returned a result.
                        event.content holds the result string.
        error         — Something went wrong. event.content has the error message.
        done          — Agent finished. event.content is the final answer.
                        event.turn_count and event.tool_calls_made contain stats.
    """
    type: str  # thinking_delta | text_delta | text_done | tool_call | tool_result | error | done
    content: str = ""
    tool_name: str = ""
    tool_args: dict = field(default_factory=dict)
    tool_call_id: str = ""
    turn_count: int = 0
    tool_calls_made: list[ToolCall] = field(default_factory=list)


# ══════════════════════════════════════════════════════════════════════════════
# AgentState — final result container
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AgentState:
    """The final state after an agent invocation completes."""
    messages: list[dict] = field(default_factory=list)
    final_answer: str = ""
    tool_calls_made: list[ToolCall] = field(default_factory=list)
    turn_count: int = 0
    error: str = ""


# ══════════════════════════════════════════════════════════════════════════════
# Tool utilities
# ══════════════════════════════════════════════════════════════════════════════

def tool_from_langchain(lc_tool) -> Tool:
    """
    Convert a LangChain StructuredTool to our Tool format.

    The langchain import is inline / the caller passes the object in, so no
    hard dependency on LangChain. Only triggers if you actually use it.

    Usage:
        from langchain_core.tools import StructuredTool
        my_tool = tool_from_langchain(some_langchain_tool)
    """
    name = lc_tool.name
    description = lc_tool.description or ""

    # Extract JSON Schema from the tool's Pydantic args_schema
    if lc_tool.args_schema is not None:
        from pydantic import BaseModel
        try:
            parameters = lc_tool.args_schema.model_json_schema()
        except Exception:
            parameters = {"type": "object", "properties": {}}
    else:
        parameters = {"type": "object", "properties": {}}

    func = lc_tool.func
    if func is None:
        # Some LangChain tools use .invoke instead
        def _invoke_wrapper(**kwargs):
            return str(lc_tool.invoke(kwargs))
        func = _invoke_wrapper

    def _wrapper(**kwargs):
        result = func(**kwargs)
        return str(result)

    return Tool(
        name=name,
        description=description,
        parameters=parameters,
        func=_wrapper,
    )


def merge_tools(*tool_lists: list[Tool]) -> list[Tool]:
    """
    Merge multiple tool lists, deduplicating by name.
    Later lists take precedence on name conflict.

    Useful for composing tools from different sources:
        tools = merge_tools(core_tools, ssh_tools, custom_tools)
    """
    merged: dict[str, Tool] = {}
    for tool_list in tool_lists:
        for t in tool_list:
            merged[t.name] = t
    return list(merged.values())
