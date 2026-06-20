"""Tests for graph/react_schema.py — pure data structures and utilities."""

import pytest
from graph.react_schema import Tool, ToolCall, StreamEvent, AgentState, merge_tools, tool_from_langchain


class TestToolToOpenAISchema:
    """Tool.to_openai_schema() converts internal Tool to OpenAI function-calling dict."""

    def test_basic_conversion(self):
        tool = Tool(
            name="search",
            description="Search the web",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
            func=lambda query: f"results for {query}",
            category="web",
        )
        schema = tool.to_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "search"
        assert "Search the web" in schema["function"]["description"]
        assert "query" in str(schema["function"]["parameters"])

    def test_default_category(self):
        tool = Tool(name="x", description="d", parameters={}, func=lambda: None)
        assert tool.category == "general"

    def test_parameters_preserved_exactly(self):
        params = {
            "type": "object",
            "properties": {
                "host": {"type": "string", "description": "Target host"},
                "port": {"type": "integer", "default": 22},
            },
            "required": ["host"],
        }
        tool = Tool(name="connect", description="Connect via SSH", parameters=params, func=lambda h, p=22: None)
        schema = tool.to_openai_schema()
        assert schema["function"]["parameters"] == params

    def test_empty_parameters(self):
        tool = Tool(name="ping", description="Check connectivity", parameters={}, func=lambda: "pong")
        schema = tool.to_openai_schema()
        assert schema["function"]["parameters"] == {}


class TestMergeTools:
    """merge_tools() deduplicates tool lists by name."""

    def test_merges_disjoint_lists(self):
        t1 = Tool(name="a", description="A", parameters={}, func=lambda: None)
        t2 = Tool(name="b", description="B", parameters={}, func=lambda: None)
        merged = merge_tools([t1], [t2])
        assert len(merged) == 2
        assert {t.name for t in merged} == {"a", "b"}

    def test_dedup_later_overrides(self):
        t1 = Tool(name="x", description="First", parameters={}, func=lambda: "first")
        t2 = Tool(name="x", description="Second", parameters={}, func=lambda: "second")
        merged = merge_tools([t1], [t2])
        assert len(merged) == 1
        # Later lists take precedence
        assert merged[0].description == "Second"

    def test_dedup_within_same_list_last_wins(self):
        t1 = Tool(name="dup", description="A", parameters={}, func=lambda: None)
        t2 = Tool(name="dup", description="B", parameters={}, func=lambda: None)
        merged = merge_tools([t1, t2])
        assert len(merged) == 1
        assert merged[0].description == "B"

    def test_three_way_merge(self):
        t_a = Tool(name="a", description="A", parameters={}, func=lambda: None)
        t_b = Tool(name="b", description="B", parameters={}, func=lambda: None)
        t_c = Tool(name="c", description="C", parameters={}, func=lambda: None)
        t_a2 = Tool(name="a", description="A2", parameters={}, func=lambda: None)
        merged = merge_tools([t_a, t_b], [t_c], [t_a2])
        assert len(merged) == 3
        assert {t.name for t in merged} == {"a", "b", "c"}

    def test_empty_input(self):
        assert merge_tools() == []
        assert merge_tools([]) == []
        assert merge_tools([], [], []) == []


class TestToolCall:
    """ToolCall dataclass defaults and fields."""

    def test_defaults(self):
        tc = ToolCall(id="call_1", name="test", args={"x": 1})
        assert tc.result == ""
        assert tc.error == ""
        assert tc.args == {"x": 1}

    def test_with_result(self):
        tc = ToolCall(id="call_2", name="exec", result="success")
        assert tc.result == "success"

    def test_with_error(self):
        tc = ToolCall(id="call_3", name="exec", error="Connection refused")
        assert tc.result == ""
        assert tc.error == "Connection refused"


class TestStreamEvent:
    """StreamEvent dataclass defaults."""

    def test_defaults(self):
        ev = StreamEvent(type="text", content="hello")
        assert ev.tool_name == ""
        assert ev.tool_args == {}
        assert ev.tool_call_id == ""
        assert ev.turn_count == 0
        assert ev.tool_calls_made == []

    def test_tool_event(self):
        tc = ToolCall(id="c1", name="search", result="found")
        ev = StreamEvent(
            type="tool_result",
            tool_name="search",
            tool_call_id="c1",
            turn_count=3,
            tool_calls_made=[tc],
        )
        assert ev.tool_name == "search"
        assert ev.tool_call_id == "c1"
        assert ev.turn_count == 3
        assert len(ev.tool_calls_made) == 1


class TestAgentState:
    """AgentState dataclass defaults."""

    def test_defaults(self):
        state = AgentState()
        assert state.messages == []
        assert state.final_answer == ""
        assert state.tool_calls_made == []
        assert state.turn_count == 0
        assert state.error == ""

    def test_populated(self):
        state = AgentState(
            messages=[{"role": "user", "content": "hi"}],
            final_answer="Hello!",
            tool_calls_made=[ToolCall(id="1", name="search", result="ok")],
            turn_count=5,
        )
        assert len(state.messages) == 1
        assert state.final_answer == "Hello!"
        assert state.turn_count == 5
