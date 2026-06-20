"""Tests for graph/react_memory.py — Memory, ContextWindow, and storage backends."""

import json
import tempfile
from pathlib import Path

import pytest
from graph.react_memory import (
    Memory,
    MemoryConfig,
    ContextConfig,
    ContextWindow,
    InMemoryBackend,
    JsonlBackend,
    FileBackend,
)

# repair_messages is a @staticmethod on Memory
repair_messages = Memory.repair_messages


# ═══════════════════════════════════════════════════════════════════════
# InMemoryBackend
# ═══════════════════════════════════════════════════════════════════════

class TestInMemoryBackend:
    def test_save_and_load(self):
        backend = InMemoryBackend()
        backend.save("conv1", [{"role": "user", "content": "hi"}])
        assert backend.load("conv1") == [{"role": "user", "content": "hi"}]

    def test_load_missing_returns_none(self):
        backend = InMemoryBackend()
        assert backend.load("nonexistent") is None

    def test_delete(self):
        backend = InMemoryBackend()
        backend.save("conv1", [{"role": "user", "content": "hi"}])
        assert backend.delete("conv1") is True
        assert backend.load("conv1") is None

    def test_delete_missing(self):
        backend = InMemoryBackend()
        assert backend.delete("ghost") is False

    def test_list_keys(self):
        backend = InMemoryBackend()
        backend.save("a/1", [])
        backend.save("a/2", [])
        backend.save("b/1", [])
        assert sorted(backend.list_keys()) == ["a/1", "a/2", "b/1"]

    def test_list_keys_with_prefix(self):
        backend = InMemoryBackend()
        backend.save("user_a/conv1", [])
        backend.save("user_a/conv2", [])
        backend.save("user_b/conv1", [])
        assert sorted(backend.list_keys("user_a/")) == ["user_a/conv1", "user_a/conv2"]


# ═══════════════════════════════════════════════════════════════════════
# JsonlBackend
# ═══════════════════════════════════════════════════════════════════════

class TestJsonlBackend:
    def test_save_and_load(self, tmp_path):
        backend = JsonlBackend(root_dir=str(tmp_path))
        msgs = [{"role": "user", "content": "hello"}]
        backend.save("test_conv", msgs)
        loaded = backend.load("test_conv")
        assert loaded == msgs

    def test_load_missing(self, tmp_path):
        backend = JsonlBackend(root_dir=str(tmp_path))
        assert backend.load("nonexistent") is None

    def test_delete(self, tmp_path):
        backend = JsonlBackend(root_dir=str(tmp_path))
        backend.save("conv", [{"role": "user", "content": "x"}])
        assert backend.delete("conv") is True
        assert backend.load("conv") is None

    def test_append(self, tmp_path):
        backend = JsonlBackend(root_dir=str(tmp_path))
        backend.append("conv", {"role": "user", "content": "first"})
        backend.append("conv", {"role": "assistant", "content": "second"})
        loaded = backend.load("conv")
        assert len(loaded) == 2
        assert loaded[0]["content"] == "first"
        assert loaded[1]["content"] == "second"

    def test_list_keys(self, tmp_path):
        backend = JsonlBackend(root_dir=str(tmp_path))
        backend.save("user_a/1", [])
        backend.save("user_a/2", [])
        backend.save("user_b/1", [])
        keys = backend.list_keys()
        assert len(keys) == 3
        assert "user_a/1" in keys

    def test_list_keys_prefix(self, tmp_path):
        backend = JsonlBackend(root_dir=str(tmp_path))
        backend.save("user_a/1", [])
        backend.save("user_b/1", [])
        keys = backend.list_keys("user_a")
        assert len(keys) == 1
        assert keys[0] == "user_a/1"

    def test_custom_root_dir(self, tmp_path):
        custom = tmp_path / "custom_logs"
        backend = JsonlBackend(root_dir=str(custom))
        backend.save("c", [{"role": "user", "content": "x"}])
        assert (custom / "c.jsonl").exists()


# ═══════════════════════════════════════════════════════════════════════
# FileBackend
# ═══════════════════════════════════════════════════════════════════════

class TestFileBackend:
    def test_save_and_load(self, tmp_path):
        backend = FileBackend(root_dir=str(tmp_path))
        msgs = [{"role": "user", "content": "hello"}]
        backend.save("conv", msgs)
        loaded = backend.load("conv")
        assert loaded == msgs

    def test_load_missing(self, tmp_path):
        backend = FileBackend(root_dir=str(tmp_path))
        assert backend.load("ghost") is None

    def test_delete(self, tmp_path):
        backend = FileBackend(root_dir=str(tmp_path))
        backend.save("conv", [{"role": "user", "content": "x"}])
        assert backend.delete("conv") is True
        assert backend.load("conv") is None

    def test_list_keys(self, tmp_path):
        backend = FileBackend(root_dir=str(tmp_path))
        backend.save("a", [])
        backend.save("b", [])
        assert sorted(backend.list_keys()) == ["a", "b"]


# ═══════════════════════════════════════════════════════════════════════
# ContextWindow.trim
# ═══════════════════════════════════════════════════════════════════════

class TestContextWindowTrim:
    """ContextWindow.trim() preserves tool_call/tool_result pairs."""

    def make_window(self, max_tokens=8000):
        return ContextWindow(ContextConfig(max_tokens=max_tokens, keep_recent=2))

    def test_empty_messages(self):
        cw = self.make_window()
        assert cw.trim([]) == []

    def test_single_user_message_preserved(self):
        cw = self.make_window()
        msgs = [{"role": "user", "content": "hi"}]
        # Should be kept since it fits
        trimmed = cw.trim(msgs)
        assert len(trimmed) >= 1

    def test_keeps_recent_messages(self):
        cw = self.make_window(max_tokens=10)  # very small window
        msgs = [
            {"role": "user", "content": "AAAA" * 100},  # huge, will be trimmed
            {"role": "assistant", "content": "ok"},
        ]
        trimmed = cw.trim(msgs)
        # The last message should be kept (keep_recent=2)
        assert any(m["content"] == "ok" for m in trimmed)

    def test_generates_summary_when_truncating(self):
        cw = self.make_window(max_tokens=5)
        msgs = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "X" * 500},
            {"role": "assistant", "content": "Y" * 500},
            {"role": "user", "content": "latest question"},
        ]
        trimmed = cw.trim(msgs)
        # After trimming huge messages with tiny window, some messages removed
        assert len(trimmed) < len(msgs)

    def test_preserves_tool_call_pairs(self):
        """When trimming, tool_calls and their matching tool results stay together."""
        cw = self.make_window(max_tokens=20000)
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "run command"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "function": {"name": "exec", "arguments": '{"cmd":"ls"}'}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "file1.txt"},
            {"role": "user", "content": "thanks"},
        ]
        trimmed = cw.trim(msgs)
        # If the tool_call was kept, the tool result should be too
        has_tool_call = any(m.get("tool_calls") for m in trimmed if m["role"] == "assistant")
        has_tool_result = any(m["role"] == "tool" for m in trimmed)
        assert has_tool_call == has_tool_result  # both present or both absent, but never one alone


# ═══════════════════════════════════════════════════════════════════════
# Memory.repair_messages (static)
# ═══════════════════════════════════════════════════════════════════════

class TestRepairMessages:
    """repair_messages() fixes orphaned tool_calls."""

    def test_no_tool_calls_unchanged(self):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        result = repair_messages(msgs)
        assert result == msgs

    def test_paired_tool_calls_unchanged(self):
        msgs = [
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "result"},
        ]
        result = repair_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "assistant"
        assert result[1]["role"] == "tool"

    def test_orphaned_tool_call_removed(self):
        """Tool call with no matching tool result should be removed."""
        msgs = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "orphan_1", "function": {"name": "search", "arguments": "{}"}}],
            },
        ]
        result = repair_messages(msgs)
        # The orphan should be dropped
        if result:
            # Either removed entirely, or stripped of orphaned tool_calls
            for m in result:
                if m["role"] == "assistant":
                    tc = m.get("tool_calls", [])
                    orphan_ids = {tc["id"] for tc in tc}
                    assert "orphan_1" not in orphan_ids

    def test_mixed_orphaned_and_paired(self):
        msgs = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "paired", "function": {"name": "search", "arguments": "{}"}},
                    {"id": "orphan", "function": {"name": "exec", "arguments": '{"cmd":"ls"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "paired", "content": "found"},
        ]
        result = repair_messages(msgs)
        # The orphan should be stripped
        for m in result:
            if m["role"] == "assistant" and m.get("tool_calls"):
                ids = {tc["id"] for tc in m["tool_calls"]}
                assert "paired" in ids
                assert "orphan" not in ids

    def test_orphaned_tool_result_passes_through(self):
        """A tool result without a matching tool_call passes through unchanged."""
        msgs = [
            {"role": "tool", "tool_call_id": "ghost", "content": "nobody asked for this"},
        ]
        result = repair_messages(msgs)
        # repair_messages only strips orphaned assistant tool_calls,
        # standalone tool results are passed through as-is
        assert len(result) == 1
        assert result[0]["tool_call_id"] == "ghost"


# ═══════════════════════════════════════════════════════════════════════
# Memory facade
# ═══════════════════════════════════════════════════════════════════════

class TestMemoryFacade:
    """Memory is the main user-facing class combining backend + context."""

    def make_memory(self):
        return Memory(MemoryConfig(backend=InMemoryBackend()))

    def test_add_and_get_history(self):
        mem = self.make_memory()
        mem.add_user("hello")
        mem.add_assistant("hi there")
        history = mem.get_full_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "hello"
        assert history[1]["role"] == "assistant"
        assert history[1]["content"] == "hi there"

    def test_clear(self):
        mem = self.make_memory()
        mem.add_user("hello")
        mem.clear()
        assert mem.get_full_history() == []

    def test_token_usage(self):
        mem = self.make_memory()
        mem.add_user("hello world")
        usage = mem.get_token_usage()
        assert "current_tokens" in usage
        assert "max_tokens" in usage
        assert usage["current_tokens"] > 0

    def test_to_openai_messages(self):
        mem = self.make_memory()
        mem.add_user("question")
        mem.add_assistant("answer")
        msgs = mem.to_openai_messages(system_prompt="You are helpful.")
        assert msgs[0] == {"role": "system", "content": "You are helpful."}
        assert msgs[1]["role"] == "user"
        assert msgs[2]["role"] == "assistant"

    def test_save_and_load(self):
        backend = InMemoryBackend()
        mem = Memory(MemoryConfig(backend=backend))
        mem.add_user("persist me")
        mem.save("test_conv")
        # New memory instance loads the same data from same backend
        mem2 = Memory(MemoryConfig(backend=backend))
        assert mem2.load("test_conv") is True
        history = mem2.get_full_history()
        assert len(history) == 1
        assert history[0]["content"] == "persist me"

    def test_delete_conversation(self):
        mem = self.make_memory()
        mem.add_user("data")
        mem.save("conv")
        assert mem.delete("conv") is True
        assert mem.load("conv") is False

    def test_list_conversations(self):
        mem = self.make_memory()
        mem.add_user("a")
        mem.save("a/1")
        mem.clear()
        mem.add_user("b")
        mem.save("b/1")
        keys = mem.list_conversations()
        assert len(keys) == 2

    def test_checkpoint_restore(self):
        mem = self.make_memory()
        mem.add_user("first")
        mem.save_checkpoint()
        mem.add_assistant("reply")
        assert mem.restore_checkpoint() is True
        history = mem.get_full_history()
        assert len(history) == 1
        assert history[0]["content"] == "first"

    def test_has_checkpoint(self):
        mem = self.make_memory()
        assert mem.has_checkpoint() is False
        mem.save_checkpoint()
        assert mem.has_checkpoint() is True

    def test_to_dict_and_bool(self):
        mem = self.make_memory()
        # __bool__ always returns True (design choice)
        assert bool(mem) is True
        mem.add_user("x")
        assert bool(mem) is True
        d = mem.to_dict()
        assert len(d["messages"]) == 1

    def test_add_tool_result(self):
        mem = self.make_memory()
        mem.add_assistant(tool_calls=[{"id": "tc1", "function": {"name": "search", "arguments": "{}"}}])
        mem.add_tool_result("tc1", "search", "results here")
        history = mem.get_full_history()
        tools = [m for m in history if m["role"] == "tool"]
        assert len(tools) == 1
        assert tools[0]["tool_call_id"] == "tc1"
        assert tools[0]["content"] == "results here"

    def test_add_system(self):
        mem = self.make_memory()
        mem.add_system("System instruction")
        history = mem.get_full_history()
        assert history[0]["role"] == "system"
        assert history[0]["content"] == "System instruction"
