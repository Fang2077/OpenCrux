"""Tests for graph/agent_logger.py — thread-safe JSONL logger."""

import json
import tempfile
from pathlib import Path

import pytest
from graph.agent_logger import AgentLogger


class TestAgentLogger:
    """AgentLogger writes structured JSONL logs."""

    @pytest.fixture
    def logger(self, tmp_path):
        return AgentLogger("test-terminal", base_dir=str(tmp_path))

    def test_creates_log_file(self, logger):
        logger.dispatch_start(pool_size=5, conv_id="conv1")
        assert Path(logger.path()).exists()

    def test_dispatch_start_writes_jsonl(self, logger, tmp_path):
        logger.dispatch_start(pool_size=3, conv_id="abc")
        lines = Path(logger.path()).read_text().strip().split("\n")
        assert len(lines) >= 1
        entry = json.loads(lines[0])
        assert entry["type"] == "dispatch_start"
        assert entry["pool_size"] == 3
        assert entry["conv_id"] == "abc"

    def test_turn_events(self, logger, tmp_path):
        logger.dispatch_start(pool_size=1)
        logger.turn_start(turn=1, msg_count=5, est_tokens=2000)
        logger.llm_request(turn=1, msg_count=5, est_tokens=2000)
        logger.llm_response(turn=1, text="Hello!", tool_count=2, finish_reason="stop")

        lines = Path(logger.path()).read_text().strip().split("\n")
        events = [json.loads(l)["type"] for l in lines]
        assert "turn_start" in events
        assert "llm_request" in events
        assert "llm_response" in events

    def test_tool_call_and_result(self, logger, tmp_path):
        logger.dispatch_start(pool_size=1)
        logger.tool_call(name="search", args={"query": "test"}, call_id="c1", turn=1)
        logger.tool_result(name="search", result="found it", call_id="c1", elapsed=0.5, exit_code=0)

        text = Path(logger.path()).read_text()
        assert "search" in text
        assert "found it" in text

    def test_task_executed(self, logger, tmp_path):
        logger.dispatch_start(pool_size=1)
        logger.task_executed(task_id="t1", priority=3, remaining=2)

        lines = Path(logger.path()).read_text().strip().split("\n")
        task_entry = json.loads(lines[-1])
        assert task_entry["type"] == "task_executed"
        assert task_entry["task_id"] == "t1"
        assert task_entry["priority"] == 3

    def test_warn_and_error(self, logger, tmp_path):
        logger.dispatch_start(pool_size=1)
        logger.warn("low disk space", detail="/dev/sda1 95%")
        logger.error("connection lost", turn=3, exc_type="ConnectionError")

        text = Path(logger.path()).read_text()
        assert "low disk space" in text
        assert "connection lost" in text

    def test_dispatch_end(self, logger, tmp_path):
        logger.dispatch_start(pool_size=1)
        logger.dispatch_end(pool_size=1, turns=3, reply_len=150,
                           tool_calls=[{"name": "search", "result": "ok"}])

        lines = Path(logger.path()).read_text().strip().split("\n")
        end_entry = json.loads(lines[-1])
        assert end_entry["type"] == "dispatch_end"
        assert end_entry["turns"] == 3

    def test_conv_save(self, logger, tmp_path):
        logger.dispatch_start(pool_size=1)
        logger.conv_save(conv_id="saved_conv", msg_count=12)

        text = Path(logger.path()).read_text()
        assert "saved_conv" in text
        assert "12" in text

    def test_agent_idle(self, logger, tmp_path):
        logger.dispatch_start(pool_size=1)
        logger.agent_idle(reason="dispatch_done")

        lines = Path(logger.path()).read_text().strip().split("\n")
        idle_entry = json.loads(lines[-1])
        assert idle_entry["type"] == "agent_idle"

    def test_tail(self, logger):
        logger.dispatch_start(pool_size=2)
        logger.turn_start(turn=1, msg_count=1, est_tokens=100)
        logger.turn_start(turn=2, msg_count=2, est_tokens=200)

        recent = logger.tail(n=2)
        assert len(recent) == 2

    def test_all_entries_are_valid_json(self, logger):
        logger.dispatch_start(pool_size=1)
        logger.turn_start(turn=1, msg_count=1, est_tokens=100)
        logger.llm_response(turn=1, text="ok", tool_count=0)
        logger.dispatch_end(pool_size=1, turns=1, reply_len=2)

        for line in Path(logger.path()).read_text().strip().split("\n"):
            parsed = json.loads(line)
            assert "type" in parsed
            assert "ts" in parsed
