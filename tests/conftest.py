"""Shared fixtures for all tests."""

import os
import json
import tempfile
from pathlib import Path
from dataclasses import dataclass

import pytest
import yaml


@pytest.fixture
def temp_dir():
    """Temporary directory that auto-cleans up."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def temp_yaml_file(temp_dir):
    """Create a temporary YAML config file, return its path."""
    def _create(data: dict) -> Path:
        p = temp_dir / "user_config.yaml"
        with open(p, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True)
        return p
    return _create


@pytest.fixture
def sample_ai_config():
    """Sample AI config dict for testing."""
    return {
        "user": {
            "ai": {
                "provider": "openai",
                "api_key": "sk-test1234",
                "model": "gpt-4o-mini",
                "base_url": "",
                "thinking": False,
            },
            "tavily": {
                "api_key": "tvly-test5678",
            },
        }
    }


@pytest.fixture
def sample_tools():
    """Sample Tool objects for testing."""
    from graph.react_schema import Tool

    return [
        Tool(
            name="read_file",
            description="Read a file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            func=lambda path: f"content of {path}",
            category="file",
        ),
        Tool(
            name="exec_command",
            description="Execute shell command",
            parameters={
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
            func=lambda cmd: f"output of {cmd}",
            category="shell",
        ),
        Tool(
            name="list_files",
            description="List directory contents",
            parameters={
                "type": "object",
                "properties": {"dir": {"type": "string"}},
            },
            func=lambda dir: "file1.txt\nfile2.txt",
            category="file",
        ),
    ]
