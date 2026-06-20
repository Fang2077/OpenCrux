"""Tests for config/__init__.py — configuration management."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml
from config import (
    get_ai_providers,
    get_ai_config,
    AIConfig,
)


class TestGetAIProviders:
    """get_ai_providers() returns the list of supported LLM providers."""

    def test_returns_list(self):
        providers = get_ai_providers()
        assert isinstance(providers, list)
        assert len(providers) == 4

    def test_contains_expected(self):
        providers = get_ai_providers()
        assert "openai" in providers
        assert "anthropic" in providers
        assert "local" in providers
        assert "custom" in providers


class TestAIConfigDataclass:
    """AIConfig dataclass from config/__init__.py."""

    def test_defaults(self):
        ai = AIConfig()
        assert ai.provider == "openai"
        assert ai.api_key == ""
        assert ai.model == "gpt-4o-mini"
        assert ai.thinking is False

    def test_custom(self):
        ai = AIConfig(
            provider="anthropic",
            api_key="sk-ant-test",
            model="claude-opus-4-7",
            thinking=True,
        )
        assert ai.provider == "anthropic"
        assert ai.model == "claude-opus-4-7"
        assert ai.thinking is True


class TestConfigEnvPriority:
    """Environment variables take priority over YAML config."""

    def test_env_api_key_used(self, monkeypatch, tmp_path):
        import config
        old_path = config._USER_CONFIG_PATH
        try:
            yaml_path = tmp_path / "user_config.yaml"
            config._USER_CONFIG_PATH = yaml_path

            # Write a yaml with a different key
            with open(yaml_path, "w") as f:
                yaml.safe_dump({"user": {"ai": {"api_key": "sk-from-yaml", "provider": "openai", "model": "gpt-4o"}}}, f)

            # Set env var — should win
            monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
            ai = config.get_ai_config()
            assert ai.api_key == "sk-from-env"
        finally:
            config._USER_CONFIG_PATH = old_path

    def test_env_model_used(self, monkeypatch, tmp_path):
        import config
        old_path = config._USER_CONFIG_PATH
        try:
            yaml_path = tmp_path / "user_config.yaml"
            config._USER_CONFIG_PATH = yaml_path

            with open(yaml_path, "w") as f:
                yaml.safe_dump({"user": {"ai": {"model": "gpt-4o", "provider": "openai", "api_key": "sk"}}}, f)

            monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini-from-env")
            ai = config.get_ai_config()
            assert ai.model == "gpt-4o-mini-from-env"
        finally:
            config._USER_CONFIG_PATH = old_path
