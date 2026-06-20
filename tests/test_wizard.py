"""Tests for the standalone config/wizard.py helpers."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

# Import the standalone wizard's internal helpers
from config.wizard import (
    AIConfig,
    _load_user_config,
    _save_user_config,
    _get_ai_config,
    _save_ai_config,
    _has_ai_key,
    _get_tavily_key,
    _save_tavily_key,
    _has_tavily_key,
    _mask_key,
    ensure_configured,
)


class TestMaskKey:
    """_mask_key() sanitizes keys for display."""

    def test_unset_key(self):
        assert _mask_key("") == "(未设置)"

    def test_short_key_masked_fully(self):
        assert _mask_key("abc") == "***"
        assert _mask_key("12345678") == "********"

    def test_normal_key_shows_first4_last4(self):
        result = _mask_key("sk-test1234567890ab")
        assert result == "sk-t****90ab"

    def test_key_with_exactly_9_chars(self):
        result = _mask_key("123456789")
        assert result == "1234****6789"


class TestUserConfigIO:
    """_load_user_config / _save_user_config round-trip."""

    def test_load_missing_file_returns_empty(self, tmp_path, monkeypatch):
        # We can't easily replace the module-level _CONFIG_PATH, so we test
        # by pointing to a nonexistent path in a sub-function pattern.
        # Instead, test file round-trip via save then load.
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            assert wiz._load_user_config() == {}
        finally:
            wiz._CONFIG_PATH = old_path

    def test_save_then_load(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            data = {"user": {"ai": {"provider": "openai"}}}
            wiz._save_user_config(data)
            loaded = wiz._load_user_config()
            assert loaded == data
        finally:
            wiz._CONFIG_PATH = old_path

    def test_save_ai_config_roundtrip(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp

            ai = AIConfig(
                provider="anthropic",
                api_key="sk-ant-test",
                model="claude-sonnet-4-6",
                base_url="https://api.anthropic.com",
            )
            wiz._save_ai_config(ai)
            loaded = wiz._get_ai_config()
            assert loaded.provider == "anthropic"
            assert loaded.api_key == "sk-ant-test"
            assert loaded.model == "claude-sonnet-4-6"
            assert loaded.base_url == "https://api.anthropic.com"
        finally:
            wiz._CONFIG_PATH = old_path

    def test_save_tavily_key_roundtrip(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp

            wiz._save_tavily_key("tvly-secret")
            assert wiz._get_tavily_key() == "tvly-secret"
        finally:
            wiz._CONFIG_PATH = old_path


class TestConfigChecks:
    """Boolean checks for key presence."""

    def test_has_ai_key_true(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            wiz._save_ai_config(AIConfig(api_key="sk-abc"))
            assert wiz._has_ai_key() is True
        finally:
            wiz._CONFIG_PATH = old_path

    def test_has_ai_key_false(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            assert wiz._has_ai_key() is False
        finally:
            wiz._CONFIG_PATH = old_path

    def test_has_tavily_key_true(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            wiz._save_tavily_key("tvly-123")
            assert wiz._has_tavily_key() is True
        finally:
            wiz._CONFIG_PATH = old_path

    def test_has_tavily_key_false(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            assert wiz._has_tavily_key() is False
        finally:
            wiz._CONFIG_PATH = old_path


class TestEnsureConfigured:
    """ensure_configured() is called by main.py at startup."""

    def test_returns_true_when_configured(self, tmp_path):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            wiz._save_ai_config(AIConfig(api_key="sk-abc"))
            assert wiz.ensure_configured() is True
        finally:
            wiz._CONFIG_PATH = old_path

    def test_returns_false_when_not_configured(self, tmp_path, capsys):
        import config.wizard as wiz
        old_path = wiz._CONFIG_PATH
        try:
            tmp = tmp_path / "user_config.yaml"
            wiz._CONFIG_PATH = tmp
            assert wiz.ensure_configured() is False
            captured = capsys.readouterr()
            assert "尚未配置 AI 服务商" in captured.out
        finally:
            wiz._CONFIG_PATH = old_path


class TestAIConfigDataclass:
    """The standalone AIConfig dataclass."""

    def test_defaults(self):
        ai = AIConfig()
        assert ai.provider == "openai"
        assert ai.api_key == ""
        assert ai.model == "gpt-4o-mini"
        assert ai.base_url == ""
        assert ai.thinking is False

    def test_custom_values(self):
        ai = AIConfig(
            provider="custom",
            api_key="sk-xxx",
            model="deepseek-v4-pro",
            base_url="https://api.deepseek.com",
            thinking=True,
        )
        assert ai.thinking is True
