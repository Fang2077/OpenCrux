"""Tests for utils.py — pure utility functions."""

import os
import pytest
from utils import get_env, get_env_int, resolve_identity


class TestGetEnv:
    """get_env() reads environment variables with fallback."""

    def test_returns_value_when_set(self, monkeypatch):
        monkeypatch.setenv("TEST_FOO", "bar")
        assert get_env("TEST_FOO") == "bar"

    def test_returns_default_when_missing(self, monkeypatch):
        monkeypatch.delenv("TEST_MISSING", raising=False)
        assert get_env("TEST_MISSING", "fallback") == "fallback"

    def test_returns_none_default(self, monkeypatch):
        monkeypatch.delenv("TEST_MISSING", raising=False)
        assert get_env("TEST_MISSING") is None

    def test_empty_string_counts_as_set(self, monkeypatch):
        monkeypatch.setenv("TEST_EMPTY", "")
        assert get_env("TEST_EMPTY", "default") == ""


class TestGetEnvInt:
    """get_env_int() parses integer environment variables."""

    def test_parses_valid_int(self, monkeypatch):
        monkeypatch.setenv("TEST_PORT", "8080")
        assert get_env_int("TEST_PORT") == 8080

    def test_returns_default_when_missing(self, monkeypatch):
        monkeypatch.delenv("TEST_MISSING", raising=False)
        assert get_env_int("TEST_MISSING", 3000) == 3000

    def test_returns_default_on_garbage(self, monkeypatch):
        monkeypatch.setenv("TEST_BAD", "not-a-number")
        assert get_env_int("TEST_BAD", 42) == 42

    def test_default_zero(self, monkeypatch):
        monkeypatch.delenv("TEST_MISSING", raising=False)
        assert get_env_int("TEST_MISSING") == 0

    def test_negative_value(self, monkeypatch):
        monkeypatch.setenv("TEST_NEG", "-5")
        assert get_env_int("TEST_NEG") == -5


class TestResolveIdentity:
    """resolve_identity() identifies a connecting client."""

    def test_loopback_returns_local(self):
        result = resolve_identity("127.0.0.1")
        assert result["operator_id"] == "local"
        assert result["method"] == "loopback"

    def test_loopback_v6(self):
        result = resolve_identity("::1")
        assert result["operator_id"] == "local"

    def test_localhost(self):
        result = resolve_identity("localhost")
        assert result["operator_id"] == "local"

    def test_remote_ip_fallback(self):
        result = resolve_identity("192.168.1.50", "CLI/1.0")
        # Falls back to IP-based identity when ARP lookup fails
        assert "operator_id" in result
        assert "display_name" in result
        assert "method" in result
