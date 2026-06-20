"""
memory.py — Conversation memory with context window management.

Three concerns:
  1. Message storage — append, iterate, clear
  2. Persistence — save/load to disk (pluggable backend)
  3. Context window — trim/compress for LLM token limits

Design:
  - Full history always saved to disk
  - Before each LLM call, get_context(max_tokens) returns a trimmed slice
  - Trimming: system prompt always kept; messages taken newest-first;
    if still over budget, oldest messages compressed into a summary

No external dependencies beyond stdlib + tiktoken (optional, for accurate counting).
"""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Callable

from utils import DATA_DIR


# ══════════════════════════════════════════════════════════════════════════════
# Token counting — tiktoken if available, else conservative estimate
# ══════════════════════════════════════════════════════════════════════════════

def _build_token_counter(model: str) -> Callable[[str], int]:
    """Return a token-counting function for the given model."""
    try:
        import tiktoken
        # Map common models to tiktoken encodings
        if "gpt-4" in model or "gpt-3.5" in model:
            enc = tiktoken.get_encoding("cl100k_base")
        elif "claude" in model:
            enc = tiktoken.get_encoding("cl100k_base")  # approximation
        else:
            enc = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(enc.encode(text))
    except Exception:
        # tiktoken may fail for many reasons: not installed, network error
        # during encoding download (macOS proxy), corrupt cache, etc.
        # Fallback: ~3 chars per token for mixed CJK/English text
        def _estimate(text: str) -> int:
            return max(1, len(text) // 3)
        return _estimate


# ══════════════════════════════════════════════════════════════════════════════
# Storage backends
# ══════════════════════════════════════════════════════════════════════════════

class MemoryBackend(ABC):
    """Abstract persistence backend."""

    @abstractmethod
    def save(self, key: str, messages: list[dict]) -> None:
        ...

    @abstractmethod
    def load(self, key: str) -> list[dict] | None:
        ...

    @abstractmethod
    def delete(self, key: str) -> bool:
        ...

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        ...


class FileBackend(MemoryBackend):
    """
    Pickle-based file storage.

    Directory structure:
        {root_dir}/{key}.pkl
    """

    def __init__(self, root_dir: str | Path = "~/.react_agent/conversations"):
        self._root = Path(root_dir).expanduser()
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # Encode "/" as "::" for filesystem safety (reversible)
        safe = key.replace("/", "::")
        return self._root / f"{safe}.pkl"

    def _decode(self, safe_name: str) -> str:
        return safe_name.replace("::", "/")

    def save(self, key: str, messages: list[dict]) -> None:
        with open(self._path(key), "wb") as f:
            pickle.dump(messages, f)

    def load(self, key: str) -> list[dict] | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_keys(self, prefix: str = "") -> list[str]:
        # Encode prefix the same way, so startswith works on encoded names
        safe_prefix = prefix.replace("/", "::") if prefix else ""
        keys = []
        for f in self._root.iterdir():
            if f.suffix == ".pkl":
                encoded = f.stem
                if not safe_prefix or encoded.startswith(safe_prefix):
                    keys.append(self._decode(encoded))
        return sorted(keys)


class JsonlBackend(MemoryBackend):
    """
    JSON Lines text file storage. Human-readable, append-friendly.

    One JSON object per line. File extension: .jsonl
    Directory structure:
        {root_dir}/{safe_key}.jsonl
    """

    def __init__(self, root_dir: str | Path | None = None):
        if root_dir is None:
            root_dir = os.path.join(DATA_DIR, "conversations")
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe = key.replace("/", "::")
        return self._root / f"{safe}.jsonl"

    def _decode(self, safe_name: str) -> str:
        return safe_name.replace("::", "/")

    def save(self, key: str, messages: list[dict]) -> None:
        """Full rewrite of the conversation file."""
        with open(self._path(key), "w", encoding="utf-8") as f:
            for msg in messages:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")

    def load(self, key: str) -> list[dict] | None:
        path = self._path(key)
        if not path.exists():
            return None
        messages: list[dict] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            messages.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        except Exception:
            return None
        return messages

    def append(self, key: str, message: dict) -> None:
        """Append a single message to the file (atomic at line level)."""
        with open(self._path(key), "a", encoding="utf-8") as f:
            f.write(json.dumps(message, ensure_ascii=False) + "\n")

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_keys(self, prefix: str = "") -> list[str]:
        safe_prefix = prefix.replace("/", "::") if prefix else ""
        keys = []
        try:
            for f in self._root.iterdir():
                if f.suffix == ".jsonl":
                    encoded = f.stem
                    if not safe_prefix or encoded.startswith(safe_prefix):
                        keys.append(self._decode(encoded))
        except FileNotFoundError:
            pass
        return sorted(keys)


class InMemoryBackend(MemoryBackend):
    """Non-persistent backend for testing / transient use."""

    def __init__(self):
        self._store: dict[str, list[dict]] = {}

    def save(self, key: str, messages: list[dict]) -> None:
        self._store[key] = list(messages)

    def load(self, key: str) -> list[dict] | None:
        return self._store.get(key)

    def delete(self, key: str) -> bool:
        if key in self._store:
            del self._store[key]
            return True
        return False

    def list_keys(self, prefix: str = "") -> list[str]:
        return [k for k in self._store if not prefix or k.startswith(prefix)]


# ══════════════════════════════════════════════════════════════════════════════
# Context window manager
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ContextConfig:
    """Controls how messages are trimmed for the LLM context window."""
    max_tokens: int = 8000       # Max tokens to send to LLM
    system_prompt_tokens: int = 0  # Reserved for system prompt (set externally)
    keep_recent: int = 20        # Always keep at least last N messages
    summarizer: Optional[Callable] = None  # If set, summarize old messages


class ContextWindow:
    """
    Manages which messages to include in an LLM call.

    Strategy (simplified):
      1. Always include system prompt (caller handles separately)
      2. Count tokens from newest to oldest
      3. Stop when approaching max_tokens
      4. If summarizer is set and old messages are cut, prepend a summary
    """

    def __init__(self, config: ContextConfig, model: str = ""):
        self._cfg = config
        self._count = _build_token_counter(model)
        self._summary: str = ""

    def trim(self, messages: list[dict]) -> list[dict]:
        """
        Return the subset of messages that fits within max_tokens.
        Messages are selected newest-first. The returned list is in
        chronological order (oldest first).

        IMPORTANT: Tool messages (role="tool") must always be paired with
        their preceding assistant message containing tool_calls. Breaking
        this pair causes API 400 errors. This method ensures pairs stay
        together by treating them as an atomic unit during selection.
        """
        if not messages:
            return []

        max_for_messages = self._cfg.max_tokens - self._cfg.system_prompt_tokens
        if max_for_messages <= 0:
            max_for_messages = self._cfg.max_tokens

        # ── Build pair lookup: tool_call_id → assistant msg index ──
        # A tool message must stay with the assistant message that called it.
        # Since the assistant (with tool_calls) comes BEFORE its tool results,
        # and we walk newest→oldest, we encounter tool results first.
        # When we keep a tool message, we must also keep its caller.
        paired_indices: set[int] = set()
        tool_call_ids: dict[str, int] = {}  # tool_call_id → assistant msg index
        for i, msg in enumerate(messages):
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    tool_call_ids[tc.get("id", "")] = i
            elif msg.get("role") == "tool":
                caller_idx = tool_call_ids.get(msg.get("tool_call_id", ""))
                if caller_idx is not None:
                    paired_indices.add(i)
                    paired_indices.add(caller_idx)

        selected: list[dict] = []
        total = 0
        overflow: list[dict] = []
        pending_pair_indices: set[int] = set()  # tool msgs kept but caller not yet

        # Walk newest → oldest
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            msg_tokens = self._count(self._msg_to_text(msg))

            # If this message is part of a pair, we must also ensure its
            # partner is kept. Flag it for later when we reach the partner.
            if total + msg_tokens <= max_for_messages or len(selected) < self._cfg.keep_recent:
                selected.insert(0, msg)
                total += msg_tokens
                # If this is a tool message with a paired caller, mark the
                # caller index so we force-keep it when we reach it
                if i in paired_indices and msg.get("role") == "tool":
                    caller_idx = tool_call_ids.get(msg.get("tool_call_id", ""))
                    if caller_idx is not None and caller_idx < i:
                        pending_pair_indices.add(caller_idx)
                # If this is a caller we previously flagged, clear it
                if i in pending_pair_indices:
                    pending_pair_indices.discard(i)
            elif i in pending_pair_indices:
                # Force-keep: this assistant message is the caller for a
                # tool message we already kept. Must include it.
                selected.insert(0, msg)
                total += msg_tokens
                pending_pair_indices.discard(i)
            else:
                overflow.insert(0, msg)

        # Any remaining pending pair indices are for tool messages that
        # couldn't be paired — drop the orphaned tool messages too
        if pending_pair_indices:
            filtered: list[dict] = []
            for msg in selected:
                if msg.get("role") == "tool":
                    caller_idx = tool_call_ids.get(msg.get("tool_call_id", ""))
                    if caller_idx in pending_pair_indices:
                        total -= self._count(self._msg_to_text(msg))
                        continue
                filtered.append(msg)
            selected = filtered

        # If we dropped messages and have a summarizer, prepend summary
        if overflow and self._cfg.summarizer:
            try:
                self._summary = self._cfg.summarizer(overflow)
                summary_msg = {
                    "role": "system",
                    "content": f"[对话摘要]\n{self._summary}",
                }
                selected.insert(0, summary_msg)
            except Exception:
                pass

        return selected

    @property
    def summary(self) -> str:
        return self._summary

    def estimate_tokens(self, messages: list[dict]) -> int:
        """Rough token count for a message list."""
        return sum(self._count(self._msg_to_text(m)) for m in messages)

    @staticmethod
    def _msg_to_text(msg: dict) -> str:
        """Convert a message dict to a representative string for counting."""
        parts = [msg.get("content", "")]
        for tc in msg.get("tool_calls", []):
            parts.append(tc.get("function", {}).get("name", ""))
            parts.append(tc.get("function", {}).get("arguments", ""))
        return " ".join(str(p) for p in parts if p)


# ══════════════════════════════════════════════════════════════════════════════
# Memory — the main facade
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MemoryConfig:
    """Configuration for a Memory instance."""
    backend: MemoryBackend = field(default_factory=lambda: InMemoryBackend())
    context: ContextConfig = field(default_factory=ContextConfig)
    model: str = ""


class Memory:
    """
    Conversation memory with persistence and context window management.

    Usage:
        mem = Memory(
            config=MemoryConfig(
                backend=FileBackend("~/.react_agent/conversations"),
                context=ContextConfig(max_tokens=8000),
                model="deepseek-chat",
            )
        )

        # Load or start fresh
        mem.load("conv-123")

        # Append messages
        mem.add("user", "北京天气怎么样？")
        mem.add("assistant", "北京今天多云，15°C。")

        # Get trimmed context for LLM call
        context = mem.get_context()  # fits within max_tokens

        # Persist
        mem.save("conv-123")
    """

    def __init__(self, config: MemoryConfig = MemoryConfig()):
        self._cfg = config
        self.messages: list[dict] = []
        self._window = ContextWindow(config.context, config.model)
        self._conversation_id: str = ""
        self._checkpoint: list[dict] | None = None

    # ── Message API ──────────────────────────────────────────────────────

    def add(self, role: str, content: str = "", **extra) -> None:
        """Append a message. extra kwargs become top-level fields (e.g. tool_calls)."""
        msg: dict = {"role": role}
        if content:
            msg["content"] = content
        msg.update(extra)
        # Ensure all messages have timestamp for reliable deduplication
        msg.setdefault("timestamp", time.time())
        self.messages.append(msg)

    def add_user(self, text: str) -> None:
        self.add("user", text)

    def add_assistant(self, text: str = "", tool_calls: list[dict] | None = None) -> None:
        kwargs = {}
        if tool_calls:
            kwargs["tool_calls"] = tool_calls
        self.add("assistant", text, **kwargs)

    def add_tool_result(self, tool_call_id: str, name: str, result: str) -> None:
        self.add("tool", result, tool_call_id=tool_call_id, name=name)

    def add_system(self, text: str) -> None:
        self.add("system", text)

    def write_through(self, msg: dict) -> None:
        """
        Append to in-memory list AND immediately persist to backend.
        Uses JsonlBackend.append() for O(1) line-level atomic writes.
        Falls back to full save() for non-JsonlBackend backends.
        """
        msg.setdefault("timestamp", time.time())
        self.messages.append(msg)
        if self._conversation_id and self._cfg.backend:
            if hasattr(self._cfg.backend, "append"):
                try:
                    self._cfg.backend.append(self._conversation_id, msg)
                except Exception:
                    pass  # persistence failure is non-fatal
            else:
                try:
                    self._cfg.backend.save(self._conversation_id, self.messages)
                except Exception:
                    pass

    # ── Message repair ───────────────────────────────────────────────────

    @staticmethod
    def repair_messages(messages: list[dict]) -> list[dict]:
        """
        Remove or fix messages that would cause LLM API errors.

        The key invariant: every assistant message with tool_calls must be
        followed by tool messages for each tool_call_id. If tool results are
        missing (e.g. after a crash mid-turn), we drop the unpaired tool_calls
        or the entire broken assistant message.
        """
        if not messages:
            return messages

        # Collect all tool_call_ids that have corresponding tool messages
        answered_ids: set[str] = set()
        for msg in messages:
            if msg.get("role") == "tool":
                tcid = msg.get("tool_call_id", "")
                if tcid:
                    answered_ids.add(tcid)

        repaired: list[dict] = []
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                tool_calls = msg["tool_calls"]
                # Keep only tool_calls that have a matching tool result
                valid_calls = [tc for tc in tool_calls
                               if tc.get("id", "") in answered_ids]
                if not valid_calls:
                    # All calls orphaned — drop this message entirely
                    continue
                if len(valid_calls) == len(tool_calls):
                    # All good, keep as-is
                    repaired.append(msg)
                else:
                    # Partial orphans — keep only valid calls
                    repaired.append({
                        **{k: v for k, v in msg.items() if k != "tool_calls"},
                        "tool_calls": valid_calls,
                    })
            else:
                repaired.append(msg)

        return repaired

    # ── Context window ───────────────────────────────────────────────────

    def get_context(self, max_tokens: int | None = None) -> list[dict]:
        """
        Return messages trimmed to fit within the token budget.
        The returned list is a subset of self.messages, newest messages prioritized.
        Always repaired to ensure valid tool_call/tool_result pairing.

        Call this before each LLM invocation to avoid context overflow.
        """
        if max_tokens is not None:
            self._window._cfg.max_tokens = max_tokens
        trimmed = self._window.trim(self.messages)
        return self.repair_messages(trimmed)

    def get_full_history(self) -> list[dict]:
        """Return all messages (no trimming). Use for persistence, not LLM calls."""
        return list(self.messages)

    @property
    def token_count(self) -> int:
        return self._window.estimate_tokens(self.messages)

    def get_token_usage(self) -> dict:
        """
        返回当前 token 使用统计。
        Returns:
            {
                "current_tokens": 当前消息占用的 tokens,
                "max_tokens": 最大 context window,
                "remaining_tokens": 剩余 tokens,
                "usage_percentage": 使用百分比 (0-100)
            }
        """
        current = self.token_count
        max_tokens = self._cfg.context.max_tokens
        remaining = max(0, max_tokens - current)
        percentage = round((current / max_tokens * 100) if max_tokens > 0 else 0)
        
        return {
            "current_tokens": current,
            "max_tokens": max_tokens,
            "remaining_tokens": remaining,
            "usage_percentage": percentage,
        }

    @property
    def summary(self) -> str:
        return self._window.summary

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, conversation_id: str | None = None) -> None:
        """Persist current messages to the backend (repaired first)."""
        cid = conversation_id or self._conversation_id
        if not cid:
            raise ValueError("conversation_id is required for save()")
        self._conversation_id = cid
        self.messages = self.repair_messages(self.messages)
        self._cfg.backend.save(cid, self.messages)

    def load(self, conversation_id: str) -> bool:
        """Load messages from the backend. Returns True if found."""
        data = self._cfg.backend.load(conversation_id)
        if data is not None:
            self.messages = self.repair_messages(data)
            self._conversation_id = conversation_id
            return True
        self.messages = []
        self._conversation_id = conversation_id
        return False

    def delete(self, conversation_id: str | None = None) -> bool:
        """Delete persisted messages."""
        cid = conversation_id or self._conversation_id
        if not cid:
            raise ValueError("conversation_id is required for delete()")
        return self._cfg.backend.delete(cid)

    def list_conversations(self, prefix: str = "") -> list[str]:
        """List saved conversation IDs."""
        # Include current in-memory conversation if not yet saved
        keys = self._cfg.backend.list_keys(prefix)
        if self._conversation_id and self._conversation_id not in keys:
            keys.append(self._conversation_id)
        return keys

    def clear(self) -> None:
        """Clear in-memory messages (does not delete from disk)."""
        self.messages = []
        self._conversation_id = ""
        self._checkpoint: list[dict] | None = None

    # ── Checkpoint (for task dispatcher context isolation) ─────────────────

    def save_checkpoint(self) -> None:
        """Save current messages to a checkpoint, to be restored later."""
        self._checkpoint = list(self.messages)

    def restore_checkpoint(self, append_summaries: list[str] | None = None) -> bool:
        """
        Restore messages from checkpoint. If append_summaries is provided,
        each summary is appended as a compressed system message.
        Returns True if a checkpoint was restored.
        """
        if self._checkpoint is None:
            return False
        self.messages = list(self._checkpoint)
        self._checkpoint = None
        for summary in (append_summaries or []):
            self.messages.append({
                "role": "system",
                "content": f"[已完成任务]\n{summary}",
            })
        return True

    def append_completed_summary(self, summary: str) -> None:
        """Append a completed task summary to the current message list."""
        self.messages.append({
            "role": "system",
            "content": f"[已完成任务]\n{summary}",
        })

    def has_checkpoint(self) -> bool:
        return self._checkpoint is not None

    # ── Export / Import ──────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "conversation_id": self._conversation_id,
            "messages": self.messages,
            "token_count": self.token_count,
            "summary": self.summary,
        }

    def to_openai_messages(self, system_prompt: str = "") -> list[dict]:
        """
        Return messages in OpenAI-compatible format.
        Optionally prepends a system message.
        """
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend(self.get_context())
        return result

    def __bool__(self) -> bool:
        # Always truthy — even empty Memory is a valid Memory.
        # (Without this, __len__ returning 0 makes bool(mem) == False.)
        return True

    def __len__(self) -> int:
        return len(self.messages)

    def __repr__(self) -> str:
        return f"Memory(conversation={self._conversation_id!r}, messages={len(self.messages)}, tokens≈{self.token_count})"
