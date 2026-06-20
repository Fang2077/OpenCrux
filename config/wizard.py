"""
config/wizard.py — OpenCrux setup wizard (standalone)

Usage:
    python -m config.wizard          # Interactive setup
    from config.wizard import ensure_configured

This is the sole initialization entry point for OpenCrux. It reads/writes
config/user_config.yaml directly — zero imports from the rest of the project.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

_CONFIG_PATH = Path(__file__).parent / "user_config.yaml"


@dataclass
class AIConfig:
    provider: str = "openai"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    base_url: str = ""
    thinking: bool = False


# ══════════════════════════════════════════════════════════════════════════════
# YAML helpers
# ══════════════════════════════════════════════════════════════════════════════

def _load_user_config() -> dict:
    if not _CONFIG_PATH.exists():
        return {}
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_user_config(data: dict) -> None:
    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)


def _get_ai_config() -> AIConfig:
    data = _load_user_config()
    ai = data.get("user", {}).get("ai", {})
    return AIConfig(
        provider=ai.get("provider", "openai"),
        api_key=os.getenv("OPENAI_API_KEY") or ai.get("api_key", ""),
        model=os.getenv("LLM_MODEL") or ai.get("model", "gpt-4o-mini"),
        base_url=ai.get("base_url", ""),
        thinking=bool(ai.get("thinking", False)),
    )


def _save_ai_config(ai: AIConfig) -> None:
    data = _load_user_config()
    data.setdefault("user", {})
    data["user"]["ai"] = {
        "provider": ai.provider,
        "api_key": ai.api_key,
        "model": ai.model,
        "base_url": ai.base_url,
        "thinking": ai.thinking,
    }
    _save_user_config(data)


def _has_ai_key() -> bool:
    return bool(_get_ai_config().api_key)


def _get_tavily_key() -> str:
    data = _load_user_config()
    tv = data.get("user", {}).get("tavily", {})
    return os.getenv("TAVILY_API_KEY") or tv.get("api_key", "")


def _save_tavily_key(api_key: str) -> None:
    data = _load_user_config()
    data.setdefault("user", {})
    data["user"]["tavily"] = {"api_key": api_key}
    _save_user_config(data)


def _has_tavily_key() -> bool:
    return bool(_get_tavily_key())


# ══════════════════════════════════════════════════════════════════════════════
# Provider presets
# ══════════════════════════════════════════════════════════════════════════════

PROVIDERS = {
    "1": {
        "name": "OpenAI",
        "key": "openai",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1", "o4-mini"],
        "default_model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
        "key_help": "https://platform.openai.com/api-keys",
        "base_url_hint": "留空使用官方地址",
    },
    "2": {
        "name": "Anthropic (Claude)",
        "key": "anthropic",
        "models": ["claude-sonnet-4-6", "claude-opus-4-7", "claude-haiku-4-5"],
        "default_model": "claude-sonnet-4-6",
        "key_env": "ANTHROPIC_API_KEY",
        "key_help": "https://console.anthropic.com/",
        "base_url_hint": "留空使用官方地址",
    },
    "3": {
        "name": "本地模型 (Ollama / vLLM)",
        "key": "local",
        "models": ["llama3", "qwen2.5", "deepseek-v3", "自定义"],
        "default_model": "llama3",
        "key_env": "",
        "key_help": "本地模型通常无需密钥，直接回车即可",
        "base_url_hint": "例: http://127.0.0.1:11434/v1 (Ollama 默认端口)",
    },
    "4": {
        "name": "自定义 (兼容 OpenAI API)",
        "key": "custom",
        "models": ["gpt-4o-mini", "deepseek-v3", "自定义"],
        "default_model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
        "key_help": "填写服务商的 API 密钥",
        "base_url_hint": "必填: 服务商的 API 端点地址",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# Tiny UI helpers
# ══════════════════════════════════════════════════════════════════════════════

def _ask(prompt: str, default: str = "") -> str:
    """Prompt for input. If *default* is non-empty, show it and accept Enter."""
    if default:
        val = input(f"  {prompt} [{default}]: ").strip()
        return val if val else default
    return input(f"  {prompt}: ").strip()


def _mask_key(key: str) -> str:
    if not key:
        return "(未设置)"
    if len(key) <= 8:
        return "*" * len(key)
    return key[:4] + "****" + key[-4:]


def _yes(prompt: str) -> bool:
    while True:
        ans = input(f"  {prompt} (y/n): ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  请输入 y 或 n")


def _press_enter():
    input("  按 Enter 继续...")


# ══════════════════════════════════════════════════════════════════════════════
# Display
# ══════════════════════════════════════════════════════════════════════════════

def _print_banner():
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║       OpenCrux — 初始化配置向导             ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()


def _print_status():
    """Show current config at a glance."""
    ai = _get_ai_config()
    print("  ── 当前配置 ──")
    if _has_ai_key():
        print(f"  AI 服务商:  {ai.provider}")
        print(f"  模型:       {ai.model}")
        print(f"  密钥:       {_mask_key(ai.api_key)}")
        if ai.base_url:
            print(f"  API 地址:   {ai.base_url}")
    else:
        print(f"  AI 服务商:  (未配置)")

    tv = _get_tavily_key()
    print(f"  Tavily 搜索: {_mask_key(tv)}" if tv else f"  Tavily 搜索: (未配置)")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# AI provider configuration (multi-step, shared by both modes)
# ══════════════════════════════════════════════════════════════════════════════

def _choose_provider(current: AIConfig) -> Optional[str]:
    """Let user pick a provider. Returns provider key or None (cancelled)."""
    print()
    print("  选择 AI 服务商:")
    print()
    for k, v in PROVIDERS.items():
        marker = "  ← 当前" if v["key"] == current.provider else ""
        print(f"  [{k}] {v['name']}{marker}")
    print("  [q] 返回")
    print()

    while True:
        choice = _ask("请选择")
        if choice.lower() == "q":
            return None
        if choice in PROVIDERS:
            return PROVIDERS[choice]["key"]
        print("  无效选项，请重新输入")


def _prompt_api_key(provider: dict) -> str:
    """Ask for API key, checking env var first."""
    env_var = provider.get("key_env", "")
    if env_var:
        env_val = os.getenv(env_var, "")
        if env_val:
            print(f"  ℹ  从环境变量 {env_var} 读取到密钥: {_mask_key(env_val)}")
            if _yes("  使用此密钥?"):
                return env_val

    print(f"  ℹ  获取地址: {provider['key_help']}")
    key = _ask("API 密钥")
    return key


def _choose_model(provider: dict, current_model: str) -> str:
    """Let user pick a model from the provider's list."""
    print()
    print("  选择模型:")
    print()
    models = provider["models"]
    for i, m in enumerate(models, 1):
        hints = []
        if m == provider["default_model"]:
            hints.append("推荐")
        if m == current_model:
            hints.append("当前")
        tag = f"  ← {', '.join(hints)}" if hints else ""
        print(f"  [{i}] {m}{tag}")
    print(f"  [0] 自定义输入")
    print()

    while True:
        choice = _ask("请选择", default="1")
        if choice == "0":
            return _ask("输入模型名称")
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                return models[idx]
        except ValueError:
            pass
        print("  无效选项，请重新输入")


def _run_ai_setup(current: AIConfig) -> Optional[AIConfig]:
    """Full AI provider setup flow. Returns new config or None if cancelled."""
    provider_key = _choose_provider(current)
    if provider_key is None:
        return None

    provider = next(v for v in PROVIDERS.values() if v["key"] == provider_key)

    print()
    print(f"  ── 配置 {provider['name']} ──")
    print()

    api_key = _prompt_api_key(provider)
    model = _choose_model(provider, current.model)

    print()
    print(f"  ℹ  {provider['base_url_hint']}")
    default_url = current.base_url if current.provider == provider_key else ""
    base_url = _ask("API 地址", default=default_url)

    return AIConfig(
        provider=provider_key,
        api_key=api_key,
        model=model,
        base_url=base_url,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Tavily configuration
# ══════════════════════════════════════════════════════════════════════════════

def _run_tavily_setup(current_key: str) -> Optional[str]:
    """Prompt for Tavily key. Returns new key or None if unchanged/cancelled."""
    print()
    print("  ── Tavily 网页搜索 ──")
    print()
    if current_key:
        print(f"  当前密钥: {_mask_key(current_key)}")
        print()

    if not _yes("是否配置 Tavily 搜索?" if not current_key else "是否更改密钥?"):
        return None

    print("  ℹ  获取免费 API key: https://app.tavily.com")
    new_key = _ask("Tavily API 密钥")
    return new_key


# ══════════════════════════════════════════════════════════════════════════════
# Review & save
# ══════════════════════════════════════════════════════════════════════════════

def _review_and_save(ai: Optional[AIConfig], tavily_key: Optional[str]) -> bool:
    """Show a diff summary and save if user confirms. Returns True if saved."""

    # Determine what actually changed
    old_ai = _get_ai_config()
    old_tv = _get_tavily_key()

    ai_changed = ai is not None and (
        ai.provider != old_ai.provider
        or ai.api_key != old_ai.api_key
        or ai.model != old_ai.model
        or ai.base_url != old_ai.base_url
    )
    tv_changed = tavily_key is not None and tavily_key != old_tv

    if not ai_changed and not tv_changed:
        print()
        print("  配置未发生变化。")
        print()
        return False

    print()
    print("  ═══════════════════════════════════════════════")
    print("  确认保存以下更改:")
    print()

    if ai_changed:
        if ai.provider != old_ai.provider:
            print(f"  服务商:    {old_ai.provider} → {ai.provider}")
        if ai.model != old_ai.model:
            print(f"  模型:      {old_ai.model} → {ai.model}")
        if ai.api_key != old_ai.api_key:
            print(f"  密钥:      {_mask_key(old_ai.api_key)} → {_mask_key(ai.api_key)}")
        if ai.base_url != old_ai.base_url:
            old_url = old_ai.base_url or "(默认)"
            new_url = ai.base_url or "(默认)"
            print(f"  API 地址:  {old_url} → {new_url}")

    if tv_changed:
        print(f"  Tavily:    {_mask_key(old_tv)} → {_mask_key(tavily_key)}")

    print()

    if not _yes("是否保存以上更改?"):
        print()
        print("  已取消，更改未保存。")
        print()
        return False

    if ai_changed:
        _save_ai_config(ai)
    if tv_changed:
        _save_tavily_key(tavily_key)

    print()
    print("  ✓ 配置已保存到 config/user_config.yaml")
    print()
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Main flows
# ══════════════════════════════════════════════════════════════════════════════

def _run_first_time_setup() -> bool:
    """Linear guided setup for first-time users (no AI key configured)."""
    print("  欢迎使用 OpenCrux！检测到这是首次运行。")
    print("  接下来将引导你完成必要配置。")
    print()

    # Step 1: AI provider
    print("  Step 1/2 — 配置 AI 服务商")
    ai = _run_ai_setup(_get_ai_config())
    if ai is None:
        print()
        print("  未配置 AI 服务商，退出。")
        print("  后续可运行 python -m config.wizard 重新配置。")
        print()
        return False

    # Step 2: Tavily (optional)
    print()
    print("  Step 2/2 — 网页搜索 (可选)")
    print("  Tavily 让 Agent 具备联网搜索能力，建议配置。")
    tv_key = _run_tavily_setup(_get_tavily_key())

    return _review_and_save(ai, tv_key)


def _run_reconfigure() -> bool:
    """Flat-menu reconfiguration for returning users."""
    _print_status()

    pending_ai: Optional[AIConfig] = None
    pending_tv: Optional[str] = None

    while True:
        print("  请选择操作:")
        print()
        print("  [1] 更换 AI 服务商 / 模型")
        print("  [2] 更新 API 密钥")
        print("  [3] 更改 API 端点地址")
        print("  [4] 配置 Tavily 网页搜索")
        if pending_ai is not None or pending_tv is not None:
            print("  [s] 保存并退出")
        print("  [q] 退出")
        print()

        choice = _ask("请选择").lower()

        if choice == "q":
            break
        if choice == "s" and (pending_ai is not None or pending_tv is not None):
            return _review_and_save(pending_ai, pending_tv)

        if choice == "1":
            current = pending_ai if pending_ai else _get_ai_config()
            result = _run_ai_setup(current)
            if result is not None:
                pending_ai = result
                print()
                print(f"  ✓ 待更新: {result.provider} / {result.model}")

        elif choice == "2":
            cfg = pending_ai if pending_ai else _get_ai_config()
            provider = next(
                (v for v in PROVIDERS.values() if v["key"] == cfg.provider), None
            )
            if provider:
                print()
                new_key = _prompt_api_key(provider)
                if new_key:
                    if pending_ai is None:
                        pending_ai = AIConfig(
                            provider=cfg.provider,
                            api_key=new_key,
                            model=cfg.model,
                            base_url=cfg.base_url,
                        )
                    else:
                        pending_ai.api_key = new_key
                    print(f"  ✓ 密钥已更新: {_mask_key(new_key)}")

        elif choice == "3":
            cfg = pending_ai if pending_ai else _get_ai_config()
            print()
            old = cfg.base_url or "(默认)"
            new_url = _ask("API 端点地址", default=cfg.base_url)
            if new_url != cfg.base_url:
                if pending_ai is None:
                    pending_ai = AIConfig(
                        provider=cfg.provider,
                        api_key=cfg.api_key,
                        model=cfg.model,
                        base_url=new_url,
                    )
                else:
                    pending_ai.base_url = new_url
                print(f"  ✓ 地址已更新: {old} → {new_url or '(默认)'}")

        elif choice == "4":
            current_tv = (
                pending_tv
                if pending_tv is not None
                else _get_tavily_key()
            )
            result = _run_tavily_setup(current_tv)
            if result is not None:
                pending_tv = result
                print(f"  ✓ Tavily 密钥已更新: {_mask_key(result)}")

        else:
            print("  无效选项，请重新输入")

    # User pressed q — save pending changes if any
    if pending_ai is not None or pending_tv is not None:
        print()
        if _yes("有未保存的更改，是否保存后退出?"):
            return _review_and_save(pending_ai, pending_tv)
        else:
            print()
            print("  更改已丢弃。")
            print()
            return False

    print()
    return False


def run_setup() -> bool:
    """
    Run the interactive setup wizard.

    - First run (no AI key): linear guided flow
    - Returning user: flat reconfiguration menu

    Returns True if configuration was changed and saved.
    """
    _print_banner()

    if not _has_ai_key():
        return _run_first_time_setup()
    else:
        return _run_reconfigure()


def ensure_configured() -> bool:
    """
    Non-interactive check called by main.py on startup.
    Returns True if ready, False and prints help if not.
    """
    if _has_ai_key():
        return True

    print()
    print("  ─────────────────────────────────────────────")
    print("  OpenCrux 尚未配置 AI 服务商")
    print("  ─────────────────────────────────────────────")
    print()
    print("  运行以下命令完成初始化:")
    print()
    print("    python -m config.wizard")
    print()
    print("  或手动编辑 config/user_config.yaml 添加 api_key")
    print()
    return False


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        changed = run_setup()
        sys.exit(0 if changed else 1)
    except KeyboardInterrupt:
        print("\n\n  已取消。")
        sys.exit(130)
    except EOFError:
        print("\n\n  输入流结束，已退出。")
        sys.exit(1)
