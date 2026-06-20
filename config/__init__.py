"""
config/ — 统一配置管理

两层配置：
  .env              系统级（Redis、端口、心跳等），不动
  user_config.yaml  用户级（AI 服务商、密钥等），通过本模块读写

用法:
    from config import get_ai_config
    ai = get_ai_config()
    # ai.provider, ai.api_key, ai.model, ai.base_url, ai.thinking
"""

import os
import json
import asyncio
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from openai import AsyncOpenAI

import yaml

# ── 文件路径 ──
_USER_CONFIG_PATH = Path(__file__).parent / "user_config.yaml"


# ══════════════════════════════════════════════════════════════════════════════
# 数据类
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AIConfig:
    """AI 服务商配置"""
    provider: str = "openai"       # openai | anthropic | local | custom
    api_key: str = ""              # API 密钥
    model: str = "gpt-4o-mini"     # 模型名
    base_url: str = ""             # 自定义 API 地址
    thinking: bool = False         # 深度思考模式（模型先推理再回答）


# ══════════════════════════════════════════════════════════════════════════════
# 模型 Context Window 映射表
# ══════════════════════════════════════════════════════════════════════════════
MODEL_CONTEXT_WINDOWS = {
    # OpenAI
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-4-turbo": 128000,
    "gpt-4": 8192,
    "gpt-3.5-turbo": 4096,
    
    # Deepseek
    "deepseek-v4-pro": 128000,
    "deepseek-v4": 128000,
    "deepseek-v3": 64000,
    "deepseek-v2-chat": 128000,
    "deepseek-chat": 4096,
    "deepseek-coder": 4096,
    
    # Anthropic
    "claude-3-5-sonnet": 200000,
    "claude-3-opus": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-haiku": 200000,
    
    # Meta Llama (via various providers)
    "llama-2-7b": 4096,
    "llama-2-13b": 4096,
    "llama-2-70b": 4096,
    "llama-3-8b": 8192,
    "llama-3-70b": 8192,
}


# ══════════════════════════════════════════════════════════════════════════════
# 加载逻辑
# ══════════════════════════════════════════════════════════════════════════════

def _load_yaml() -> dict:
    """加载 user_config.yaml，文件不存在时返回空字典。"""
    if not _USER_CONFIG_PATH.exists():
        return {}
    with open(_USER_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_json_config() -> Optional[dict]:
    """兼容加载 JSON 格式的旧配置文件。"""
    json_path = _USER_CONFIG_PATH.with_suffix(".json")
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_ai_config() -> AIConfig:
    """
    获取 AI 配置，优先级：
    1. 环境变量（OPENAI_API_KEY, LLM_MODEL 等）
    2. user_config.yaml 中的 user.ai 区
    3. 默认值
    """
    yaml_data = _load_yaml()
    ai_section = yaml_data.get("user", {}).get("ai", {})

    # JSON 兼容
    if not ai_section:
        json_data = _load_json_config()
        if json_data:
            ai_section = json_data.get("ai", {})

    return AIConfig(
        provider=ai_section.get("provider", "openai"),
        api_key=os.getenv("OPENAI_API_KEY") or ai_section.get("api_key", ""),
        model=os.getenv("LLM_MODEL") or ai_section.get("model", "gpt-4o-mini"),
        base_url=ai_section.get("base_url", ""),
        thinking=bool(ai_section.get("thinking", False)),
    )


def save_ai_config(ai: AIConfig) -> None:
    """
    将 AI 配置写回 user_config.yaml 的 user.ai 区，
    保留文件中已有的其他配置区域。
    """
    data = _load_yaml()
    if "user" not in data:
        data["user"] = {}
    data["user"]["ai"] = {
        "provider": ai.provider,
        "api_key": ai.api_key,
        "model": ai.model,
        "base_url": ai.base_url,
        "thinking": ai.thinking,
    }
    with open(_USER_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)


# ══════════════════════════════════════════════════════════════════════════════
# 便捷函数
# ══════════════════════════════════════════════════════════════════════════════

def has_ai_key() -> bool:
    """检查是否已配置 AI 密钥。"""
    cfg = get_ai_config()
    return bool(cfg.api_key)


def get_ai_providers() -> list[str]:
    """返回支持的服务商列表。"""
    return ["openai", "anthropic", "local", "custom"]


# ══════════════════════════════════════════════════════════════════════════════
# Tavily 搜索配置
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TavilyConfig:
    """Tavily 搜索 API 配置"""
    api_key: str = ""


def get_tavily_config() -> TavilyConfig:
    """获取 Tavily 配置，从 user_config.yaml 的 user.tavily 区读取。"""
    data = _load_yaml()
    tavily = data.get("user", {}).get("tavily", {})
    return TavilyConfig(
        api_key=os.getenv("TAVILY_API_KEY") or tavily.get("api_key", ""),
    )


def save_tavily_config(api_key: str) -> None:
    """将 Tavily API 密钥写回 user_config.yaml 的 user.tavily 区。"""
    data = _load_yaml()
    if "user" not in data:
        data["user"] = {}
    data["user"]["tavily"] = {"api_key": api_key}
    with open(_USER_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)


def has_tavily_key() -> bool:
    """检查是否已配置 Tavily 密钥。"""
    return bool(get_tavily_config().api_key)


# ══════════════════════════════════════════════════════════════════════════════
# Thinking 开关便捷函数
# ══════════════════════════════════════════════════════════════════════════════

def set_thinking(enabled: bool) -> None:
    """设置深度思考模式开关，持久化到 user_config.yaml。"""
    ai = get_ai_config()
    ai.thinking = enabled
    save_ai_config(ai)


def get_thinking() -> bool:
    """读取深度思考模式开关。"""
    return get_ai_config().thinking


# ══════════════════════════════════════════════════════════════════════════════
# 模型 Context Window 检测（缓存）
# ══════════════════════════════════════════════════════════════════════════════

# 全局缓存：防止重复检测
_context_window_cache: Optional[int] = None


async def detect_model_context_window(
    model: str, 
    api_key: str, 
    base_url: str = "",
    timeout: int = 10,
) -> Optional[int]:
    """
    自动检测模型的实际 context window 大小。
    
    支持的 API：
    - OpenAI: models.retrieve() 返回 context_window 字段
    - Deepseek: models.retrieve() 返回 context_window 字段
    - Anthropic: 不支持，返回 None
    - 其他兼容 OpenAI 的 API：取决于是否实现了 models API
    
    Args:
        model: 模型名（如 "deepseek-v4-pro"）
        api_key: API 密钥
        base_url: API 基础 URL（如 "https://api.deepseek.com/v1"）
        timeout: 查询超时（秒）
    
    Returns:
        context_window 大小（tokens），或 None 如果查询失败
    """
    try:
        import httpx
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=httpx.Timeout(float(timeout), connect=5.0),
        )
        
        model_info = await client.models.retrieve(model)
        
        # 尝试获取 context_window 字段（OpenAI/Deepseek）
        if hasattr(model_info, "context_window"):
            return model_info.context_window
        
        # 尝试从 dict 中获取（以防返回值是 dict）
        if isinstance(model_info, dict) and "context_window" in model_info:
            return model_info["context_window"]
        
        return None
    except Exception as e:
        import sys
        from utils import get_logger
        logger = get_logger("config")
        logger.warning(f"无法查询模型 {model} 的 context window: {e}")
        return None


def get_model_context_window_sync(
    model: str,
    api_key: str,
    base_url: str = "",
    timeout: int = 10,
    fallback: int = 8000,
) -> int:
    """
    同步版本的 detect_model_context_window。
    
    结果被缓存到文件 .data/model_context_window.json 和写入 .env，避免重复查询。
    
    优先级：
    1. 内存缓存
    2. 环境变量 AGENT_MAX_CONTEXT_TOKENS（如果已设置）
    3. API 查询，然后写入 .env 和 .data/
    
    Args:
        model: 模型名
        api_key: API 密钥
        base_url: API 基础 URL
        timeout: 查询超时（秒）
        fallback: 查询失败时的默认值
    
    Returns:
        context_window 大小，或 fallback 值
    """
    global _context_window_cache
    from utils import DATA_DIR, get_logger
    
    # 1️⃣ 内存缓存
    if _context_window_cache is not None:
        return _context_window_cache
    
    # 2️⃣ 环境变量
    env_value = os.getenv("AGENT_MAX_CONTEXT_TOKENS")
    if env_value and env_value.strip().isdigit():
        _context_window_cache = int(env_value)
        logger = get_logger("config")
        logger.info(f"从环境变量 AGENT_MAX_CONTEXT_TOKENS 读取 context window: {_context_window_cache} tokens")
        return _context_window_cache
    
    # 3️⃣ 文件缓存
    cache_file = os.path.join(DATA_DIR, "model_context_window.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
                if (cache_data.get("model") == model and 
                    cache_data.get("context_window")):
                    _context_window_cache = cache_data["context_window"]
                    logger = get_logger("config")
                    logger.info(f"从缓存读取模型 {model} 的 context window: {_context_window_cache} tokens")
                    return _context_window_cache
        except Exception as e:
            logger = get_logger("config")
            logger.debug(f"读取 context window 缓存文件失败: {e}")
    
    # 4️⃣ 本地映射表
    if model in MODEL_CONTEXT_WINDOWS:
        _context_window_cache = MODEL_CONTEXT_WINDOWS[model]
        logger = get_logger("config")
        logger.info(f"从本地映射表读取模型 {model} 的 context window: {_context_window_cache} tokens")
        
        # 保存到文件缓存以加快后续启动
        os.makedirs(DATA_DIR, exist_ok=True)
        try:
            cache_data = {
                "model": model,
                "context_window": _context_window_cache,
                "detected_at": time.time(),
                "source": "local_mapping",
            }
            cache_file = os.path.join(DATA_DIR, "model_context_window.json")
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug(f"保存 context window 缓存文件失败: {e}")
        
        # 写入 .env 文件
        try:
            _update_env_context_window(_context_window_cache)
        except Exception as e:
            logger.debug(f"更新 .env 文件失败: {e}")
        
        return _context_window_cache
    
    # 5️⃣ API 查询（如果本地映射表中找不到）
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(
            detect_model_context_window(model, api_key, base_url, timeout)
        )
        loop.close()
        
        # 缓存结果（即使是 fallback 值也缓存，避免再次尝试）
        _context_window_cache = result if result is not None else fallback
        logger = get_logger("config")
        logger.info(f"自动检测到模型 {model} 的 context window: {_context_window_cache} tokens")
        
        # 保存到文件缓存
        os.makedirs(DATA_DIR, exist_ok=True)
        try:
            cache_data = {
                "model": model,
                "context_window": _context_window_cache,
                "detected_at": time.time(),
                "api_url": base_url,
            }
            cache_file = os.path.join(DATA_DIR, "model_context_window.json")
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug(f"保存 context window 缓存文件失败: {e}")
        
        # 写入 .env 文件
        try:
            _update_env_context_window(_context_window_cache)
            logger.info(f"已更新 .env 文件：AGENT_MAX_CONTEXT_TOKENS={_context_window_cache}")
        except Exception as e:
            logger.debug(f"更新 .env 文件失败: {e}")
        
        return _context_window_cache
    except Exception:
        _context_window_cache = fallback
        return fallback


def _update_env_context_window(value: int) -> None:
    """更新 .env 文件中的 AGENT_MAX_CONTEXT_TOKENS 值。"""
    env_file = ".env"
    if not os.path.exists(env_file):
        return
    
    with open(env_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    # 查找并更新行
    found = False
    for i, line in enumerate(lines):
        if line.strip().startswith("AGENT_MAX_CONTEXT_TOKENS"):
            # 保留注释（如果有）
            if "#" in line:
                comment_part = line[line.index("#"):]
                lines[i] = f"AGENT_MAX_CONTEXT_TOKENS={value}  {comment_part}"
            else:
                lines[i] = f"AGENT_MAX_CONTEXT_TOKENS={value}\n"
            found = True
            break
    
    if not found:
        # 如果行不存在，在 AGENT_KEEP_RECENT_MESSAGES 前插入
        for i, line in enumerate(lines):
            if "AGENT_KEEP_RECENT_MESSAGES" in line:
                lines.insert(i, f"AGENT_MAX_CONTEXT_TOKENS={value}\n")
                break
    
    with open(env_file, "w", encoding="utf-8") as f:
        f.writelines(lines)
