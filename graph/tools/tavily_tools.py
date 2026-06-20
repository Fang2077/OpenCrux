"""
graph/tools/tavily_tools.py — Tavily 网页搜索工具

通过 Tavily Search API 提供联网搜索能力。
API 密钥在 config/user_config.yaml 的 user.tavily 区配置。
"""

from config import get_tavily_config


def _tavily_search(query: str, max_results: int = 5, search_depth: str = "basic") -> str:
    """执行 Tavily 搜索并返回格式化结果。"""
    cfg = get_tavily_config()
    if not cfg.api_key:
        return "[ERROR] 未配置 Tavily API 密钥。请在 config/user_config.yaml 的 user.tavily 区添加 api_key。"

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=cfg.api_key)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
        )

        results = response.get("results", [])
        if not results:
            return f"搜索 '{query}' 无结果。"

        lines = [f"搜索: {query} ({len(results)} 条结果)"]
        for i, r in enumerate(results, 1):
            title = r.get("title", "无标题")
            url = r.get("url", "")
            content = r.get("content", "")[:300]
            lines.append(f"\n[{i}] {title}\n    URL: {url}\n    {content}")

        return "\n".join(lines)

    except ImportError:
        return "[ERROR] tavily-python 未安装。请运行: pip install tavily-python"
    except Exception as e:
        return f"[ERROR] Tavily 搜索失败: {e}"


def create_tavily_tool():
    """创建 web_search 工具。"""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class SearchInput(BaseModel):
        query: str = Field(description="搜索查询词")
        max_results: int = Field(default=5, description="返回结果数量 (1-10)")
        search_depth: str = Field(default="basic", description="搜索深度: basic 或 advanced")

    return StructuredTool(
        name="web_search",
        description="联网搜索网页内容。用于获取最新信息、查找资料、验证事实。",
        args_schema=SearchInput,
        func=_tavily_search,
    )
