"""External tools the agent can use.

Lesson 2: Tavily is a search engine built for AI agents. It returns clean text
snippets that we can pass straight to the LLM.
"""
from typing import Literal, Optional

from langchain_tavily import TavilySearch

Topic = Literal["general", "news"]
TimeRange = Literal["day", "week", "month", "year"]


def tavily_search(
    query: str,
    topic: Topic = "general",
    time_range: Optional[TimeRange] = None,
    max_results: int = 5,
) -> list[dict]:
    """Search the web with Tavily and return a simple list of results.

    Each result is {"title": ..., "url": ..., "content": ...}.
    """
    tool = TavilySearch(
        max_results=max_results,
        topic=topic,
        search_depth="advanced",
    )
    args = {"query": query}
    if time_range:
        args["time_range"] = time_range

    response = tool.invoke(args)

    # TavilySearch returns a dict; on errors it can return a string/dict with "error".
    if not isinstance(response, dict) or "results" not in response:
        return []

    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
        for r in response["results"]
    ]
